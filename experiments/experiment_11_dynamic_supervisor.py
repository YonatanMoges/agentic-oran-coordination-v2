# experiments/experiment_11_dynamic_supervisor.py

import csv
import io
import os
import random
import statistics
import sys
from contextlib import redirect_stdout
from datetime import datetime

sys.path.append(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)

import coordination

from agents import PowerAgent, ResourceAgent
from environment import ORANEnvironment
from coordination import proposed_coordination
from agentic_supervisor import (
    apply_policy_to_coordination,
    build_supervisor_context,
    create_decision_record,
    select_policy,
)


SEEDS = [1, 7, 21, 42, 84, 126, 168, 210, 252, 294]

PHASE_LENGTH = 20
REVIEW_INTERVAL = 10

DYNAMIC_PHASES = [
    "good_channel",
    "high_traffic",
    "poor_channel",
    "congested",
    "normal",
]

TOTAL_STEPS = len(DYNAMIC_PHASES) * PHASE_LENGTH

FIXED_POLICY = "moderate_delay_aware"

OPERATOR_INTENT = {
    "priority": "balanced_qos",
    "max_interference": 4.0,
    "max_energy": 8.0,
    "max_delay": 30.0,
}


def build_agent_state(previous_result, env):
    state = previous_result.copy()
    env_state = env.get_state()

    state["users"] = env_state["users"]
    state["rbgs"] = env_state["rbgs"]

    return state


def get_phase_for_step(step):
    phase_index = min(
        (step - 1) // PHASE_LENGTH,
        len(DYNAMIC_PHASES) - 1,
    )

    return DYNAMIC_PHASES[phase_index]


def calculate_window_kpis(results_window):
    if not results_window:
        raise ValueError(
            "Cannot calculate KPIs from an empty window."
        )

    count = len(results_window)

    return {
        "throughput": sum(
            result["throughput"]
            for result in results_window
        ) / count,
        "interference": sum(
            result["interference"]
            for result in results_window
        ) / count,
        "energy": sum(
            result["energy"]
            for result in results_window
        ) / count,
        "delay": sum(
            result["avg_delay"]
            for result in results_window
        ) / count,
        "fairness": sum(
            result["fairness"]
            for result in results_window
        ) / count,
    }


def classify_trend(
    older_value,
    newer_value,
    relative_threshold=0.05,
):
    denominator = max(
        abs(older_value),
        1e-9,
    )

    relative_change = (
        newer_value - older_value
    ) / denominator

    if relative_change > relative_threshold:
        return "rising"

    if relative_change < -relative_threshold:
        return "falling"

    return "stable"


def calculate_trends(results_window):
    if len(results_window) < 4:
        return {
            "throughput": "unknown",
            "interference": "unknown",
            "energy": "unknown",
            "delay": "unknown",
            "fairness": "unknown",
        }

    midpoint = len(results_window) // 2

    older = calculate_window_kpis(
        results_window[:midpoint]
    )

    newer = calculate_window_kpis(
        results_window[midpoint:]
    )

    return {
        metric: classify_trend(
            older[metric],
            newer[metric],
        )
        for metric in older
    }


def run_dynamic_mode(
    controller_type,
    seed,
):
    if controller_type not in {
        "fixed",
        "adaptive",
    }:
        raise ValueError(
            "controller_type must be 'fixed' or 'adaptive'."
        )

    random.seed(seed)

    env = ORANEnvironment(
        scenario=DYNAMIC_PHASES[0]
    )

    power_agent = PowerAgent()
    resource_agent = ResourceAgent()

    current_policy = FIXED_POLICY

    apply_policy_to_coordination(
        current_policy,
        coordination,
    )

    previous_result = {
        "throughput": 10,
        "interference": 3,
        "energy": 3,
        "reward": 8.5,
        "avg_delay": 10.0,
        "fairness": 1.0,
        "buffer": 40,
        "channel_quality": 10,
    }

    results = []
    step_rows = []
    supervisor_records = []

    for step in range(1, TOTAL_STEPS + 1):

        target_scenario = get_phase_for_step(step)

        if env.scenario != target_scenario:
            env.transition_scenario(
                target_scenario
            )

        steps_into_phase = (
            (step - 1) % PHASE_LENGTH
        ) + 1

        if (
            controller_type == "adaptive"
            and steps_into_phase
            == REVIEW_INTERVAL + 1
        ):
            recent_results = results[
                -REVIEW_INTERVAL:
            ]

            recent_kpis = calculate_window_kpis(
                recent_results
            )

            trends = calculate_trends(
                recent_results
            )

            context = build_supervisor_context(
                operator_intent=OPERATOR_INTENT,
                recent_kpis=recent_kpis,
                trends=trends,
                current_policy=current_policy,
            )

            decision = select_policy(context)

            record = create_decision_record(
                step=step,
                context=context,
                decision=decision,
            )

            record["scenario"] = target_scenario
            record["seed"] = seed

            supervisor_records.append(
                record
            )

            current_policy = decision[
                "selected_policy"
            ]

            apply_policy_to_coordination(
                current_policy,
                coordination,
            )

        elif controller_type == "fixed":
            current_policy = FIXED_POLICY

            apply_policy_to_coordination(
                current_policy,
                coordination,
            )

        state = build_agent_state(
            previous_result,
            env,
        )

        power_message = (
            power_agent.propose_action(state)
        )

        resource_message = (
            resource_agent.propose_action(state)
        )

        initial_power = power_message["proposal"]
        allocation = resource_message["proposal"]

        initial_result = env.evaluate_action(
            initial_power,
            allocation,
        )

        with redirect_stdout(
            io.StringIO()
        ):
            (
                final_power,
                final_allocation,
                coordination_log,
            ) = proposed_coordination(
                power_message,
                resource_message,
                initial_result["interference"],
                env,
            )

        final_result = env.step(
            final_power,
            final_allocation,
        )

        results.append(final_result)

        step_rows.append(
            {
                "controller": controller_type,
                "seed": seed,
                "step": step,
                "scenario": target_scenario,
                "policy": current_policy,
                "initial_power": initial_power,
                "final_power": final_power,
                "throughput": final_result["throughput"],
                "interference": final_result["interference"],
                "energy": final_result["energy"],
                "reward": final_result["reward"],
                "delay": final_result["avg_delay"],
                "fairness": final_result["fairness"],
                "conflict_detected": (
                    coordination_log.get(
                        "conflict_detected",
                        False,
                    )
                ),
                "action_changed": (
                    coordination_log.get(
                        "initial_power"
                    )
                    != coordination_log.get(
                        "final_power"
                    )
                    or coordination_log.get(
                        "initial_allocation"
                    )
                    != coordination_log.get(
                        "final_allocation"
                    )
                ),
            }
        )

        previous_result = final_result

    return (
        results,
        step_rows,
        supervisor_records,
    )


def summarize_run(
    controller,
    seed,
    results,
    step_rows,
    supervisor_records,
):
    count = len(results)

    policy_switches = sum(
        1
        for record in supervisor_records
        if record["policy_changed"]
    )

    return {
        "controller": controller,
        "seed": seed,
        "steps": count,
        "avg_throughput": sum(
            result["throughput"]
            for result in results
        ) / count,
        "avg_interference": sum(
            result["interference"]
            for result in results
        ) / count,
        "avg_energy": sum(
            result["energy"]
            for result in results
        ) / count,
        "avg_reward": sum(
            result["reward"]
            for result in results
        ) / count,
        "avg_delay": sum(
            result["avg_delay"]
            for result in results
        ) / count,
        "avg_fairness": sum(
            result["fairness"]
            for result in results
        ) / count,
        "conflicts_detected": sum(
            1
            for row in step_rows
            if row["conflict_detected"]
        ),
        "actions_changed": sum(
            1
            for row in step_rows
            if row["action_changed"]
        ),
        "supervisor_reviews": len(
            supervisor_records
        ),
        "policy_switches": policy_switches,
    }


def aggregate_runs(
    raw_rows,
    controller,
):
    matching = [
        row
        for row in raw_rows
        if row["controller"] == controller
    ]

    if len(matching) != len(SEEDS):
        raise ValueError(
            f"Expected {len(SEEDS)} runs for "
            f"{controller}, found {len(matching)}."
        )

    metrics = [
        "avg_throughput",
        "avg_interference",
        "avg_energy",
        "avg_reward",
        "avg_delay",
        "avg_fairness",
        "conflicts_detected",
        "actions_changed",
        "supervisor_reviews",
        "policy_switches",
    ]

    output = {
        "controller": controller,
        "seeds": len(matching),
        "steps_per_seed": TOTAL_STEPS,
    }

    for metric in metrics:
        values = [
            row[metric]
            for row in matching
        ]

        output[f"{metric}_mean"] = round(
            statistics.mean(values),
            4,
        )

        output[f"{metric}_std"] = round(
            statistics.stdev(values),
            4,
        )

    return output


def save_csv(
    rows,
    filename,
    fieldnames,
):
    with open(
        filename,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)


def run_experiment():
    os.makedirs(
        "results",
        exist_ok=True,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    raw_filename = (
        "results/"
        f"experiment_11_raw_{timestamp}.csv"
    )

    decision_filename = (
        "results/"
        f"experiment_11_supervisor_decisions_"
        f"{timestamp}.csv"
    )

    summary_filename = (
        "results/"
        f"experiment_11_summary_{timestamp}.csv"
    )

    raw_rows = []
    all_decisions = []

    total_runs = (
        len(SEEDS) * 2
    )

    completed_runs = 0

    print(
        "Experiment 11: Multi-Seed Dynamic "
        "Supervisor Evaluation"
    )
    print(f"Seeds: {SEEDS}")
    print(f"Dynamic phases: {DYNAMIC_PHASES}")
    print(f"Steps per run: {TOTAL_STEPS}")
    print(f"Total runs: {total_runs}")

    for controller in [
        "fixed",
        "adaptive",
    ]:
        for seed in SEEDS:

            print(
                f"Running controller={controller}, "
                f"seed={seed}"
            )

            (
                results,
                step_rows,
                supervisor_records,
            ) = run_dynamic_mode(
                controller_type=controller,
                seed=seed,
            )

            raw_rows.append(
                summarize_run(
                    controller=controller,
                    seed=seed,
                    results=results,
                    step_rows=step_rows,
                    supervisor_records=(
                        supervisor_records
                    ),
                )
            )

            all_decisions.extend(
                supervisor_records
            )

            completed_runs += 1

            print(
                f"  Complete "
                f"({completed_runs}/{total_runs})"
            )

    summary_rows = [
        aggregate_runs(
            raw_rows,
            "fixed",
        ),
        aggregate_runs(
            raw_rows,
            "adaptive",
        ),
    ]

    raw_fieldnames = [
        "controller",
        "seed",
        "steps",
        "avg_throughput",
        "avg_interference",
        "avg_energy",
        "avg_reward",
        "avg_delay",
        "avg_fairness",
        "conflicts_detected",
        "actions_changed",
        "supervisor_reviews",
        "policy_switches",
    ]

    save_csv(
        raw_rows,
        raw_filename,
        raw_fieldnames,
    )

    summary_fieldnames = [
        "controller",
        "seeds",
        "steps_per_seed",
        "avg_throughput_mean",
        "avg_throughput_std",
        "avg_interference_mean",
        "avg_interference_std",
        "avg_energy_mean",
        "avg_energy_std",
        "avg_reward_mean",
        "avg_reward_std",
        "avg_delay_mean",
        "avg_delay_std",
        "avg_fairness_mean",
        "avg_fairness_std",
        "conflicts_detected_mean",
        "conflicts_detected_std",
        "actions_changed_mean",
        "actions_changed_std",
        "supervisor_reviews_mean",
        "supervisor_reviews_std",
        "policy_switches_mean",
        "policy_switches_std",
    ]

    save_csv(
        summary_rows,
        summary_filename,
        summary_fieldnames,
    )

    if all_decisions:
        decision_rows = []

        for record in all_decisions:
            decision_rows.append(
                {
                    "seed": record["seed"],
                    "step": record["step"],
                    "scenario": record[
                        "scenario"
                    ],
                    "current_policy": record[
                        "current_policy"
                    ],
                    "selected_policy": record[
                        "selected_policy"
                    ],
                    "policy_changed": record[
                        "policy_changed"
                    ],
                    "diagnosis": record[
                        "diagnosis"
                    ],
                    "reason": record[
                        "reason"
                    ],
                    "confidence": record[
                        "confidence"
                    ],
                    "review_after_steps": record[
                        "review_after_steps"
                    ],
                    "used_fallback": record[
                        "used_fallback"
                    ],
                }
            )

        decision_fieldnames = [
            "seed",
            "step",
            "scenario",
            "current_policy",
            "selected_policy",
            "policy_changed",
            "diagnosis",
            "reason",
            "confidence",
            "review_after_steps",
            "used_fallback",
        ]

        save_csv(
            decision_rows,
            decision_filename,
            decision_fieldnames,
        )

    print(
        "\n===== Experiment 11 Summary ====="
    )

    for row in summary_rows:
        print(row)

    print(
        f"\nSaved raw results to: "
        f"{raw_filename}"
    )

    print(
        f"Saved summary results to: "
        f"{summary_filename}"
    )

    print(
        f"Saved supervisor decisions to: "
        f"{decision_filename}"
    )


if __name__ == "__main__":
    run_experiment()