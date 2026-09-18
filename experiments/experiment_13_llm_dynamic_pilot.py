# experiments/experiment_13_llm_dynamic_pilot.py

import time
import csv
import io
import os
import random
import sys
from contextlib import redirect_stdout
from datetime import datetime

# Allow imports from project root
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

import coordination

from agents import PowerAgent, ResourceAgent
from environment import ORANEnvironment
from coordination import proposed_coordination

from agentic_supervisor import (
    apply_policy_to_coordination,
    build_supervisor_context,
    create_decision_record,
)

from llm_supervisor import (
    select_policy_with_llm,
)

from experiments.experiment_11_dynamic_supervisor import (
    DYNAMIC_PHASES,
    FIXED_POLICY,
    OPERATOR_INTENT,
    PHASE_LENGTH,
    REVIEW_INTERVAL,
    TOTAL_STEPS,
    build_agent_state,
    calculate_trends,
    calculate_window_kpis,
    get_phase_for_step,
    run_dynamic_mode,
    summarize_run,
)


PILOT_SEED = 42
API_PACING_SECONDS = 13.0

def run_llm_dynamic_mode(seed=PILOT_SEED):
    """
    Run one 100-step dynamic simulation using the Gemini
    supervisory agent.

    Gemini is called once after the first 10 observations
    of each 20-step scenario phase.

    Total expected Gemini calls:
        5 phases x 1 review = 5 calls
    """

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

    print(
        "\n===== Running Gemini Adaptive Controller ====="
    )
    last_llm_call_time = None

    for step in range(
        1,
        TOTAL_STEPS + 1,
    ):
        target_scenario = get_phase_for_step(
            step
        )

        # Preserve state while changing network conditions.
        if env.scenario != target_scenario:
            env.transition_scenario(
                target_scenario
            )

        steps_into_phase = (
            (step - 1) % PHASE_LENGTH
        ) + 1

        # Review after 10 observations from the current phase.
        if (
            steps_into_phase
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

            print(
                f"\nGemini review at step {step} "
                f"({target_scenario})..."
            )
            if last_llm_call_time is not None:
                elapsed = (
                    time.perf_counter()
                    - last_llm_call_time
                )

                remaining_wait = (
                    API_PACING_SECONDS
                    - elapsed
                )

                if remaining_wait > 0:
                    print(
                        f"  API pacing: waiting "
                        f"{remaining_wait:.2f}s"
                    )

                    time.sleep(
                        remaining_wait
                    )

            last_llm_call_time = (
                time.perf_counter()
            )
            
            decision, llm_metadata = (
                select_policy_with_llm(
                    context
                )
            )

            record = create_decision_record(
                step=step,
                context=context,
                decision=decision,
            )

            record["scenario"] = (
                target_scenario
            )

            record["seed"] = seed

            # Add LLM-specific experimental metadata.
            record["provider"] = (
                llm_metadata["provider"]
            )

            record["model"] = (
                llm_metadata["model"]
            )

            record["latency_seconds"] = (
                llm_metadata[
                    "latency_seconds"
                ]
            )

            record["valid_response"] = (
                llm_metadata[
                    "valid_response"
                ]
            )

            record["llm_used_fallback"] = (
                llm_metadata[
                    "used_fallback"
                ]
            )

            record["llm_error"] = (
                llm_metadata["error"]
            )

            record["safety_rejected"] = (
                llm_metadata.get(
                    "safety_rejected",
                    False,
                )
            )

            record["safety_reason"] = (
                llm_metadata.get(
                    "safety_reason",
                    None,
                )
            )

            record["api_attempts"] = (
                llm_metadata.get(
                    "api_attempts",
                    0,
                )
            )

            record["transient_retry_count"] = (
                llm_metadata.get(
                    "transient_retry_count",
                    0,
                )
            )

            record["final_api_status"] = (
                llm_metadata.get(
                    "final_api_status",
                    "",
                )
            )

            supervisor_records.append(
                record
            )

            selected_policy = decision[
                "selected_policy"
            ]

            print(
                f"  Policy: "
                f"{current_policy} -> "
                f"{selected_policy}"
            )

            print(
                f"  Diagnosis: "
                f"{decision['diagnosis']}"
            )

            print(
                f"  Reason: "
                f"{decision['reason']}"
            )

            print(
                f"  Confidence: "
                f"{decision['confidence']}"
            )

            print(
                f"  Latency: "
                f"{llm_metadata['latency_seconds']:.3f}s"
            )

            print(
                f"  Valid response: "
                f"{llm_metadata['valid_response']}"
            )

            print(
                f"  Fallback: "
                f"{llm_metadata['used_fallback']}"
            )

            current_policy = (
                selected_policy
            )

            apply_policy_to_coordination(
                current_policy,
                coordination,
            )

        state = build_agent_state(
            previous_result,
            env,
        )

        power_message = (
            power_agent.propose_action(
                state
            )
        )

        resource_message = (
            resource_agent.propose_action(
                state
            )
        )

        initial_power = (
            power_message["proposal"]
        )

        allocation = (
            resource_message["proposal"]
        )

        initial_result = (
            env.evaluate_action(
                initial_power,
                allocation,
            )
        )

        # Suppress verbose coordination output.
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
                initial_result[
                    "interference"
                ],
                env,
            )

        final_result = env.step(
            final_power,
            final_allocation,
        )

        results.append(
            final_result
        )

        step_rows.append(
            {
                "controller": "llm_adaptive",
                "seed": seed,
                "step": step,
                "scenario": target_scenario,
                "policy": current_policy,
                "initial_power": (
                    initial_power
                ),
                "final_power": (
                    final_power
                ),
                "throughput": (
                    final_result[
                        "throughput"
                    ]
                ),
                "interference": (
                    final_result[
                        "interference"
                    ]
                ),
                "energy": (
                    final_result[
                        "energy"
                    ]
                ),
                "reward": (
                    final_result[
                        "reward"
                    ]
                ),
                "delay": (
                    final_result[
                        "avg_delay"
                    ]
                ),
                "fairness": (
                    final_result[
                        "fairness"
                    ]
                ),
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
                    or
                    coordination_log.get(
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


def summarize_llm_run(
    results,
    step_rows,
    supervisor_records,
):
    """
    Summarize the Gemini controller including both network
    and LLM-level metrics.
    """

    base_summary = summarize_run(
        controller="llm_adaptive",
        seed=PILOT_SEED,
        results=results,
        step_rows=step_rows,
        supervisor_records=(
            supervisor_records
        ),
    )

    if supervisor_records:
        latencies = [
            record["latency_seconds"]
            for record
            in supervisor_records
        ]

        valid_count = sum(
            1
            for record
            in supervisor_records
            if record[
                "valid_response"
            ]
        )

        fallback_count = sum(
            1
            for record
            in supervisor_records
            if record[
                "llm_used_fallback"
            ]
        )

        base_summary[
            "avg_llm_latency_seconds"
        ] = (
            sum(latencies)
            / len(latencies)
        )

        base_summary[
            "valid_llm_responses"
        ] = valid_count

        base_summary[
            "llm_fallbacks"
        ] = fallback_count

    else:
        base_summary[
            "avg_llm_latency_seconds"
        ] = 0.0

        base_summary[
            "valid_llm_responses"
        ] = 0

        base_summary[
            "llm_fallbacks"
        ] = 0

    return base_summary


def save_csv(
    rows,
    filename,
    fieldnames,
):
    with open(
        filename,
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)


def run_experiment():

    os.makedirs(
        os.path.join(
            PROJECT_ROOT,
            "results",
        ),
        exist_ok=True,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    results_directory = os.path.join(
        PROJECT_ROOT,
        "results",
    )

    summary_filename = os.path.join(
        results_directory,
        (
            "experiment_13_summary_"
            f"{timestamp}.csv"
        ),
    )

    decision_filename = os.path.join(
        results_directory,
        (
            "experiment_13_llm_decisions_"
            f"{timestamp}.csv"
        ),
    )

    step_filename = os.path.join(
        results_directory,
        (
            "experiment_13_llm_steps_"
            f"{timestamp}.csv"
        ),
    )

    print(
        "Experiment 13: Gemini Dynamic "
        "Supervisor Pilot"
    )

    print(
        f"Seed: {PILOT_SEED}"
    )

    print(
        f"Dynamic phases: "
        f"{DYNAMIC_PHASES}"
    )

    print(
        f"Steps per controller: "
        f"{TOTAL_STEPS}"
    )

    print(
        "Expected live Gemini calls: 5"
    )

    #
    # 1. Fixed moderate policy
    #
    print(
        "\n===== Running Fixed Controller ====="
    )

    (
        fixed_results,
        fixed_steps,
        fixed_records,
    ) = run_dynamic_mode(
        controller_type="fixed",
        seed=PILOT_SEED,
    )

    fixed_summary = summarize_run(
        controller="fixed",
        seed=PILOT_SEED,
        results=fixed_results,
        step_rows=fixed_steps,
        supervisor_records=(
            fixed_records
        ),
    )

    #
    # 2. Deterministic adaptive supervisor
    #
    print(
        "\n===== Running Deterministic "
        "Adaptive Controller ====="
    )

    (
        deterministic_results,
        deterministic_steps,
        deterministic_records,
    ) = run_dynamic_mode(
        controller_type="adaptive",
        seed=PILOT_SEED,
    )

    deterministic_summary = summarize_run(
        controller="deterministic_adaptive",
        seed=PILOT_SEED,
        results=deterministic_results,
        step_rows=deterministic_steps,
        supervisor_records=(
            deterministic_records
        ),
    )

    #
    # 3. Gemini adaptive supervisor
    #
    (
        llm_results,
        llm_steps,
        llm_records,
    ) = run_llm_dynamic_mode(
        seed=PILOT_SEED
    )

    llm_summary = summarize_llm_run(
        results=llm_results,
        step_rows=llm_steps,
        supervisor_records=llm_records,
    )

    #
    # Summary output
    #
    summaries = [
        fixed_summary,
        deterministic_summary,
        llm_summary,
    ]

    # Add empty LLM fields to non-LLM controllers
    # so all CSV rows have the same columns.
    for summary in summaries:
        summary.setdefault(
            "avg_llm_latency_seconds",
            "",
        )

        summary.setdefault(
            "valid_llm_responses",
            "",
        )

        summary.setdefault(
            "llm_fallbacks",
            "",
        )

    summary_fieldnames = [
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
        "avg_llm_latency_seconds",
        "valid_llm_responses",
        "llm_fallbacks",
    ]

    save_csv(
        summaries,
        summary_filename,
        summary_fieldnames,
    )

    #
    # Gemini decision log
    #
    decision_rows = []

    for record in llm_records:
        decision_rows.append(
            {
                "seed": record["seed"],
                "step": record["step"],
                "scenario": (
                    record["scenario"]
                ),
                "current_policy": (
                    record[
                        "current_policy"
                    ]
                ),
                "selected_policy": (
                    record[
                        "selected_policy"
                    ]
                ),
                "policy_changed": (
                    record[
                        "policy_changed"
                    ]
                ),
                "diagnosis": (
                    record["diagnosis"]
                ),
                "reason": (
                    record["reason"]
                ),
                "confidence": (
                    record["confidence"]
                ),
                "review_after_steps": (
                    record[
                        "review_after_steps"
                    ]
                ),
                "provider": (
                    record["provider"]
                ),
                "model": (
                    record["model"]
                ),
                "latency_seconds": (
                    record[
                        "latency_seconds"
                    ]
                ),
                "valid_response": (
                    record[
                        "valid_response"
                    ]
                ),
                "used_fallback": (
                    record[
                        "llm_used_fallback"
                    ]
                ),
                "error": (
                    record["llm_error"]
                ),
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
        "provider",
        "model",
        "latency_seconds",
        "valid_response",
        "used_fallback",
        "error",
    ]

    save_csv(
        decision_rows,
        decision_filename,
        decision_fieldnames,
    )

    #
    # Gemini per-step results
    #
    step_fieldnames = [
        "controller",
        "seed",
        "step",
        "scenario",
        "policy",
        "initial_power",
        "final_power",
        "throughput",
        "interference",
        "energy",
        "reward",
        "delay",
        "fairness",
        "conflict_detected",
        "action_changed",
    ]

    save_csv(
        llm_steps,
        step_filename,
        step_fieldnames,
    )

    #
    # Console summary
    #
    print(
        "\n===== Experiment 13 Summary ====="
    )

    for summary in summaries:
        print(summary)

    print(
        "\n===== Gemini Supervisor Decisions ====="
    )

    for record in llm_records:
        print(
            f"Step {record['step']} | "
            f"Scenario={record['scenario']} | "
            f"{record['current_policy']} -> "
            f"{record['selected_policy']} | "
            f"Changed={record['policy_changed']} | "
            f"Confidence={record['confidence']} | "
            f"Latency="
            f"{record['latency_seconds']:.3f}s | "
            f"Valid="
            f"{record['valid_response']} | "
            f"Fallback="
            f"{record['llm_used_fallback']}"
        )

        print(
            f"  Diagnosis: "
            f"{record['diagnosis']}"
        )

        print(
            f"  Reason: "
            f"{record['reason']}"
        )

    print(
        f"\nSaved summary to: "
        f"{summary_filename}"
    )

    print(
        f"Saved Gemini decisions to: "
        f"{decision_filename}"
    )

    print(
        f"Saved Gemini step results to: "
        f"{step_filename}"
    )


if __name__ == "__main__":
    run_experiment()