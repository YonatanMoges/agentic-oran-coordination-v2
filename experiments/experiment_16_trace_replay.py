import os
import sys
from datetime import datetime

import pandas as pd

sys.path.append(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

from agents import PowerAgent, ResourceAgent
from coordination import (
    baseline_coordination,
    proposed_coordination,
)
from trace_environment import TraceDrivenORANEnvironment


TRACE_PATH = (
    "../external_datasets/oran_original/"
    "users_1_1_2/Trial_5"
)


def run_controller(env, use_negotiation):
    power_agent = PowerAgent()
    resource_agent = ResourceAgent()

    records = []

    conflict_count = 0
    power_change_count = 0
    allocation_change_count = 0
    active_steps = 0

    for index in range(len(env.trace)):
        env.current_trace_index = index
        env._load_trace_row(index)

        state = env.get_state()

        active_users = [
            ue
            for ue, user in env.users.items()
            if user["buffer"] > 0
        ]

        if not active_users:
            continue

        active_steps += 1

        power_message = power_agent.propose_action(state)
        resource_message = resource_agent.propose_action(state)

        initial_power = power_message["proposal"]
        initial_allocation = resource_message["proposal"]

        initial_result = env.evaluate_action(
            initial_power,
            initial_allocation,
        )

        predicted_interference = initial_result[
            "interference"
        ]

        if use_negotiation:
            (
                final_power,
                final_allocation,
                coordination_log,
            ) = proposed_coordination(
                power_message=power_message,
                resource_message=resource_message,
                interference=predicted_interference,
                env=env,
            )
        else:
            (
                final_power,
                final_allocation,
                coordination_log,
            ) = baseline_coordination(
                power=initial_power,
                allocation=initial_allocation,
            )

        result = env.evaluate_action(
            final_power,
            final_allocation,
        )

        conflict_detected = coordination_log.get(
            "conflict_detected",
            False,
        )

        power_changed = (
            final_power != initial_power
        )

        allocation_changed = (
            final_allocation != initial_allocation
        )

        if conflict_detected:
            conflict_count += 1

        if power_changed:
            power_change_count += 1

        if allocation_changed:
            allocation_change_count += 1

        total_measured_throughput = sum(
            user["measured_throughput"]
            for user in env.users.values()
        )

        total_requested_prbs = sum(
            user["requested_prbs"]
            for user in env.users.values()
        )

        total_granted_prbs = sum(
            user["granted_prbs"]
            for user in env.users.values()
        )

        records.append(
            {
                "trace_index": index,
                "timestamp": env.current_timestamp,
                "active_user_count": len(active_users),
                "active_users": ",".join(active_users),
                "initial_power": initial_power,
                "final_power": final_power,
                "power_changed": power_changed,
                "allocation_changed": allocation_changed,
                "conflict_detected": conflict_detected,
                "predicted_initial_interference": (
                    predicted_interference
                ),
                "throughput": result["throughput"],
                "interference": result["interference"],
                "energy": result["energy"],
                "reward": result["reward"],
                "avg_delay": result.get(
                    "avg_delay",
                    0.0,
                ),
                "fairness": result.get(
                    "fairness",
                    0.0,
                ),
                "measured_total_throughput": (
                    total_measured_throughput
                ),
                "measured_requested_prbs": (
                    total_requested_prbs
                ),
                "measured_granted_prbs": (
                    total_granted_prbs
                ),
            }
        )

    df = pd.DataFrame(records)

    summary = {
        "active_steps": active_steps,
        "conflicts_detected": conflict_count,
        "power_changes": power_change_count,
        "allocation_changes": allocation_change_count,
        "avg_throughput": (
            df["throughput"].mean()
            if not df.empty
            else 0.0
        ),
        "avg_interference": (
            df["interference"].mean()
            if not df.empty
            else 0.0
        ),
        "avg_energy": (
            df["energy"].mean()
            if not df.empty
            else 0.0
        ),
        "avg_reward": (
            df["reward"].mean()
            if not df.empty
            else 0.0
        ),
        "avg_delay": (
            df["avg_delay"].mean()
            if not df.empty
            else 0.0
        ),
        "avg_fairness": (
            df["fairness"].mean()
            if not df.empty
            else 0.0
        ),
    }

    return df, summary


def main():
    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    os.makedirs(
        "results",
        exist_ok=True,
    )

    baseline_env = TraceDrivenORANEnvironment(
        TRACE_PATH
    )

    negotiated_env = TraceDrivenORANEnvironment(
        TRACE_PATH
    )

    print(
        "\n===== RUNNING BASELINE TRACE REPLAY ====="
    )

    (
        baseline_df,
        baseline_summary,
    ) = run_controller(
        baseline_env,
        use_negotiation=False,
    )

    print(
        "\n===== RUNNING NEGOTIATED TRACE REPLAY ====="
    )

    (
        negotiated_df,
        negotiated_summary,
    ) = run_controller(
        negotiated_env,
        use_negotiation=True,
    )

    baseline_df["controller"] = "baseline"
    negotiated_df["controller"] = "negotiated"

    raw = pd.concat(
        [
            baseline_df,
            negotiated_df,
        ],
        ignore_index=True,
    )

    summary = pd.DataFrame(
        [
            {
                "controller": "baseline",
                **baseline_summary,
            },
            {
                "controller": "negotiated",
                **negotiated_summary,
            },
        ]
    )

    raw_path = (
        "results/"
        f"experiment_16_trace_replay_raw_{timestamp}.csv"
    )

    summary_path = (
        "results/"
        f"experiment_16_trace_replay_summary_{timestamp}.csv"
    )

    raw.to_csv(
        raw_path,
        index=False,
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    print(
        "\n===== TRACE REPLAY SUMMARY ====="
    )

    print(
        summary.to_string(
            index=False
        )
    )

    print(
        "\n===== NEGOTIATED MINUS BASELINE ====="
    )

    for metric in [
        "avg_throughput",
        "avg_interference",
        "avg_energy",
        "avg_reward",
        "avg_delay",
        "avg_fairness",
    ]:
        baseline_value = (
            baseline_summary[metric]
        )

        negotiated_value = (
            negotiated_summary[metric]
        )

        difference = (
            negotiated_value
            - baseline_value
        )

        print(
            f"{metric}: {difference:.6f}"
        )

    print(
        "\nSaved:"
    )
    print(raw_path)
    print(summary_path)


if __name__ == "__main__":
    main()