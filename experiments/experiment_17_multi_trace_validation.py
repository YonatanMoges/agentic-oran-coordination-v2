import os
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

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


DATASET_ROOT = Path(
    "../external_datasets/oran_original"
)

EVALUATION_TRACES = [
    {
        "scenario": "users_0_0_1",
        "trial": "Trial_1",
        "label": "single_embb",
    },
    {
        "scenario": "users_0_1_2",
        "trial": "Trial_1",
        "label": "light_mixed",
    },
    {
        "scenario": "users_1_1_1",
        "trial": "Trial_1",
        "label": "balanced_three_slice",
    },
    {
        "scenario": "users_1_2_3",
        "trial": "Trial_1",
        "label": "medium_mixed",
    },
    {
        "scenario": "users_1_3_5",
        "trial": "Trial_1",
        "label": "heavy_mixed",
    },
    {
        "scenario": "users_3_3_4",
        "trial": "Trial_2",
        "label": "dense_mixed",
    },
]


METRICS = [
    "throughput",
    "interference",
    "energy",
    "reward",
    "avg_delay",
    "fairness",
]


def run_controller(
    env,
    use_negotiation,
):
    power_agent = PowerAgent()
    resource_agent = ResourceAgent()

    records = []

    proposal_counts = Counter()
    reason_counts = Counter()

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
            for ue, user
            in env.users.items()
            if user["buffer"] > 0
        ]

        if not active_users:
            continue

        active_steps += 1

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

        initial_allocation = (
            resource_message["proposal"]
        )

        proposal_counts[
            initial_power
        ] += 1

        reason_counts[
            power_message["reason"]
        ] += 1

        initial_result = (
            env.evaluate_action(
                initial_power,
                initial_allocation,
            )
        )

        predicted_interference = (
            initial_result["interference"]
        )

        if use_negotiation:
            (
                final_power,
                final_allocation,
                coordination_log,
            ) = proposed_coordination(
                power_message=power_message,
                resource_message=resource_message,
                interference=(
                    predicted_interference
                ),
                env=env,
            )

        else:
            (
                final_power,
                final_allocation,
                coordination_log,
            ) = baseline_coordination(
                power=initial_power,
                allocation=(
                    initial_allocation
                ),
            )

        result = env.evaluate_action(
            final_power,
            final_allocation,
        )

        conflict_detected = (
            coordination_log.get(
                "conflict_detected",
                False,
            )
        )

        power_changed = (
            final_power
            != initial_power
        )

        allocation_changed = (
            final_allocation
            != initial_allocation
        )

        if conflict_detected:
            conflict_count += 1

        if power_changed:
            power_change_count += 1

        if allocation_changed:
            allocation_change_count += 1

        measured_total_throughput = sum(
            user[
                "measured_throughput"
            ]
            for user
            in env.users.values()
        )

        measured_requested_prbs = sum(
            user[
                "requested_prbs"
            ]
            for user
            in env.users.values()
        )

        measured_granted_prbs = sum(
            user[
                "granted_prbs"
            ]
            for user
            in env.users.values()
        )

        records.append(
            {
                "trace_index": index,
                "timestamp": (
                    env.current_timestamp
                ),
                "active_user_count": (
                    len(active_users)
                ),
                "active_users": ",".join(
                    active_users
                ),
                "initial_power": (
                    initial_power
                ),
                "final_power": (
                    final_power
                ),
                "power_changed": (
                    power_changed
                ),
                "allocation_changed": (
                    allocation_changed
                ),
                "conflict_detected": (
                    conflict_detected
                ),
                "predicted_initial_interference": (
                    predicted_interference
                ),
                "throughput": (
                    result["throughput"]
                ),
                "interference": (
                    result["interference"]
                ),
                "energy": (
                    result["energy"]
                ),
                "reward": (
                    result["reward"]
                ),
                "avg_delay": (
                    result.get(
                        "avg_delay",
                        0.0,
                    )
                ),
                "fairness": (
                    result.get(
                        "fairness",
                        0.0,
                    )
                ),
                "measured_total_throughput": (
                    measured_total_throughput
                ),
                "measured_requested_prbs": (
                    measured_requested_prbs
                ),
                "measured_granted_prbs": (
                    measured_granted_prbs
                ),
                "normalized_poweragent_throughput": (
                    state["throughput"]
                ),
                "normalized_poweragent_buffer": (
                    state["buffer"]
                ),
                "aggregate_channel_quality": (
                    state[
                        "channel_quality"
                    ]
                ),
                "observed_interference_proxy": (
                    state["interference"]
                ),
            }
        )

    df = pd.DataFrame(records)

    summary = {
        "active_steps": active_steps,
        "conflicts_detected": (
            conflict_count
        ),
        "conflict_rate": (
            conflict_count
            / active_steps
            if active_steps > 0
            else 0.0
        ),
        "power_changes": (
            power_change_count
        ),
        "allocation_changes": (
            allocation_change_count
        ),
        "power_low": (
            proposal_counts["low"]
        ),
        "power_medium": (
            proposal_counts["medium"]
        ),
        "power_high": (
            proposal_counts["high"]
        ),
        "power_low_rate": (
            proposal_counts["low"]
            / active_steps
            if active_steps > 0
            else 0.0
        ),
        "power_medium_rate": (
            proposal_counts["medium"]
            / active_steps
            if active_steps > 0
            else 0.0
        ),
        "power_high_rate": (
            proposal_counts["high"]
            / active_steps
            if active_steps > 0
            else 0.0
        ),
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

    return (
        df,
        summary,
        proposal_counts,
        reason_counts,
    )


def scenario_composition(
    scenario_name,
):
    parts = scenario_name.split("_")

    if len(parts) != 4:
        return {
            "mmtc_users": None,
            "urllc_users": None,
            "embb_users": None,
            "total_users": None,
        }

    mmtc = int(parts[1])
    urllc = int(parts[2])
    embb = int(parts[3])

    return {
        "mmtc_users": mmtc,
        "urllc_users": urllc,
        "embb_users": embb,
        "total_users": (
            mmtc
            + urllc
            + embb
        ),
    }


def run_trace(
    trace_config,
):
    scenario = (
        trace_config["scenario"]
    )

    trial = trace_config["trial"]
    label = trace_config["label"]

    trace_path = (
        DATASET_ROOT
        / scenario
        / trial
    )

    if not trace_path.exists():
        raise FileNotFoundError(
            f"Trace path not found: "
            f"{trace_path}"
        )

    print(
        "\n"
        + "=" * 70
    )

    print(
        f"SCENARIO: {scenario}"
    )

    print(
        f"TRIAL: {trial}"
    )

    print(
        f"LABEL: {label}"
    )

    print(
        f"PATH: {trace_path}"
    )

    print(
        "=" * 70
    )

    baseline_env = (
        TraceDrivenORANEnvironment(
            trace_path
        )
    )

    negotiated_env = (
        TraceDrivenORANEnvironment(
            trace_path
        )
    )

    print(
        "\nRunning baseline..."
    )

    (
        baseline_df,
        baseline_summary,
        baseline_proposals,
        baseline_reasons,
    ) = run_controller(
        baseline_env,
        use_negotiation=False,
    )

    print(
        "\nRunning negotiated controller..."
    )

    (
        negotiated_df,
        negotiated_summary,
        negotiated_proposals,
        negotiated_reasons,
    ) = run_controller(
        negotiated_env,
        use_negotiation=True,
    )

    baseline_df["controller"] = (
        "baseline"
    )

    negotiated_df["controller"] = (
        "negotiated"
    )

    baseline_df["scenario"] = (
        scenario
    )

    negotiated_df["scenario"] = (
        scenario
    )

    baseline_df["trial"] = trial
    negotiated_df["trial"] = trial

    baseline_df["label"] = label
    negotiated_df["label"] = label

    composition = (
        scenario_composition(
            scenario
        )
    )

    comparison = {
        "scenario": scenario,
        "trial": trial,
        "label": label,
        **composition,
        "total_trace_rows": (
            len(
                baseline_env.trace
            )
        ),
        "active_steps": (
            baseline_summary[
                "active_steps"
            ]
        ),
        "conflicts_detected": (
            negotiated_summary[
                "conflicts_detected"
            ]
        ),
        "conflict_rate": (
            negotiated_summary[
                "conflict_rate"
            ]
        ),
        "power_changes": (
            negotiated_summary[
                "power_changes"
            ]
        ),
        "allocation_changes": (
            negotiated_summary[
                "allocation_changes"
            ]
        ),
        "power_low": (
            baseline_summary[
                "power_low"
            ]
        ),
        "power_medium": (
            baseline_summary[
                "power_medium"
            ]
        ),
        "power_high": (
            baseline_summary[
                "power_high"
            ]
        ),
        "power_low_rate": (
            baseline_summary[
                "power_low_rate"
            ]
        ),
        "power_medium_rate": (
            baseline_summary[
                "power_medium_rate"
            ]
        ),
        "power_high_rate": (
            baseline_summary[
                "power_high_rate"
            ]
        ),
    }

    for metric in METRICS:
        baseline_key = (
            f"avg_{metric}"
            if metric
            not in [
                "avg_delay",
            ]
            else metric
        )

        if metric == "avg_delay":
            baseline_value = (
                baseline_summary[
                    "avg_delay"
                ]
            )

            negotiated_value = (
                negotiated_summary[
                    "avg_delay"
                ]
            )

        else:
            baseline_value = (
                baseline_summary[
                    f"avg_{metric}"
                ]
            )

            negotiated_value = (
                negotiated_summary[
                    f"avg_{metric}"
                ]
            )

        comparison[
            f"baseline_{metric}"
        ] = baseline_value

        comparison[
            f"negotiated_{metric}"
        ] = negotiated_value

        comparison[
            f"delta_{metric}"
        ] = (
            negotiated_value
            - baseline_value
        )

        if baseline_value != 0:
            comparison[
                f"percent_delta_{metric}"
            ] = (
                (
                    negotiated_value
                    - baseline_value
                )
                / abs(
                    baseline_value
                )
                * 100.0
            )

        else:
            comparison[
                f"percent_delta_{metric}"
            ] = 0.0

    print(
        "\n--- POWER PROPOSALS ---"
    )

    print(
        "Low:",
        baseline_proposals["low"],
    )

    print(
        "Medium:",
        baseline_proposals["medium"],
    )

    print(
        "High:",
        baseline_proposals["high"],
    )

    print(
        "\n--- POWER AGENT REASONS ---"
    )

    for reason, count in (
        baseline_reasons.most_common()
    ):
        print(
            f"{count} - {reason}"
        )

    print(
        "\n--- CONTROLLER COMPARISON ---"
    )

    for metric in METRICS:
        if metric == "avg_delay":
            b = baseline_summary[
                "avg_delay"
            ]

            n = negotiated_summary[
                "avg_delay"
            ]

        else:
            b = baseline_summary[
                f"avg_{metric}"
            ]

            n = negotiated_summary[
                f"avg_{metric}"
            ]

        print(
            f"{metric}: "
            f"baseline={b:.6f}, "
            f"negotiated={n:.6f}, "
            f"delta={n - b:.6f}"
        )

    print(
        "\nConflict rate:",
        f"{comparison['conflict_rate'] * 100:.2f}%",
    )

    raw = pd.concat(
        [
            baseline_df,
            negotiated_df,
        ],
        ignore_index=True,
    )

    return (
        raw,
        comparison,
    )


def main():
    timestamp = (
        datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )
    )

    results_dir = Path(
        "results"
    )

    results_dir.mkdir(
        exist_ok=True
    )

    all_raw = []
    all_summaries = []

    print(
        "\nExperiment 17:"
        " Multi-Trace O-RAN Validation"
    )

    print(
        "\nCalibration trace is NOT "
        "included in this evaluation."
    )

    print(
        "The normalization anchors "
        "defined in TraceDrivenORANEnvironment "
        "remain fixed for all traces."
    )

    for trace_config in (
        EVALUATION_TRACES
    ):
        try:
            (
                raw,
                summary,
            ) = run_trace(
                trace_config
            )

            all_raw.append(raw)
            all_summaries.append(
                summary
            )

        except Exception as exc:
            print(
                "\nERROR while processing "
                f"{trace_config['scenario']}/"
                f"{trace_config['trial']}:"
            )

            print(
                repr(exc)
            )

            raise

    combined_raw = pd.concat(
        all_raw,
        ignore_index=True,
    )

    combined_summary = (
        pd.DataFrame(
            all_summaries
        )
    )

    raw_path = (
        results_dir
        / (
            "experiment_17_multi_trace_raw_"
            f"{timestamp}.csv"
        )
    )

    summary_path = (
        results_dir
        / (
            "experiment_17_multi_trace_summary_"
            f"{timestamp}.csv"
        )
    )

    combined_raw.to_csv(
        raw_path,
        index=False,
    )

    combined_summary.to_csv(
        summary_path,
        index=False,
    )

    print(
        "\n"
        + "=" * 70
    )

    print(
        "FINAL MULTI-TRACE SUMMARY"
    )

    print(
        "=" * 70
    )

    display_columns = [
        "scenario",
        "trial",
        "total_users",
        "active_steps",
        "conflict_rate",
        "power_low",
        "power_medium",
        "power_high",
        "delta_throughput",
        "delta_interference",
        "delta_energy",
        "delta_reward",
        "delta_avg_delay",
        "delta_fairness",
    ]

    print(
        combined_summary[
            display_columns
        ].to_string(
            index=False
        )
    )

    print(
        "\n"
        + "=" * 70
    )

    print(
        "MEAN EFFECT ACROSS "
        "EVALUATION TRACES"
    )

    print(
        "=" * 70
    )

    for metric in METRICS:
        delta_column = (
            f"delta_{metric}"
        )

        percent_column = (
            f"percent_delta_{metric}"
        )

        mean_delta = (
            combined_summary[
                delta_column
            ].mean()
        )

        mean_percent = (
            combined_summary[
                percent_column
            ].mean()
        )

        print(
            f"{metric}: "
            f"mean_delta={mean_delta:.6f}, "
            f"mean_percent_change="
            f"{mean_percent:.2f}%"
        )

    print(
        "\nSaved:"
    )

    print(raw_path)
    print(summary_path)


if __name__ == "__main__":
    main()