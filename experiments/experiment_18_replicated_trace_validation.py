import io
import os
import sys
from collections import Counter
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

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


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_ROOT = Path(
    "../external_datasets/oran_original"
)

# Trial 5 from users_1_1_2 was used for calibration and is
# deliberately excluded from this replicated evaluation.
EVALUATION_SCENARIOS = [
    "users_0_1_2",
    "users_1_1_1",
    "users_1_2_3",
    "users_1_3_5",
]

EVALUATION_TRIALS = [
    "Trial_1",
    "Trial_2",
    "Trial_3",
]

# Suppress the very verbose negotiation printout while running
# hundreds of trace steps.
QUIET_COORDINATION = True


KPI_COLUMNS = [
    "throughput",
    "interference",
    "energy",
    "reward",
    "avg_delay",
    "fairness",
]


# ============================================================
# HELPERS
# ============================================================

def scenario_composition(scenario_name):
    """
    Extract mMTC, URLLC, and eMBB UE counts from a folder name
    such as users_1_2_3.
    """
    parts = scenario_name.split("_")

    if len(parts) != 4:
        raise ValueError(
            f"Unexpected scenario name: {scenario_name}"
        )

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


def holm_adjust(p_values):
    """
    Holm step-down correction.

    Returns adjusted p-values in the original metric order.
    """
    p_values = np.asarray(
        p_values,
        dtype=float,
    )

    n = len(p_values)

    order = np.argsort(
        p_values
    )

    adjusted = np.empty(
        n,
        dtype=float,
    )

    running_max = 0.0

    for rank, original_index in enumerate(
        order
    ):
        multiplier = (
            n - rank
        )

        value = (
            p_values[original_index]
            * multiplier
        )

        value = min(
            value,
            1.0,
        )

        running_max = max(
            running_max,
            value,
        )

        adjusted[
            original_index
        ] = running_max

    return adjusted


def mean_confidence_interval(
    differences,
    confidence=0.95,
):
    """
    Two-sided Student-t confidence interval for the mean paired
    difference.
    """
    x = np.asarray(
        differences,
        dtype=float,
    )

    n = len(x)

    mean_delta = float(
        np.mean(x)
    )

    if n < 2:
        return (
            mean_delta,
            np.nan,
            np.nan,
        )

    standard_error = (
        stats.sem(x)
    )

    critical_value = (
        stats.t.ppf(
            (1.0 + confidence)
            / 2.0,
            df=n - 1,
        )
    )

    margin = (
        critical_value
        * standard_error
    )

    return (
        mean_delta,
        mean_delta - margin,
        mean_delta + margin,
    )


# ============================================================
# CONTROLLER REPLAY
# ============================================================

def run_controller(
    env,
    use_negotiation,
):
    """
    Replay one trace using either baseline execution or explicit
    negotiation.

    Returns:
        raw per-step dataframe
        summary dictionary
        PowerAgent proposal counts
        PowerAgent reason counts
    """
    power_agent = PowerAgent()
    resource_agent = ResourceAgent()

    records = []

    proposal_counts = Counter()
    reason_counts = Counter()

    active_steps = 0
    conflict_count = 0
    power_change_count = 0
    allocation_change_count = 0

    for index in range(
        len(env.trace)
    ):
        env.current_trace_index = (
            index
        )

        env._load_trace_row(
            index
        )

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
            initial_result[
                "interference"
            ]
        )

        if use_negotiation:
            if QUIET_COORDINATION:
                buffer = io.StringIO()

                with redirect_stdout(
                    buffer
                ):
                    (
                        final_power,
                        final_allocation,
                        coordination_log,
                    ) = proposed_coordination(
                        power_message=(
                            power_message
                        ),
                        resource_message=(
                            resource_message
                        ),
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
                ) = proposed_coordination(
                    power_message=(
                        power_message
                    ),
                    resource_message=(
                        resource_message
                    ),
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
                    result[
                        "throughput"
                    ]
                ),
                "interference": (
                    result[
                        "interference"
                    ]
                ),
                "energy": (
                    result[
                        "energy"
                    ]
                ),
                "reward": (
                    result[
                        "reward"
                    ]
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
                    state[
                        "throughput"
                    ]
                ),
                "normalized_poweragent_buffer": (
                    state[
                        "buffer"
                    ]
                ),
                "aggregate_channel_quality": (
                    state[
                        "channel_quality"
                    ]
                ),
                "observed_interference_proxy": (
                    state[
                        "interference"
                    ]
                ),
            }
        )

    df = pd.DataFrame(
        records
    )

    summary = {
        "active_steps": (
            active_steps
        ),
        "conflicts_detected": (
            conflict_count
        ),
        "conflict_rate": (
            conflict_count
            / active_steps
            if active_steps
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
            if active_steps
            else 0.0
        ),
        "power_medium_rate": (
            proposal_counts[
                "medium"
            ]
            / active_steps
            if active_steps
            else 0.0
        ),
        "power_high_rate": (
            proposal_counts["high"]
            / active_steps
            if active_steps
            else 0.0
        ),
    }

    for metric in KPI_COLUMNS:
        summary[
            f"avg_{metric}"
        ] = (
            df[metric].mean()
            if not df.empty
            else 0.0
        )

    return (
        df,
        summary,
        proposal_counts,
        reason_counts,
    )


# ============================================================
# SINGLE TRIAL
# ============================================================

def run_trial(
    scenario,
    trial,
):
    trace_path = (
        DATASET_ROOT
        / scenario
        / trial
    )

    if not trace_path.exists():
        raise FileNotFoundError(
            f"Missing trace: "
            f"{trace_path}"
        )

    composition = (
        scenario_composition(
            scenario
        )
    )

    print(
        "\n"
        + "=" * 70
    )

    print(
        f"{scenario} / {trial}"
    )

    print(
        f"Total UEs: "
        f"{composition['total_users']}"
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

    (
        baseline_df,
        baseline_summary,
        baseline_proposals,
        baseline_reasons,
    ) = run_controller(
        baseline_env,
        use_negotiation=False,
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

    baseline_df[
        "controller"
    ] = "baseline"

    negotiated_df[
        "controller"
    ] = "negotiated"

    for dataframe in [
        baseline_df,
        negotiated_df,
    ]:
        dataframe[
            "scenario"
        ] = scenario

        dataframe[
            "trial"
        ] = trial

        dataframe[
            "mmtc_users"
        ] = composition[
            "mmtc_users"
        ]

        dataframe[
            "urllc_users"
        ] = composition[
            "urllc_users"
        ]

        dataframe[
            "embb_users"
        ] = composition[
            "embb_users"
        ]

        dataframe[
            "total_users"
        ] = composition[
            "total_users"
        ]

    trial_summary = {
        "scenario": scenario,
        "trial": trial,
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

    for metric in KPI_COLUMNS:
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

        delta = (
            negotiated_value
            - baseline_value
        )

        if baseline_value != 0:
            percent_delta = (
                delta
                / abs(
                    baseline_value
                )
                * 100.0
            )

        else:
            percent_delta = (
                0.0
            )

        trial_summary[
            f"baseline_{metric}"
        ] = baseline_value

        trial_summary[
            f"negotiated_{metric}"
        ] = negotiated_value

        trial_summary[
            f"delta_{metric}"
        ] = delta

        trial_summary[
            f"percent_delta_{metric}"
        ] = percent_delta

    print(
        "Active steps:",
        trial_summary[
            "active_steps"
        ],
    )

    print(
        "Conflict rate:",
        f"{trial_summary['conflict_rate'] * 100:.2f}%",
    )

    print(
        "Power proposals:",
        f"low={trial_summary['power_low']},",
        f"medium={trial_summary['power_medium']},",
        f"high={trial_summary['power_high']}",
    )

    print(
        "Delta throughput:",
        f"{trial_summary['delta_throughput']:.4f}",
    )

    print(
        "Delta interference:",
        f"{trial_summary['delta_interference']:.4f}",
    )

    print(
        "Delta energy:",
        f"{trial_summary['delta_energy']:.4f}",
    )

    print(
        "Delta reward:",
        f"{trial_summary['delta_reward']:.4f}",
    )

    print(
        "Delta delay:",
        f"{trial_summary['delta_avg_delay']:.4f}",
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
        trial_summary,
    )


# ============================================================
# SCENARIO-LEVEL AGGREGATION
# ============================================================

def build_scenario_summary(
    trial_df,
):
    records = []

    for scenario, group in (
        trial_df.groupby(
            "scenario"
        )
    ):
        first = group.iloc[0]

        record = {
            "scenario": scenario,
            "mmtc_users": (
                first[
                    "mmtc_users"
                ]
            ),
            "urllc_users": (
                first[
                    "urllc_users"
                ]
            ),
            "embb_users": (
                first[
                    "embb_users"
                ]
            ),
            "total_users": (
                first[
                    "total_users"
                ]
            ),
            "num_trials": (
                len(group)
            ),
            "mean_active_steps": (
                group[
                    "active_steps"
                ].mean()
            ),
            "mean_conflict_rate": (
                group[
                    "conflict_rate"
                ].mean()
            ),
        }

        for metric in KPI_COLUMNS:
            record[
                f"mean_baseline_{metric}"
            ] = (
                group[
                    f"baseline_{metric}"
                ].mean()
            )

            record[
                f"std_baseline_{metric}"
            ] = (
                group[
                    f"baseline_{metric}"
                ].std(
                    ddof=1
                )
            )

            record[
                f"mean_negotiated_{metric}"
            ] = (
                group[
                    f"negotiated_{metric}"
                ].mean()
            )

            record[
                f"std_negotiated_{metric}"
            ] = (
                group[
                    f"negotiated_{metric}"
                ].std(
                    ddof=1
                )
            )

            record[
                f"mean_delta_{metric}"
            ] = (
                group[
                    f"delta_{metric}"
                ].mean()
            )

            record[
                f"std_delta_{metric}"
            ] = (
                group[
                    f"delta_{metric}"
                ].std(
                    ddof=1
                )
            )

            record[
                f"mean_percent_delta_{metric}"
            ] = (
                group[
                    f"percent_delta_{metric}"
                ].mean()
            )

        records.append(
            record
        )

    return pd.DataFrame(
        records
    )


# ============================================================
# PAIRED STATISTICAL ANALYSIS
# ============================================================

def build_statistical_summary(
    trial_df,
):
    records = []

    raw_t_p_values = []
    raw_w_p_values = []

    temporary = []

    for metric in KPI_COLUMNS:
        baseline = (
            trial_df[
                f"baseline_{metric}"
            ].to_numpy(
                dtype=float
            )
        )

        negotiated = (
            trial_df[
                f"negotiated_{metric}"
            ].to_numpy(
                dtype=float
            )
        )

        differences = (
            negotiated
            - baseline
        )

        (
            mean_delta,
            ci_lower,
            ci_upper,
        ) = mean_confidence_interval(
            differences
        )

        t_result = (
            stats.ttest_rel(
                negotiated,
                baseline,
            )
        )

        t_statistic = float(
            t_result.statistic
        )

        t_p_value = float(
            t_result.pvalue
        )

        # Wilcoxon cannot operate if every paired difference is
        # exactly zero. Handle this safely.
        if np.allclose(
            differences,
            0.0,
        ):
            w_statistic = 0.0
            w_p_value = 1.0

        else:
            try:
                w_result = (
                    stats.wilcoxon(
                        differences,
                        zero_method="wilcox",
                        alternative="two-sided",
                    )
                )

                w_statistic = float(
                    w_result.statistic
                )

                w_p_value = float(
                    w_result.pvalue
                )

            except ValueError:
                w_statistic = np.nan
                w_p_value = 1.0

        temporary.append(
            {
                "metric": metric,
                "n_trials": (
                    len(
                        differences
                    )
                ),
                "baseline_mean": float(
                    baseline.mean()
                ),
                "negotiated_mean": float(
                    negotiated.mean()
                ),
                "mean_delta": (
                    mean_delta
                ),
                "delta_std": float(
                    differences.std(
                        ddof=1
                    )
                ),
                "ci_95_lower": (
                    ci_lower
                ),
                "ci_95_upper": (
                    ci_upper
                ),
                "paired_t_statistic": (
                    t_statistic
                ),
                "paired_t_p_raw": (
                    t_p_value
                ),
                "wilcoxon_statistic": (
                    w_statistic
                ),
                "wilcoxon_p_raw": (
                    w_p_value
                ),
            }
        )

        raw_t_p_values.append(
            t_p_value
        )

        raw_w_p_values.append(
            w_p_value
        )

    adjusted_t = holm_adjust(
        raw_t_p_values
    )

    adjusted_w = holm_adjust(
        raw_w_p_values
    )

    for index, record in enumerate(
        temporary
    ):
        record[
            "paired_t_p_holm"
        ] = float(
            adjusted_t[index]
        )

        record[
            "wilcoxon_p_holm"
        ] = float(
            adjusted_w[index]
        )

        record[
            "paired_t_significant_0_05"
        ] = (
            adjusted_t[index]
            < 0.05
        )

        record[
            "wilcoxon_significant_0_05"
        ] = (
            adjusted_w[index]
            < 0.05
        )

        records.append(
            record
        )

    return pd.DataFrame(
        records
    )


# ============================================================
# MAIN
# ============================================================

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

    print(
        "\nExperiment 18:"
        " Replicated Multi-Trial Trace Validation"
    )

    print(
        "\nImportant:"
    )

    print(
        "- Calibration trace remains excluded."
    )

    print(
        "- Trace normalization remains fixed."
    )

    print(
        "- No scenario-specific retuning is performed."
    )

    print(
        "- Statistical tests use trial-level paired results."
    )

    all_raw = []
    trial_summaries = []

    total_expected_runs = (
        len(
            EVALUATION_SCENARIOS
        )
        * len(
            EVALUATION_TRIALS
        )
    )

    completed = 0

    for scenario in (
        EVALUATION_SCENARIOS
    ):
        for trial in (
            EVALUATION_TRIALS
        ):
            completed += 1

            print(
                f"\nRun {completed}/"
                f"{total_expected_runs}"
            )

            (
                raw,
                trial_summary,
            ) = run_trial(
                scenario,
                trial,
            )

            all_raw.append(
                raw
            )

            trial_summaries.append(
                trial_summary
            )

    combined_raw = pd.concat(
        all_raw,
        ignore_index=True,
    )

    trial_df = pd.DataFrame(
        trial_summaries
    )

    scenario_df = (
        build_scenario_summary(
            trial_df
        )
    )

    statistics_df = (
        build_statistical_summary(
            trial_df
        )
    )

    raw_path = (
        results_dir
        / (
            "experiment_18_replicated_raw_"
            f"{timestamp}.csv"
        )
    )

    trial_path = (
        results_dir
        / (
            "experiment_18_trial_summary_"
            f"{timestamp}.csv"
        )
    )

    scenario_path = (
        results_dir
        / (
            "experiment_18_scenario_summary_"
            f"{timestamp}.csv"
        )
    )

    statistics_path = (
        results_dir
        / (
            "experiment_18_statistics_"
            f"{timestamp}.csv"
        )
    )

    combined_raw.to_csv(
        raw_path,
        index=False,
    )

    trial_df.to_csv(
        trial_path,
        index=False,
    )

    scenario_df.to_csv(
        scenario_path,
        index=False,
    )

    statistics_df.to_csv(
        statistics_path,
        index=False,
    )

    print(
        "\n"
        + "=" * 80
    )

    print(
        "FINAL TRIAL-LEVEL SUMMARY"
    )

    print(
        "=" * 80
    )

    display_trial_columns = [
        "scenario",
        "trial",
        "total_users",
        "active_steps",
        "conflict_rate",
        "delta_throughput",
        "delta_interference",
        "delta_energy",
        "delta_reward",
        "delta_avg_delay",
        "delta_fairness",
    ]

    print(
        trial_df[
            display_trial_columns
        ].to_string(
            index=False
        )
    )

    print(
        "\n"
        + "=" * 80
    )

    print(
        "SCENARIO-LEVEL REPLICATION SUMMARY"
    )

    print(
        "=" * 80
    )

    scenario_display = [
        "scenario",
        "total_users",
        "num_trials",
        "mean_conflict_rate",
        "mean_delta_throughput",
        "std_delta_throughput",
        "mean_delta_interference",
        "std_delta_interference",
        "mean_delta_energy",
        "std_delta_energy",
        "mean_delta_reward",
        "std_delta_reward",
        "mean_delta_avg_delay",
        "std_delta_avg_delay",
        "mean_delta_fairness",
        "std_delta_fairness",
    ]

    print(
        scenario_df[
            scenario_display
        ].to_string(
            index=False
        )
    )

    print(
        "\n"
        + "=" * 80
    )

    print(
        "PAIRED STATISTICAL TESTS ACROSS "
        "12 TRIALS"
    )

    print(
        "=" * 80
    )

    stats_display = [
        "metric",
        "n_trials",
        "baseline_mean",
        "negotiated_mean",
        "mean_delta",
        "ci_95_lower",
        "ci_95_upper",
        "paired_t_p_raw",
        "paired_t_p_holm",
        "wilcoxon_p_raw",
        "wilcoxon_p_holm",
    ]

    print(
        statistics_df[
            stats_display
        ].to_string(
            index=False
        )
    )

    print(
        "\nSaved:"
    )

    print(
        raw_path
    )

    print(
        trial_path
    )

    print(
        scenario_path
    )

    print(
        statistics_path
    )


if __name__ == "__main__":
    main()