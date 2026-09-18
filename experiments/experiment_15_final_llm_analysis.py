import os
import math
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import stats


RAW_FILES = [
    "results/experiment_14_raw_seeds_1-7-21_20260826_134812.csv",
    "results/experiment_14_raw_seeds_42-84-126_20260821_135307.csv",
    "results/experiment_14_raw_seeds_168-210-252_20260824_232101.csv",
    "results/experiment_14_raw_seeds_294_20260825_111556.csv",
]

DECISION_FILES = [
    "results/experiment_14_llm_decisions_seeds_1-7-21_20260826_134812.csv",
    "results/experiment_14_llm_decisions_seeds_42-84-126_20260821_135307.csv",
    "results/experiment_14_llm_decisions_seeds_168-210-252_20260824_232101.csv",
    "results/experiment_14_llm_decisions_seeds_294_20260825_111556.csv",
]

EXPECTED_SEEDS = [1, 7, 21, 42, 84, 126, 168, 210, 252, 294]

CONTROLLERS = [
    "fixed",
    "deterministic_adaptive",
    "llm_adaptive",
]

METRICS = [
    "avg_throughput",
    "avg_interference",
    "avg_energy",
    "avg_reward",
    "avg_delay",
    "avg_fairness",
]


def holm_adjust(p_values):
    """
    Holm-Bonferroni adjusted p-values.
    """
    p_values = np.asarray(p_values, dtype=float)
    n = len(p_values)

    order = np.argsort(p_values)
    adjusted_sorted = np.empty(n)

    running_max = 0.0

    for rank, idx in enumerate(order):
        adjusted = (n - rank) * p_values[idx]
        running_max = max(running_max, adjusted)
        adjusted_sorted[rank] = min(running_max, 1.0)

    adjusted = np.empty(n)

    for rank, idx in enumerate(order):
        adjusted[idx] = adjusted_sorted[rank]

    return adjusted


def paired_effect_size(diff):
    """
    Cohen's dz for paired observations.
    """
    diff = np.asarray(diff, dtype=float)

    if len(diff) < 2:
        return np.nan

    sd = np.std(diff, ddof=1)

    if sd == 0:
        return 0.0

    return np.mean(diff) / sd


def paired_confidence_interval(diff, confidence=0.95):
    diff = np.asarray(diff, dtype=float)

    n = len(diff)
    mean_diff = np.mean(diff)

    if n < 2:
        return mean_diff, np.nan, np.nan

    sem = stats.sem(diff)
    critical = stats.t.ppf((1 + confidence) / 2, df=n - 1)

    margin = critical * sem

    return mean_diff, mean_diff - margin, mean_diff + margin


def load_final_data():
    raw_frames = [pd.read_csv(path) for path in RAW_FILES]
    decision_frames = [pd.read_csv(path) for path in DECISION_FILES]

    raw = pd.concat(raw_frames, ignore_index=True)
    decisions = pd.concat(decision_frames, ignore_index=True)

    return raw, decisions


def validate_raw_data(raw):
    print("\n=== DATA VALIDATION ===")

    seeds = sorted(raw["seed"].unique().tolist())
    controllers = sorted(raw["controller"].unique().tolist())

    print("Seeds:", seeds)
    print("Controllers:", controllers)
    print("Raw rows:", len(raw))

    if seeds != EXPECTED_SEEDS:
        raise ValueError(
            f"Unexpected seeds. Expected {EXPECTED_SEEDS}, got {seeds}"
        )

    if sorted(CONTROLLERS) != controllers:
        raise ValueError(
            f"Unexpected controllers. Expected {CONTROLLERS}, got {controllers}"
        )

    counts = raw.groupby(["seed", "controller"]).size()

    if not (counts == 1).all():
        print(counts[counts != 1])
        raise ValueError(
            "Each seed/controller pair must appear exactly once."
        )

    expected_rows = len(EXPECTED_SEEDS) * len(CONTROLLERS)

    if len(raw) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} rows, got {len(raw)}"
        )

    print("Validation passed: 10 paired seeds × 3 controllers.")


def controller_summary(raw):
    rows = []

    for controller in CONTROLLERS:
        subset = raw[raw["controller"] == controller]

        row = {
            "controller": controller,
            "seeds": len(subset),
        }

        for metric in METRICS:
            row[f"{metric}_mean"] = subset[metric].mean()
            row[f"{metric}_std"] = subset[metric].std(ddof=1)

        if "policy_switches" in subset.columns:
            row["policy_switches_mean"] = subset["policy_switches"].mean()
            row["policy_switches_std"] = subset["policy_switches"].std(ddof=1)

        rows.append(row)

    return pd.DataFrame(rows)


def paired_comparison(raw, controller_a, controller_b):
    """
    Difference is controller_b - controller_a.
    """

    rows = []

    a = (
        raw[raw["controller"] == controller_a]
        .set_index("seed")
        .sort_index()
    )

    b = (
        raw[raw["controller"] == controller_b]
        .set_index("seed")
        .sort_index()
    )

    for metric in METRICS:
        x = a[metric].to_numpy()
        y = b[metric].to_numpy()

        diff = y - x

        mean_diff, ci_low, ci_high = paired_confidence_interval(diff)

        t_stat, p_value = stats.ttest_rel(y, x)

        try:
            wilcoxon_stat, wilcoxon_p = stats.wilcoxon(
                y,
                x,
                zero_method="wilcox",
                alternative="two-sided",
            )
        except ValueError:
            wilcoxon_stat = np.nan
            wilcoxon_p = np.nan

        rows.append({
            "comparison": f"{controller_b}_vs_{controller_a}",
            "metric": metric,
            "controller_a_mean": np.mean(x),
            "controller_b_mean": np.mean(y),
            "mean_difference_b_minus_a": mean_diff,
            "ci95_low": ci_low,
            "ci95_high": ci_high,
            "paired_t_statistic": t_stat,
            "paired_t_p_value": p_value,
            "wilcoxon_statistic": wilcoxon_stat,
            "wilcoxon_p_value": wilcoxon_p,
            "cohens_dz": paired_effect_size(diff),
        })

    result = pd.DataFrame(rows)

    result["paired_t_p_holm"] = holm_adjust(
        result["paired_t_p_value"].values
    )

    valid_wilcoxon = result["wilcoxon_p_value"].notna()

    result["wilcoxon_p_holm"] = np.nan

    if valid_wilcoxon.any():
        result.loc[valid_wilcoxon, "wilcoxon_p_holm"] = holm_adjust(
            result.loc[valid_wilcoxon, "wilcoxon_p_value"].values
        )

    return result


def llm_reliability_summary(raw, decisions):
    llm_raw = raw[raw["controller"] == "llm_adaptive"].copy()

    total_reviews = len(decisions)

    valid_responses = int(decisions["valid_response"].fillna(False).sum())
    fallbacks = int(decisions["used_fallback"].fillna(False).sum())
    safety_rejections = int(decisions["safety_rejected"].fillna(False).sum())

    api_attempts = decisions["api_attempts"].fillna(0).sum()
    transient_retries = decisions["transient_retry_count"].fillna(0).sum()

    latency = decisions["latency_seconds"].dropna()

    summary = {
        "seeds": len(llm_raw),
        "total_supervisor_reviews": total_reviews,
        "valid_llm_responses": valid_responses,
        "valid_response_rate": (
            valid_responses / total_reviews if total_reviews else np.nan
        ),
        "llm_fallbacks": fallbacks,
        "fallback_rate": (
            fallbacks / total_reviews if total_reviews else np.nan
        ),
        "safety_rejections": safety_rejections,
        "safety_rejection_rate": (
            safety_rejections / total_reviews if total_reviews else np.nan
        ),
        "total_api_attempts": api_attempts,
        "transient_retries": transient_retries,
        "mean_latency_seconds": latency.mean(),
        "std_latency_seconds": latency.std(ddof=1),
        "median_latency_seconds": latency.median(),
        "min_latency_seconds": latency.min(),
        "max_latency_seconds": latency.max(),
        "mean_policy_switches_per_seed": llm_raw["policy_switches"].mean(),
        "std_policy_switches_per_seed": llm_raw["policy_switches"].std(ddof=1),
    }

    return pd.DataFrame([summary])


def policy_transition_summary(decisions):
    transitions = decisions.groupby(
        ["current_policy", "selected_policy"]
    ).size().reset_index(name="count")

    return transitions.sort_values(
        "count",
        ascending=False
    ).reset_index(drop=True)


def main():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    os.makedirs("results", exist_ok=True)

    raw, decisions = load_final_data()

    validate_raw_data(raw)

    raw = raw.sort_values(
        ["seed", "controller"]
    ).reset_index(drop=True)

    decisions = decisions.sort_values(
        ["seed", "step"]
    ).reset_index(drop=True)

    summary = controller_summary(raw)

    llm_vs_fixed = paired_comparison(
        raw,
        controller_a="fixed",
        controller_b="llm_adaptive",
    )

    llm_vs_deterministic = paired_comparison(
        raw,
        controller_a="deterministic_adaptive",
        controller_b="llm_adaptive",
    )

    paired_stats = pd.concat(
        [llm_vs_fixed, llm_vs_deterministic],
        ignore_index=True,
    )

    reliability = llm_reliability_summary(raw, decisions)
    transitions = policy_transition_summary(decisions)

    raw_path = (
        f"results/experiment_15_final_raw_{timestamp}.csv"
    )

    summary_path = (
        f"results/experiment_15_final_summary_{timestamp}.csv"
    )

    stats_path = (
        f"results/experiment_15_paired_stats_{timestamp}.csv"
    )

    reliability_path = (
        f"results/experiment_15_llm_reliability_{timestamp}.csv"
    )

    transitions_path = (
        f"results/experiment_15_policy_transitions_{timestamp}.csv"
    )

    decisions_path = (
        f"results/experiment_15_final_llm_decisions_{timestamp}.csv"
    )

    raw.to_csv(raw_path, index=False)
    summary.to_csv(summary_path, index=False)
    paired_stats.to_csv(stats_path, index=False)
    reliability.to_csv(reliability_path, index=False)
    transitions.to_csv(transitions_path, index=False)
    decisions.to_csv(decisions_path, index=False)

    print("\n=== FINAL 10-SEED CONTROLLER SUMMARY ===")
    print(summary.to_string(index=False))

    print("\n=== FINAL PAIRED STATISTICS ===")
    print(
        paired_stats[
            [
                "comparison",
                "metric",
                "mean_difference_b_minus_a",
                "ci95_low",
                "ci95_high",
                "paired_t_p_value",
                "paired_t_p_holm",
                "wilcoxon_p_value",
                "wilcoxon_p_holm",
                "cohens_dz",
            ]
        ].to_string(index=False)
    )

    print("\n=== GUARDED LLM RELIABILITY ===")
    print(reliability.to_string(index=False))

    print("\n=== LLM POLICY TRANSITIONS ===")
    print(transitions.to_string(index=False))

    print("\nSaved:")
    print(raw_path)
    print(summary_path)
    print(stats_path)
    print(reliability_path)
    print(transitions_path)
    print(decisions_path)


if __name__ == "__main__":
    main()