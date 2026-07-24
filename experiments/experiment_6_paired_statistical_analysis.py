# experiments/experiment_6_paired_statistical_analysis.py

import csv
import glob
import math
import os
import statistics
from datetime import datetime

from scipy import stats


METRICS = [
    "avg_throughput",
    "avg_interference",
    "avg_energy",
    "avg_reward",
    "avg_delay",
    "avg_fairness",
]


def find_latest_raw_file():
    files = glob.glob("results/experiment_5_raw_*.csv")

    if not files:
        raise FileNotFoundError(
            "No Experiment 5 raw CSV was found in results/."
        )

    return max(files, key=os.path.getmtime)


def load_rows(filename):
    with open(filename, "r", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def group_by_scenario_and_seed(rows):
    grouped = {}

    for row in rows:
        scenario = row["scenario"]
        seed = int(row["seed"])
        mode = row["mode"]

        key = (scenario, seed)

        grouped.setdefault(key, {})
        grouped[key][mode] = row

    return grouped


def paired_effect_size(differences):
    """
    Cohen's dz for paired samples:
    mean of paired differences divided by their sample standard deviation.
    """
    if len(differences) < 2:
        return 0.0

    difference_std = statistics.stdev(differences)

    if difference_std == 0:
        return 0.0

    return statistics.mean(differences) / difference_std


def confidence_interval_95(differences):
    count = len(differences)
    mean_difference = statistics.mean(differences)

    if count < 2:
        return mean_difference, mean_difference

    standard_error = statistics.stdev(differences) / math.sqrt(count)
    critical_value = stats.t.ppf(0.975, df=count - 1)

    margin = critical_value * standard_error

    return (
        mean_difference - margin,
        mean_difference + margin,
    )


def analyze_metric(baseline_values, proposed_values):
    differences = [
        proposed - baseline
        for baseline, proposed in zip(
            baseline_values,
            proposed_values,
        )
    ]

    mean_difference = statistics.mean(differences)
    std_difference = (
        statistics.stdev(differences)
        if len(differences) > 1
        else 0.0
    )

    ci_low, ci_high = confidence_interval_95(differences)

    t_statistic, p_value = stats.ttest_rel(
        proposed_values,
        baseline_values,
    )

    effect_size = paired_effect_size(differences)

    return {
        "mean_difference": round(mean_difference, 4),
        "std_difference": round(std_difference, 4),
        "ci_95_low": round(ci_low, 4),
        "ci_95_high": round(ci_high, 4),
        "t_statistic": round(float(t_statistic), 4),
        "p_value": round(float(p_value), 6),
        "cohens_dz": round(effect_size, 4),
    }


def run_analysis():
    raw_filename = find_latest_raw_file()
    rows = load_rows(raw_filename)
    grouped = group_by_scenario_and_seed(rows)

    scenarios = sorted(
        set(row["scenario"] for row in rows)
    )

    output_rows = []

    for scenario in scenarios:
        scenario_pairs = [
            (seed, modes)
            for (row_scenario, seed), modes in grouped.items()
            if row_scenario == scenario
        ]

        scenario_pairs.sort(key=lambda item: item[0])

        complete_pairs = [
            (seed, modes)
            for seed, modes in scenario_pairs
            if "baseline" in modes and "proposed" in modes
        ]

        if not complete_pairs:
            raise ValueError(
                f"No complete baseline/proposed pairs for {scenario}"
            )

        for metric in METRICS:
            baseline_values = [
                float(modes["baseline"][metric])
                for _, modes in complete_pairs
            ]

            proposed_values = [
                float(modes["proposed"][metric])
                for _, modes in complete_pairs
            ]

            analysis = analyze_metric(
                baseline_values,
                proposed_values,
            )

            output_rows.append(
                {
                    "scenario": scenario,
                    "metric": metric,
                    "paired_runs": len(complete_pairs),
                    "baseline_mean": round(
                        statistics.mean(baseline_values),
                        4,
                    ),
                    "proposed_mean": round(
                        statistics.mean(proposed_values),
                        4,
                    ),
                    **analysis,
                }
            )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = (
        f"results/experiment_6_paired_statistics_{timestamp}.csv"
    )

    fieldnames = [
        "scenario",
        "metric",
        "paired_runs",
        "baseline_mean",
        "proposed_mean",
        "mean_difference",
        "std_difference",
        "ci_95_low",
        "ci_95_high",
        "t_statistic",
        "p_value",
        "cohens_dz",
    ]

    with open(
        output_filename,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"Loaded raw data from: {raw_filename}")
    print("\n===== Experiment 6 Paired Statistical Results =====")

    for row in output_rows:
        print(row)

    print(f"\nSaved paired statistics to: {output_filename}")


if __name__ == "__main__":
    run_analysis()