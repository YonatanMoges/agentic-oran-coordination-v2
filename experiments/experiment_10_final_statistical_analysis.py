# experiments/experiment_10_final_statistical_analysis.py

import csv
import glob
import math
import os
import statistics
from datetime import datetime

from scipy import stats


PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

RESULTS_DIRECTORY = os.path.join(
    PROJECT_ROOT,
    "results",
)

ALPHA = 0.05

METRICS = [
    "avg_throughput",
    "avg_interference",
    "avg_energy",
    "avg_reward",
    "avg_delay",
    "avg_fairness",
]


def find_latest_experiment_9_raw_file():
    pattern = os.path.join(
        RESULTS_DIRECTORY,
        "experiment_9_final_raw_*.csv",
    )

    files = glob.glob(pattern)

    if not files:
        raise FileNotFoundError(
            "No Experiment 9 raw CSV found. Expected:\n"
            "results/experiment_9_final_raw_*.csv"
        )

    return max(files, key=os.path.getmtime)


def load_results(filename):
    rows = []

    with open(
        filename,
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        required_columns = {
            "scenario",
            "mode",
            "seed",
            *METRICS,
        }

        actual_columns = set(reader.fieldnames or [])
        missing_columns = required_columns - actual_columns

        if missing_columns:
            raise ValueError(
                "Experiment 9 raw CSV is missing columns: "
                f"{sorted(missing_columns)}"
            )

        for row in reader:
            parsed = dict(row)
            parsed["seed"] = int(row["seed"])

            for metric in METRICS:
                parsed[metric] = float(row[metric])

            rows.append(parsed)

    if not rows:
        raise ValueError(
            "Experiment 9 raw CSV contains no rows."
        )

    return rows


def get_scenarios(rows):
    scenarios = []

    for row in rows:
        scenario = row["scenario"]

        if scenario not in scenarios:
            scenarios.append(scenario)

    return scenarios


def get_paired_values(rows, scenario, metric):
    baseline = {
        row["seed"]: row[metric]
        for row in rows
        if (
            row["scenario"] == scenario
            and row["mode"] == "baseline"
        )
    }

    proposed = {
        row["seed"]: row[metric]
        for row in rows
        if (
            row["scenario"] == scenario
            and row["mode"] == "proposed"
        )
    }

    baseline_seeds = set(baseline)
    proposed_seeds = set(proposed)

    if baseline_seeds != proposed_seeds:
        raise ValueError(
            f"Seed mismatch for scenario={scenario}, "
            f"metric={metric}."
        )

    seeds = sorted(baseline_seeds)

    if len(seeds) < 2:
        raise ValueError(
            "At least two paired runs are required."
        )

    baseline_values = [
        baseline[seed]
        for seed in seeds
    ]

    proposed_values = [
        proposed[seed]
        for seed in seeds
    ]

    return seeds, baseline_values, proposed_values


def calculate_statistics(
    scenario,
    metric,
    seeds,
    baseline_values,
    proposed_values,
):
    differences = [
        proposed - baseline
        for baseline, proposed
        in zip(
            baseline_values,
            proposed_values,
        )
    ]

    paired_runs = len(differences)

    baseline_mean = statistics.mean(
        baseline_values
    )

    proposed_mean = statistics.mean(
        proposed_values
    )

    mean_difference = statistics.mean(
        differences
    )

    std_difference = statistics.stdev(
        differences
    )

    standard_error = (
        std_difference / math.sqrt(paired_runs)
    )

    degrees_of_freedom = paired_runs - 1

    t_critical = stats.t.ppf(
        1 - ALPHA / 2,
        degrees_of_freedom,
    )

    margin = t_critical * standard_error

    ci_low = mean_difference - margin
    ci_high = mean_difference + margin

    if std_difference == 0:
        if mean_difference == 0:
            t_statistic = 0.0
            p_value = 1.0
            cohens_dz = 0.0
        else:
            t_statistic = (
                math.inf
                if mean_difference > 0
                else -math.inf
            )
            p_value = 0.0
            cohens_dz = t_statistic
    else:
        test = stats.ttest_rel(
            proposed_values,
            baseline_values,
        )

        t_statistic = float(test.statistic)
        p_value = float(test.pvalue)

        cohens_dz = (
            mean_difference / std_difference
        )

    relative_change = None

    if baseline_mean != 0:
        relative_change = (
            mean_difference
            / abs(baseline_mean)
        ) * 100

    return {
        "scenario": scenario,
        "metric": metric,
        "paired_runs": paired_runs,
        "seeds": ",".join(
            str(seed)
            for seed in seeds
        ),
        "baseline_mean": baseline_mean,
        "proposed_mean": proposed_mean,
        "mean_difference_proposed_minus_baseline": (
            mean_difference
        ),
        "relative_change_percent": relative_change,
        "std_difference": std_difference,
        "ci_95_low": ci_low,
        "ci_95_high": ci_high,
        "t_statistic": t_statistic,
        "p_value_raw": p_value,
        "cohens_dz": cohens_dz,
    }


def holm_adjust(indexed_p_values):
    number_of_tests = len(indexed_p_values)

    sorted_tests = sorted(
        indexed_p_values,
        key=lambda item: item[1],
    )

    adjusted = {}
    running_maximum = 0.0

    for rank, (index, p_value) in enumerate(
        sorted_tests,
        start=1,
    ):
        multiplier = (
            number_of_tests - rank + 1
        )

        adjusted_value = min(
            1.0,
            p_value * multiplier,
        )

        running_maximum = max(
            running_maximum,
            adjusted_value,
        )

        adjusted[index] = running_maximum

    return adjusted


def apply_global_holm(rows):
    indexed_p_values = [
        (index, row["p_value_raw"])
        for index, row in enumerate(rows)
    ]

    adjusted = holm_adjust(
        indexed_p_values
    )

    for index, row in enumerate(rows):
        value = adjusted[index]

        row["p_value_holm_global"] = value
        row["significant_raw_0_05"] = (
            row["p_value_raw"] < ALPHA
        )
        row["significant_holm_global_0_05"] = (
            value < ALPHA
        )

    return rows


def apply_family_holm(rows):
    """
    One family per metric across the five scenarios.
    """

    families = {}

    for index, row in enumerate(rows):
        family_key = row["metric"]

        families.setdefault(
            family_key,
            [],
        ).append(
            (
                index,
                row["p_value_raw"],
            )
        )

    for family_tests in families.values():
        adjusted = holm_adjust(
            family_tests
        )

        for index, value in adjusted.items():
            rows[index][
                "p_value_holm_family"
            ] = value

            rows[index][
                "significant_holm_family_0_05"
            ] = value < ALPHA

    return rows


def round_rows(rows):
    fields = [
        "baseline_mean",
        "proposed_mean",
        "mean_difference_proposed_minus_baseline",
        "relative_change_percent",
        "std_difference",
        "ci_95_low",
        "ci_95_high",
        "t_statistic",
        "p_value_raw",
        "p_value_holm_global",
        "p_value_holm_family",
        "cohens_dz",
    ]

    rounded = []

    for row in rows:
        output = dict(row)

        for field in fields:
            value = output.get(field)

            if (
                isinstance(value, float)
                and math.isfinite(value)
            ):
                output[field] = round(
                    value,
                    6,
                )

        rounded.append(output)

    return rounded


def save_results(rows, filename):
    fieldnames = [
        "scenario",
        "metric",
        "paired_runs",
        "seeds",
        "baseline_mean",
        "proposed_mean",
        "mean_difference_proposed_minus_baseline",
        "relative_change_percent",
        "std_difference",
        "ci_95_low",
        "ci_95_high",
        "t_statistic",
        "p_value_raw",
        "p_value_holm_global",
        "p_value_holm_family",
        "significant_raw_0_05",
        "significant_holm_global_0_05",
        "significant_holm_family_0_05",
        "cohens_dz",
    ]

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


def print_summary(rows):
    print(
        "\n===== Experiment 10 Final Statistical Summary ====="
    )

    for row in rows:
        significance = (
            "SIGNIFICANT"
            if row[
                "significant_holm_family_0_05"
            ]
            else "not significant"
        )

        print(
            f"{row['scenario']} | "
            f"{row['metric']} | "
            f"Difference="
            f"{row['mean_difference_proposed_minus_baseline']} | "
            f"Change="
            f"{row['relative_change_percent']}% | "
            f"Family Holm p="
            f"{row['p_value_holm_family']} | "
            f"Global Holm p="
            f"{row['p_value_holm_global']} | "
            f"dz={row['cohens_dz']} | "
            f"{significance}"
        )


def run_experiment():
    input_filename = (
        find_latest_experiment_9_raw_file()
    )

    rows = load_results(
        input_filename
    )

    scenarios = get_scenarios(
        rows
    )

    statistical_rows = []

    print(
        "Experiment 10: Final Baseline vs Proposed "
        "Statistical Analysis"
    )
    print(f"Input file: {input_filename}")
    print(f"Scenarios: {len(scenarios)}")
    print(f"Metrics: {len(METRICS)}")

    expected_tests = (
        len(scenarios) * len(METRICS)
    )

    print(
        f"Total tests: {expected_tests}"
    )

    for scenario in scenarios:
        for metric in METRICS:
            (
                seeds,
                baseline_values,
                proposed_values,
            ) = get_paired_values(
                rows=rows,
                scenario=scenario,
                metric=metric,
            )

            result = calculate_statistics(
                scenario=scenario,
                metric=metric,
                seeds=seeds,
                baseline_values=baseline_values,
                proposed_values=proposed_values,
            )

            statistical_rows.append(result)

    if len(statistical_rows) != expected_tests:
        raise ValueError(
            f"Expected {expected_tests} tests, "
            f"generated {len(statistical_rows)}."
        )

    statistical_rows = apply_global_holm(
        statistical_rows
    )

    statistical_rows = apply_family_holm(
        statistical_rows
    )

    statistical_rows = round_rows(
        statistical_rows
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_filename = os.path.join(
        RESULTS_DIRECTORY,
        (
            "experiment_10_final_statistics_"
            f"{timestamp}.csv"
        ),
    )

    save_results(
        statistical_rows,
        output_filename,
    )

    print_summary(
        statistical_rows
    )

    raw_significant = sum(
        1
        for row in statistical_rows
        if row["significant_raw_0_05"]
    )

    global_significant = sum(
        1
        for row in statistical_rows
        if row[
            "significant_holm_global_0_05"
        ]
    )

    family_significant = sum(
        1
        for row in statistical_rows
        if row[
            "significant_holm_family_0_05"
        ]
    )

    print(
        "\n===== Experiment 10 Complete ====="
    )
    print(
        f"Raw significant tests: "
        f"{raw_significant}/"
        f"{len(statistical_rows)}"
    )
    print(
        f"Global Holm significant tests: "
        f"{global_significant}/"
        f"{len(statistical_rows)}"
    )
    print(
        f"Family Holm significant tests: "
        f"{family_significant}/"
        f"{len(statistical_rows)}"
    )
    print(
        f"Saved results to: "
        f"{output_filename}"
    )


if __name__ == "__main__":
    run_experiment()