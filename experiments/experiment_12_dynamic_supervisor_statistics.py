# experiments/experiment_12_dynamic_supervisor_statistics.py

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


def find_latest_experiment_11_raw_file():
    pattern = os.path.join(
        RESULTS_DIRECTORY,
        "experiment_11_raw_*.csv",
    )

    files = glob.glob(pattern)

    if not files:
        raise FileNotFoundError(
            "No Experiment 11 raw CSV found."
        )

    return max(
        files,
        key=os.path.getmtime,
    )


def load_results(filename):
    rows = []

    with open(
        filename,
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            parsed = dict(row)

            parsed["seed"] = int(
                row["seed"]
            )

            for metric in METRICS:
                parsed[metric] = float(
                    row[metric]
                )

            rows.append(parsed)

    return rows


def get_paired_values(
    rows,
    metric,
):
    fixed = {
        row["seed"]: row[metric]
        for row in rows
        if row["controller"] == "fixed"
    }

    adaptive = {
        row["seed"]: row[metric]
        for row in rows
        if row["controller"] == "adaptive"
    }

    if set(fixed) != set(adaptive):
        raise ValueError(
            f"Seed mismatch for metric={metric}"
        )

    seeds = sorted(fixed)

    fixed_values = [
        fixed[seed]
        for seed in seeds
    ]

    adaptive_values = [
        adaptive[seed]
        for seed in seeds
    ]

    return (
        seeds,
        fixed_values,
        adaptive_values,
    )


def calculate_statistics(
    metric,
    seeds,
    fixed_values,
    adaptive_values,
):
    differences = [
        adaptive - fixed
        for fixed, adaptive
        in zip(
            fixed_values,
            adaptive_values,
        )
    ]

    paired_runs = len(
        differences
    )

    fixed_mean = statistics.mean(
        fixed_values
    )

    adaptive_mean = statistics.mean(
        adaptive_values
    )

    mean_difference = statistics.mean(
        differences
    )

    std_difference = statistics.stdev(
        differences
    )

    standard_error = (
        std_difference
        / math.sqrt(paired_runs)
    )

    degrees_of_freedom = (
        paired_runs - 1
    )

    t_critical = stats.t.ppf(
        1 - ALPHA / 2,
        degrees_of_freedom,
    )

    margin = (
        t_critical
        * standard_error
    )

    ci_low = (
        mean_difference
        - margin
    )

    ci_high = (
        mean_difference
        + margin
    )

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
            adaptive_values,
            fixed_values,
        )

        t_statistic = float(
            test.statistic
        )

        p_value = float(
            test.pvalue
        )

        cohens_dz = (
            mean_difference
            / std_difference
        )

    relative_change = None

    if fixed_mean != 0:
        relative_change = (
            mean_difference
            / abs(fixed_mean)
        ) * 100

    return {
        "metric": metric,
        "paired_runs": paired_runs,
        "seeds": ",".join(
            str(seed)
            for seed in seeds
        ),
        "fixed_mean": fixed_mean,
        "adaptive_mean": adaptive_mean,
        "mean_difference_adaptive_minus_fixed": (
            mean_difference
        ),
        "relative_change_percent": (
            relative_change
        ),
        "std_difference": std_difference,
        "ci_95_low": ci_low,
        "ci_95_high": ci_high,
        "t_statistic": t_statistic,
        "p_value": p_value,
        "cohens_dz": cohens_dz,
        "significant_0_05": (
            p_value < ALPHA
        ),
    }


def round_rows(rows):
    fields = [
        "fixed_mean",
        "adaptive_mean",
        "mean_difference_adaptive_minus_fixed",
        "relative_change_percent",
        "std_difference",
        "ci_95_low",
        "ci_95_high",
        "t_statistic",
        "p_value",
        "cohens_dz",
    ]

    rounded = []

    for row in rows:
        output = dict(row)

        for field in fields:
            value = output.get(
                field
            )

            if (
                isinstance(value, float)
                and math.isfinite(value)
            ):
                output[field] = round(
                    value,
                    6,
                )

        rounded.append(
            output
        )

    return rounded


def save_results(
    rows,
    filename,
):
    fieldnames = [
        "metric",
        "paired_runs",
        "seeds",
        "fixed_mean",
        "adaptive_mean",
        "mean_difference_adaptive_minus_fixed",
        "relative_change_percent",
        "std_difference",
        "ci_95_low",
        "ci_95_high",
        "t_statistic",
        "p_value",
        "cohens_dz",
        "significant_0_05",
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
        writer.writerows(
            rows
        )


def run_experiment():
    input_filename = (
        find_latest_experiment_11_raw_file()
    )

    rows = load_results(
        input_filename
    )

    results = []

    print(
        "Experiment 12: Dynamic Supervisor "
        "Paired Statistical Analysis"
    )

    print(
        f"Input file: "
        f"{input_filename}"
    )

    for metric in METRICS:
        (
            seeds,
            fixed_values,
            adaptive_values,
        ) = get_paired_values(
            rows,
            metric,
        )

        result = calculate_statistics(
            metric=metric,
            seeds=seeds,
            fixed_values=fixed_values,
            adaptive_values=(
                adaptive_values
            ),
        )

        results.append(
            result
        )

    results = round_rows(
        results
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_filename = os.path.join(
        RESULTS_DIRECTORY,
        (
            "experiment_12_dynamic_statistics_"
            f"{timestamp}.csv"
        ),
    )

    save_results(
        results,
        output_filename,
    )

    print(
        "\n===== Experiment 12 Summary ====="
    )

    for row in results:
        print(
            f"{row['metric']} | "
            f"Fixed={row['fixed_mean']} | "
            f"Adaptive={row['adaptive_mean']} | "
            f"Difference="
            f"{row['mean_difference_adaptive_minus_fixed']} | "
            f"p={row['p_value']} | "
            f"dz={row['cohens_dz']} | "
            f"Significant="
            f"{row['significant_0_05']}"
        )

    print(
        f"\nSaved results to: "
        f"{output_filename}"
    )


if __name__ == "__main__":
    run_experiment()