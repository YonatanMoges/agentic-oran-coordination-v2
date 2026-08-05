# experiments/experiment_8_policy_statistical_analysis.py

import csv
import glob
import math
import os
import statistics
import sys
from datetime import datetime

from scipy import stats


PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.append(PROJECT_ROOT)


RESULTS_DIRECTORY = os.path.join(
    PROJECT_ROOT,
    "results",
)

OUTPUT_DIRECTORY = RESULTS_DIRECTORY


POLICY_COMPARISONS = [
    (
        "original",
        "moderate_delay_aware",
    ),
    (
        "original",
        "strong_delay_aware",
    ),
    (
        "moderate_delay_aware",
        "strong_delay_aware",
    ),
]


METRICS = [
    "avg_throughput",
    "avg_interference",
    "avg_energy",
    "avg_reward",
    "avg_delay",
    "avg_fairness",
    "actions_changed",
]


ALPHA = 0.05


def find_latest_experiment_7_raw_file():
    """
    Find the most recently generated Experiment 7 raw CSV.
    """

    pattern = os.path.join(
        RESULTS_DIRECTORY,
        "experiment_7_raw_*.csv",
    )

    matching_files = glob.glob(pattern)

    if not matching_files:
        raise FileNotFoundError(
            "No Experiment 7 raw CSV was found in the results "
            "directory. Expected a file matching:\n"
            "results/experiment_7_raw_*.csv"
        )

    return max(
        matching_files,
        key=os.path.getmtime,
    )


def load_raw_results(filename):
    """
    Load Experiment 7 seed-level results and convert numeric
    columns to suitable Python types.
    """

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
            "policy",
            "seed",
            *METRICS,
        }

        actual_columns = set(
            reader.fieldnames or []
        )

        missing_columns = (
            required_columns - actual_columns
        )

        if missing_columns:
            raise ValueError(
                "Experiment 7 raw CSV is missing required "
                f"columns: {sorted(missing_columns)}"
            )

        for row in reader:
            parsed_row = dict(row)

            parsed_row["seed"] = int(
                row["seed"]
            )

            for metric in METRICS:
                parsed_row[metric] = float(
                    row[metric]
                )

            rows.append(parsed_row)

    if not rows:
        raise ValueError(
            "Experiment 7 raw CSV contains no data rows."
        )

    return rows


def get_scenarios(rows):
    """
    Return scenarios in their first-occurrence order.
    """

    scenarios = []

    for row in rows:
        scenario = row["scenario"]

        if scenario not in scenarios:
            scenarios.append(scenario)

    return scenarios


def get_paired_values(
    rows,
    scenario,
    policy_a,
    policy_b,
    metric,
):
    """
    Pair two policy results using the same scenario and seed.

    Difference is always calculated as:

        policy_b - policy_a
    """

    policy_a_values = {
        row["seed"]: row[metric]
        for row in rows
        if (
            row["scenario"] == scenario
            and row["policy"] == policy_a
        )
    }

    policy_b_values = {
        row["seed"]: row[metric]
        for row in rows
        if (
            row["scenario"] == scenario
            and row["policy"] == policy_b
        )
    }

    policy_a_seeds = set(
        policy_a_values.keys()
    )

    policy_b_seeds = set(
        policy_b_values.keys()
    )

    if policy_a_seeds != policy_b_seeds:
        missing_from_a = sorted(
            policy_b_seeds - policy_a_seeds
        )

        missing_from_b = sorted(
            policy_a_seeds - policy_b_seeds
        )

        raise ValueError(
            f"Seed mismatch for {scenario}, "
            f"{policy_a} vs {policy_b}, metric={metric}. "
            f"Missing from {policy_a}: {missing_from_a}. "
            f"Missing from {policy_b}: {missing_from_b}."
        )

    seeds = sorted(policy_a_seeds)

    if len(seeds) < 2:
        raise ValueError(
            f"At least two paired runs are required for "
            f"{scenario}, {policy_a} vs {policy_b}."
        )

    values_a = [
        policy_a_values[seed]
        for seed in seeds
    ]

    values_b = [
        policy_b_values[seed]
        for seed in seeds
    ]

    return seeds, values_a, values_b


def calculate_paired_statistics(
    scenario,
    policy_a,
    policy_b,
    metric,
    seeds,
    values_a,
    values_b,
):
    """
    Calculate paired descriptive and inferential statistics.

    Positive differences mean policy_b produced a larger value.
    Negative differences mean policy_b produced a smaller value.
    """

    differences = [
        value_b - value_a
        for value_a, value_b
        in zip(values_a, values_b)
    ]

    paired_runs = len(differences)

    policy_a_mean = statistics.mean(
        values_a
    )

    policy_b_mean = statistics.mean(
        values_b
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

    degrees_of_freedom = paired_runs - 1

    t_critical = stats.t.ppf(
        1 - ALPHA / 2,
        degrees_of_freedom,
    )

    margin_of_error = (
        t_critical * standard_error
    )

    ci_95_low = (
        mean_difference - margin_of_error
    )

    ci_95_high = (
        mean_difference + margin_of_error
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
            cohens_dz = (
                math.inf
                if mean_difference > 0
                else -math.inf
            )
    else:
        test_result = stats.ttest_rel(
            values_b,
            values_a,
        )

        t_statistic = float(
            test_result.statistic
        )

        p_value = float(
            test_result.pvalue
        )

        cohens_dz = (
            mean_difference
            / std_difference
        )

    relative_change_percent = None

    if policy_a_mean != 0:
        relative_change_percent = (
            mean_difference
            / abs(policy_a_mean)
        ) * 100

    return {
        "scenario": scenario,
        "comparison": (
            f"{policy_a}_vs_{policy_b}"
        ),
        "policy_a": policy_a,
        "policy_b": policy_b,
        "metric": metric,
        "paired_runs": paired_runs,
        "seeds": ",".join(
            str(seed)
            for seed in seeds
        ),
        "policy_a_mean": policy_a_mean,
        "policy_b_mean": policy_b_mean,
        "mean_difference_b_minus_a": (
            mean_difference
        ),
        "relative_change_percent": (
            relative_change_percent
        ),
        "std_difference": std_difference,
        "ci_95_low": ci_95_low,
        "ci_95_high": ci_95_high,
        "t_statistic": t_statistic,
        "p_value_raw": p_value,
        "cohens_dz": cohens_dz,
    }


def apply_global_holm_correction(rows):
    """
    Apply the Holm-Bonferroni correction across all statistical
    tests in Experiment 8.

    The adjusted p-values are constrained to be monotonic and
    cannot exceed 1.0.
    """

    number_of_tests = len(rows)

    indexed_p_values = [
        (
            index,
            row["p_value_raw"],
        )
        for index, row in enumerate(rows)
    ]

    sorted_tests = sorted(
        indexed_p_values,
        key=lambda item: item[1],
    )

    adjusted_sorted = []
    running_maximum = 0.0

    for rank, (original_index, p_value) in enumerate(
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

        adjusted_sorted.append(
            (
                original_index,
                running_maximum,
            )
        )

    adjusted_by_index = {
        original_index: adjusted_value
        for original_index, adjusted_value
        in adjusted_sorted
    }

    for index, row in enumerate(rows):
        adjusted_p = adjusted_by_index[
            index
        ]

        row["p_value_holm_global"] = adjusted_p
        row["significant_raw_0_05"] = (
            row["p_value_raw"] < ALPHA
        )
        row["significant_holm_global_0_05"] = (
            adjusted_p < ALPHA
        )

    return rows

def apply_family_holm_correction(rows):
    """
    Apply Holm correction separately within each family.

    A family is defined by:
        policy comparison + metric

    Each family therefore contains the five scenario-level tests.
    """

    families = {}

    for index, row in enumerate(rows):
        family_key = (
            row["comparison"],
            row["metric"],
        )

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
        number_of_tests = len(family_tests)

        sorted_tests = sorted(
            family_tests,
            key=lambda item: item[1],
        )

        adjusted_sorted = []
        running_maximum = 0.0

        for rank, (original_index, p_value) in enumerate(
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

            adjusted_sorted.append(
                (
                    original_index,
                    running_maximum,
                )
            )

        for original_index, adjusted_value in adjusted_sorted:
            rows[original_index][
                "p_value_holm_family"
            ] = adjusted_value

            rows[original_index][
                "significant_holm_family_0_05"
            ] = adjusted_value < ALPHA

    return rows

def round_output_rows(rows):
    """
    Round numeric values for readable CSV output.
    """

    rounded_rows = []

    decimal_fields = [
        "policy_a_mean",
        "policy_b_mean",
        "mean_difference_b_minus_a",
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

    for row in rows:
        rounded_row = dict(row)

        for field in decimal_fields:
            value = rounded_row.get(field)

            if value is None:
                continue

            if isinstance(value, float):
                if math.isfinite(value):
                    rounded_row[field] = round(
                        value,
                        6,
                    )

        rounded_rows.append(
            rounded_row
        )

    return rounded_rows


def save_results(rows, filename):
    """
    Save Experiment 8 statistical results.
    """

    fieldnames = [
        "scenario",
        "comparison",
        "policy_a",
        "policy_b",
        "metric",
        "paired_runs",
        "seeds",
        "policy_a_mean",
        "policy_b_mean",
        "mean_difference_b_minus_a",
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


def print_compact_summary(rows):
    """
    Print the key global and family-corrected results.
    """

    print(
        "\n===== Experiment 8 "
        "Corrected Statistical Summary ====="
    )

    for row in rows:
        family_significance = (
            "SIGNIFICANT"
            if row["significant_holm_family_0_05"]
            else "not significant"
        )

        print(
            f"{row['scenario']} | "
            f"{row['policy_a']} -> "
            f"{row['policy_b']} | "
            f"{row['metric']} | "
            f"Difference="
            f"{row['mean_difference_b_minus_a']} | "
            f"Raw p={row['p_value_raw']} | "
            f"Family Holm p="
            f"{row['p_value_holm_family']} | "
            f"Global Holm p="
            f"{row['p_value_holm_global']} | "
            f"dz={row['cohens_dz']} | "
            f"{family_significance}"
        )

def run_experiment():
    """
    Run all paired policy comparisons across every scenario
    and metric.
    """

    input_filename = (
        find_latest_experiment_7_raw_file()
    )

    rows = load_raw_results(
        input_filename
    )

    scenarios = get_scenarios(
        rows
    )

    expected_policies = {
        policy
        for comparison in POLICY_COMPARISONS
        for policy in comparison
    }

    available_policies = {
        row["policy"]
        for row in rows
    }

    missing_policies = (
        expected_policies - available_policies
    )

    if missing_policies:
        raise ValueError(
            "Experiment 7 raw data is missing policies: "
            f"{sorted(missing_policies)}"
        )

    statistical_rows = []

    print(
        "Experiment 8: Paired Statistical Analysis "
        "of Delay-Aware Utility Policies"
    )
    print(f"Input file: {input_filename}")
    print(f"Scenarios: {len(scenarios)}")
    print(
        f"Policy comparisons: "
        f"{len(POLICY_COMPARISONS)}"
    )
    print(f"Metrics: {len(METRICS)}")

    expected_tests = (
        len(scenarios)
        * len(POLICY_COMPARISONS)
        * len(METRICS)
    )

    print(
        f"Total statistical tests: "
        f"{expected_tests}"
    )

    for scenario in scenarios:
        for policy_a, policy_b in (
            POLICY_COMPARISONS
        ):
            for metric in METRICS:
                (
                    seeds,
                    values_a,
                    values_b,
                ) = get_paired_values(
                    rows=rows,
                    scenario=scenario,
                    policy_a=policy_a,
                    policy_b=policy_b,
                    metric=metric,
                )

                statistical_row = (
                    calculate_paired_statistics(
                        scenario=scenario,
                        policy_a=policy_a,
                        policy_b=policy_b,
                        metric=metric,
                        seeds=seeds,
                        values_a=values_a,
                        values_b=values_b,
                    )
                )

                statistical_rows.append(
                    statistical_row
                )

    if len(statistical_rows) != expected_tests:
        raise ValueError(
            f"Expected {expected_tests} statistical tests, "
            f"but generated {len(statistical_rows)}."
        )

    statistical_rows = apply_global_holm_correction(
        statistical_rows
    )

    statistical_rows = apply_family_holm_correction(
        statistical_rows
    )

    statistical_rows = round_output_rows(
        statistical_rows
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_filename = os.path.join(
        OUTPUT_DIRECTORY,
        (
            "experiment_8_policy_statistics_"
            f"{timestamp}.csv"
        ),
    )

    save_results(
        statistical_rows,
        output_filename,
    )

    print_compact_summary(
        statistical_rows
    )

    significant_raw = sum(
        1
        for row in statistical_rows
        if row["significant_raw_0_05"]
    )

    significant_holm_global = sum(
        1
        for row in statistical_rows
        if row["significant_holm_global_0_05"]
    )

    significant_holm_family = sum(
        1
        for row in statistical_rows
        if row["significant_holm_family_0_05"]
    )

    print(
        "\n===== Experiment 8 Complete ====="
    )
    print(
        f"Raw significant comparisons: "
        f"{significant_raw}/{len(statistical_rows)}"
    )
    print(
        f"Global Holm significant comparisons: "
        f"{significant_holm_global}/"
        f"{len(statistical_rows)}"
    )

    print(
        f"Family Holm significant comparisons: "
        f"{significant_holm_family}/"
        f"{len(statistical_rows)}"
    )
    print(
        f"Saved results to: "
        f"{output_filename}"
    )


if __name__ == "__main__":
    run_experiment()