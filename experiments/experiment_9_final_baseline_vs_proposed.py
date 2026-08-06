# experiments/experiment_9_final_baseline_vs_proposed.py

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
from config import SCENARIOS
from main import run_mode


STEPS = 100
SEEDS = [1, 7, 21, 42, 84, 126, 168, 210, 252, 294]
MODES = ["baseline", "proposed"]


FINAL_POLICY = {
    "throughput_weight": 1.0,
    "interference_weight": 1.0,
    "energy_weight": 0.8,
    "delay_weight": 1.0,
    "fairness_weight": 0.0,
}


METRIC_NAMES = [
    "avg_throughput",
    "avg_interference",
    "avg_energy",
    "avg_reward",
    "avg_delay",
    "avg_fairness",
    "conflicts_detected",
    "negotiations_triggered",
    "actions_changed",
]


def apply_final_policy():
    """
    Apply the finalized moderate delay-aware utility.
    """

    coordination.THROUGHPUT_WEIGHT = FINAL_POLICY[
        "throughput_weight"
    ]
    coordination.INTERFERENCE_WEIGHT = FINAL_POLICY[
        "interference_weight"
    ]
    coordination.ENERGY_WEIGHT = FINAL_POLICY[
        "energy_weight"
    ]
    coordination.DELAY_WEIGHT = FINAL_POLICY[
        "delay_weight"
    ]
    coordination.FAIRNESS_WEIGHT = FINAL_POLICY[
        "fairness_weight"
    ]


def summarize_run(results, logs):
    """
    Produce one seed-level summary.
    """

    count = len(results)

    if count == 0:
        raise ValueError(
            "Simulation produced no results."
        )

    conflicts = sum(
        1
        for log in logs
        if log.get("conflict_detected", False)
    )

    negotiations = sum(
        1
        for log in logs
        if (
            log.get("coordination_type") == "proposed"
            and len(
                log.get("negotiation_rounds", [])
            ) > 1
        )
    )

    actions_changed = sum(
        1
        for log in logs
        if (
            log.get("coordination_type") == "proposed"
            and (
                log.get("initial_power")
                != log.get("final_power")
                or log.get("initial_allocation")
                != log.get("final_allocation")
            )
        )
    )

    return {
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
        "conflicts_detected": conflicts,
        "negotiations_triggered": negotiations,
        "actions_changed": actions_changed,
    }


def aggregate_runs(run_rows, scenario, mode):
    """
    Aggregate the ten paired seed-level runs.
    """

    matching_rows = [
        row
        for row in run_rows
        if (
            row["scenario"] == scenario
            and row["mode"] == mode
        )
    ]

    if len(matching_rows) != len(SEEDS):
        raise ValueError(
            f"Expected {len(SEEDS)} runs for "
            f"scenario={scenario}, mode={mode}, "
            f"but found {len(matching_rows)}."
        )

    output = {
        "scenario": scenario,
        "mode": mode,
        "seeds": len(matching_rows),
        "steps_per_seed": STEPS,
        "throughput_weight": (
            FINAL_POLICY["throughput_weight"]
            if mode == "proposed"
            else ""
        ),
        "interference_weight": (
            FINAL_POLICY["interference_weight"]
            if mode == "proposed"
            else ""
        ),
        "energy_weight": (
            FINAL_POLICY["energy_weight"]
            if mode == "proposed"
            else ""
        ),
        "delay_weight": (
            FINAL_POLICY["delay_weight"]
            if mode == "proposed"
            else ""
        ),
        "fairness_weight": (
            FINAL_POLICY["fairness_weight"]
            if mode == "proposed"
            else ""
        ),
    }

    for metric in METRIC_NAMES:
        values = [
            row[metric]
            for row in matching_rows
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


def save_csv(rows, filename, fieldnames):
    """
    Save result dictionaries to CSV.
    """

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


def print_summary(summary_rows):
    """
    Print a compact final evaluation summary.
    """

    print(
        "\n===== Experiment 9 Final Summary ====="
    )

    for row in summary_rows:
        print(
            f"{row['scenario']} | "
            f"{row['mode']} | "
            f"Throughput="
            f"{row['avg_throughput_mean']:.4f} | "
            f"Interference="
            f"{row['avg_interference_mean']:.4f} | "
            f"Energy="
            f"{row['avg_energy_mean']:.4f} | "
            f"Reward="
            f"{row['avg_reward_mean']:.4f} | "
            f"Delay="
            f"{row['avg_delay_mean']:.4f} | "
            f"Fairness="
            f"{row['avg_fairness_mean']:.4f} | "
            f"Conflicts="
            f"{row['conflicts_detected_mean']:.2f} | "
            f"Negotiations="
            f"{row['negotiations_triggered_mean']:.2f} | "
            f"Actions changed="
            f"{row['actions_changed_mean']:.2f}"
        )


def run_experiment():
    os.makedirs("results", exist_ok=True)

    apply_final_policy()

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    raw_filename = (
        "results/"
        f"experiment_9_final_raw_{timestamp}.csv"
    )

    summary_filename = (
        "results/"
        f"experiment_9_final_summary_{timestamp}.csv"
    )

    raw_rows = []

    total_runs = (
        len(SCENARIOS)
        * len(MODES)
        * len(SEEDS)
    )

    completed_runs = 0

    print(
        "Experiment 9: Final Baseline vs "
        "Delay-Aware Proposed Coordination"
    )
    print(f"Scenarios: {len(SCENARIOS)}")
    print(f"Modes: {MODES}")
    print(f"Seeds: {SEEDS}")
    print(f"Steps per seed: {STEPS}")
    print(f"Total runs: {total_runs}")
    print(
        f"Total simulation steps: "
        f"{total_runs * STEPS}"
    )
    print(
        f"Final proposed policy: "
        f"{FINAL_POLICY}"
    )

    for scenario in SCENARIOS:
        for mode in MODES:
            print(
                f"\nRunning scenario={scenario}, "
                f"mode={mode}"
            )

            for seed in SEEDS:
                # Reset to the same seed for each mode so
                # baseline and proposed runs remain paired.
                random.seed(seed)

                with redirect_stdout(io.StringIO()):
                    results, logs = run_mode(
                        mode=mode,
                        steps=STEPS,
                        scenario=scenario,
                    )

                row = {
                    "scenario": scenario,
                    "mode": mode,
                    "seed": seed,
                    "steps": STEPS,
                    "throughput_weight": (
                        FINAL_POLICY[
                            "throughput_weight"
                        ]
                        if mode == "proposed"
                        else ""
                    ),
                    "interference_weight": (
                        FINAL_POLICY[
                            "interference_weight"
                        ]
                        if mode == "proposed"
                        else ""
                    ),
                    "energy_weight": (
                        FINAL_POLICY[
                            "energy_weight"
                        ]
                        if mode == "proposed"
                        else ""
                    ),
                    "delay_weight": (
                        FINAL_POLICY[
                            "delay_weight"
                        ]
                        if mode == "proposed"
                        else ""
                    ),
                    "fairness_weight": (
                        FINAL_POLICY[
                            "fairness_weight"
                        ]
                        if mode == "proposed"
                        else ""
                    ),
                    **summarize_run(
                        results,
                        logs,
                    ),
                }

                raw_rows.append(row)

                completed_runs += 1

                print(
                    f"  Seed {seed} complete "
                    f"({completed_runs}/{total_runs})"
                )

    summary_rows = []

    for scenario in SCENARIOS:
        for mode in MODES:
            summary_rows.append(
                aggregate_runs(
                    raw_rows,
                    scenario,
                    mode,
                )
            )

    raw_fieldnames = [
        "scenario",
        "mode",
        "seed",
        "steps",
        "throughput_weight",
        "interference_weight",
        "energy_weight",
        "delay_weight",
        "fairness_weight",
        "avg_throughput",
        "avg_interference",
        "avg_energy",
        "avg_reward",
        "avg_delay",
        "avg_fairness",
        "conflicts_detected",
        "negotiations_triggered",
        "actions_changed",
    ]

    summary_fieldnames = [
        "scenario",
        "mode",
        "seeds",
        "steps_per_seed",
        "throughput_weight",
        "interference_weight",
        "energy_weight",
        "delay_weight",
        "fairness_weight",
    ]

    for metric in METRIC_NAMES:
        summary_fieldnames.extend(
            [
                f"{metric}_mean",
                f"{metric}_std",
            ]
        )

    save_csv(
        raw_rows,
        raw_filename,
        raw_fieldnames,
    )

    save_csv(
        summary_rows,
        summary_filename,
        summary_fieldnames,
    )

    print_summary(summary_rows)

    print(
        f"\nSaved raw results to: "
        f"{raw_filename}"
    )

    print(
        f"Saved summary results to: "
        f"{summary_filename}"
    )


if __name__ == "__main__":
    run_experiment()