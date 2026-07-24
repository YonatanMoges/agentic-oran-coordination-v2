# experiments/experiment_5_multiseed_scenario_comparison.py

import csv
import os
import random
import statistics
import sys
from datetime import datetime

sys.path.append(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)

from config import SCENARIOS
from main import run_mode


STEPS = 100
SEEDS = [1, 7, 21, 42, 84, 126, 168, 210, 252, 294]
MODES = ["baseline", "proposed"]

METRICS = [
    "throughput",
    "interference",
    "energy",
    "reward",
]


def summarize_run(results):
    count = len(results)

    if count == 0:
        raise ValueError("Simulation produced no results.")

    return {
        "avg_throughput": sum(
            result["throughput"] for result in results
        ) / count,
        "avg_interference": sum(
            result["interference"] for result in results
        ) / count,
        "avg_energy": sum(
            result["energy"] for result in results
        ) / count,
        "avg_reward": sum(
            result["reward"] for result in results
        ) / count,
        "avg_delay": sum(
            result["avg_delay"] for result in results
        ) / count,
        "avg_fairness": sum(
            result["fairness"] for result in results
        ) / count,
    }


def aggregate_runs(run_rows, scenario, mode):
    matching_rows = [
        row
        for row in run_rows
        if row["scenario"] == scenario
        and row["mode"] == mode
    ]

    if not matching_rows:
        raise ValueError(
            f"No runs found for scenario={scenario}, mode={mode}"
        )

    output = {
        "scenario": scenario,
        "mode": mode,
        "seeds": len(matching_rows),
        "steps_per_seed": STEPS,
    }

    metric_names = [
        "avg_throughput",
        "avg_interference",
        "avg_energy",
        "avg_reward",
        "avg_delay",
        "avg_fairness",
    ]

    for metric in metric_names:
        values = [row[metric] for row in matching_rows]

        output[f"{metric}_mean"] = round(
            statistics.mean(values),
            3,
        )

        output[f"{metric}_std"] = round(
            statistics.stdev(values),
            3,
        )

    return output


def save_csv(rows, filename, fieldnames):
    with open(filename, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)


def run_experiment():
    os.makedirs("results", exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    raw_filename = (
        f"results/experiment_5_raw_{timestamp}.csv"
    )

    summary_filename = (
        f"results/experiment_5_summary_{timestamp}.csv"
    )

    raw_rows = []

    print("Experiment 5: Multi-Seed Scenario Comparison")
    print(f"Seeds: {SEEDS}")
    print(f"Steps per seed: {STEPS}")

    for scenario in SCENARIOS:
        for mode in MODES:
            for seed in SEEDS:
                print(
                    f"Running scenario={scenario}, "
                    f"mode={mode}, seed={seed}"
                )

                random.seed(seed)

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
                    **summarize_run(results),
                }

                raw_rows.append(row)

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
        "avg_throughput",
        "avg_interference",
        "avg_energy",
        "avg_reward",
        "avg_delay",
        "avg_fairness",
    ]

    summary_fieldnames = [
        "scenario",
        "mode",
        "seeds",
        "steps_per_seed",
        "avg_throughput_mean",
        "avg_throughput_std",
        "avg_interference_mean",
        "avg_interference_std",
        "avg_energy_mean",
        "avg_energy_std",
        "avg_reward_mean",
        "avg_reward_std",
        "avg_delay_mean",
        "avg_delay_std",
        "avg_fairness_mean",
        "avg_fairness_std",
    ]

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

    print("\n===== Experiment 5 Summary =====")

    for row in summary_rows:
        print(row)

    print(f"\nSaved raw results to: {raw_filename}")
    print(f"Saved summary results to: {summary_filename}")


if __name__ == "__main__":
    run_experiment()