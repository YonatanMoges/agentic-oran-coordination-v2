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
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

import coordination
from main import run_mode


STEPS_PER_SEED = 100
SEEDS = list(range(10))

SCENARIOS = [
    "normal",
    "good_channel",
    "poor_channel",
    "high_traffic",
    "congested",
]


POLICIES = {
    "original": {
        "throughput_weight": 1.0,
        "interference_weight": 1.0,
        "energy_weight": 0.8,
        "delay_weight": 0.0,
        "fairness_weight": 0.0,
    },
    "moderate_delay_aware": {
        "throughput_weight": 1.0,
        "interference_weight": 1.0,
        "energy_weight": 0.8,
        "delay_weight": 1.0,
        "fairness_weight": 0.0,
    },
    "strong_delay_aware": {
        "throughput_weight": 1.0,
        "interference_weight": 1.0,
        "energy_weight": 0.8,
        "delay_weight": 2.0,
        "fairness_weight": 0.0,
    },
}


METRICS = [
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


def set_policy(settings):
    """
    Apply one utility policy to the coordination module.
    """

    coordination.THROUGHPUT_WEIGHT = settings[
        "throughput_weight"
    ]
    coordination.INTERFERENCE_WEIGHT = settings[
        "interference_weight"
    ]
    coordination.ENERGY_WEIGHT = settings[
        "energy_weight"
    ]
    coordination.DELAY_WEIGHT = settings[
        "delay_weight"
    ]
    coordination.FAIRNESS_WEIGHT = settings[
        "fairness_weight"
    ]


def summarize_run(
    results,
    logs,
    scenario,
    policy_name,
    settings,
    seed,
):
    """
    Produce one seed-level result row.
    """

    if not results:
        raise ValueError(
            "Experiment run returned no simulation results."
        )

    count = len(results)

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
                log.get(
                    "negotiation_rounds",
                    [],
                )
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
        "scenario": scenario,
        "policy": policy_name,
        "seed": seed,
        "steps": count,
        "throughput_weight": settings[
            "throughput_weight"
        ],
        "interference_weight": settings[
            "interference_weight"
        ],
        "energy_weight": settings[
            "energy_weight"
        ],
        "delay_weight": settings[
            "delay_weight"
        ],
        "fairness_weight": settings[
            "fairness_weight"
        ],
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


def aggregate_results(raw_rows):
    """
    Aggregate the ten paired seed-level runs for each
    scenario-policy combination.
    """

    summary_rows = []

    for scenario in SCENARIOS:
        for policy_name, settings in POLICIES.items():
            matching_rows = [
                row
                for row in raw_rows
                if (
                    row["scenario"] == scenario
                    and row["policy"] == policy_name
                )
            ]

            if len(matching_rows) != len(SEEDS):
                raise ValueError(
                    f"Expected {len(SEEDS)} runs for "
                    f"{scenario}/{policy_name}, but found "
                    f"{len(matching_rows)}."
                )

            summary = {
                "scenario": scenario,
                "policy": policy_name,
                "seeds": len(matching_rows),
                "steps_per_seed": STEPS_PER_SEED,
                "throughput_weight": settings[
                    "throughput_weight"
                ],
                "interference_weight": settings[
                    "interference_weight"
                ],
                "energy_weight": settings[
                    "energy_weight"
                ],
                "delay_weight": settings[
                    "delay_weight"
                ],
                "fairness_weight": settings[
                    "fairness_weight"
                ],
            }

            for metric in METRICS:
                values = [
                    row[metric]
                    for row in matching_rows
                ]

                summary[f"{metric}_mean"] = round(
                    statistics.mean(values),
                    4,
                )

                summary[f"{metric}_std"] = round(
                    statistics.stdev(values),
                    4,
                )

            summary_rows.append(summary)

    return summary_rows


def save_csv(rows, filename, fieldnames):
    """
    Save dictionaries to a CSV file.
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
    Print a compact summary after all runs finish.
    """

    print("\n===== Experiment 7 Summary =====")

    for row in summary_rows:
        print(
            f"{row['scenario']} | "
            f"{row['policy']} | "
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
            f"Actions changed="
            f"{row['actions_changed_mean']:.2f}"
        )


def run_experiment():
    os.makedirs("results", exist_ok=True)

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    raw_filename = (
        "results/"
        f"experiment_7_raw_{timestamp}.csv"
    )

    summary_filename = (
        "results/"
        f"experiment_7_summary_{timestamp}.csv"
    )

    raw_rows = []

    total_runs = (
        len(SCENARIOS)
        * len(POLICIES)
        * len(SEEDS)
    )

    completed_runs = 0

    print(
        "Experiment 7: Multi-Seed Delay-Aware "
        "Utility Comparison"
    )
    print(f"Scenarios: {len(SCENARIOS)}")
    print(f"Policies: {len(POLICIES)}")
    print(f"Seeds: {len(SEEDS)}")
    print(f"Steps per run: {STEPS_PER_SEED}")
    print(f"Total runs: {total_runs}")
    print(
        f"Total simulation steps: "
        f"{total_runs * STEPS_PER_SEED}"
    )

    try:
        for scenario in SCENARIOS:
            for policy_name, settings in POLICIES.items():
                set_policy(settings)

                print(
                    f"\nRunning {scenario} | "
                    f"{policy_name}"
                )

                for seed in SEEDS:
                    random.seed(seed)

                    # Suppress detailed per-step simulator output.
                    with redirect_stdout(io.StringIO()):
                        results, logs = run_mode(
                            mode="proposed",
                            steps=STEPS_PER_SEED,
                            scenario=scenario,
                        )

                    raw_row = summarize_run(
                        results=results,
                        logs=logs,
                        scenario=scenario,
                        policy_name=policy_name,
                        settings=settings,
                        seed=seed,
                    )

                    raw_rows.append(raw_row)
                    completed_runs += 1

                    print(
                        f"  Seed {seed} complete "
                        f"({completed_runs}/{total_runs})"
                    )

        summary_rows = aggregate_results(
            raw_rows
        )

        raw_fieldnames = [
            "scenario",
            "policy",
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
            "policy",
            "seeds",
            "steps_per_seed",
            "throughput_weight",
            "interference_weight",
            "energy_weight",
            "delay_weight",
            "fairness_weight",
        ]

        for metric in METRICS:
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

    finally:
        # Restore the original utility after the experiment.
        set_policy(POLICIES["original"])


if __name__ == "__main__":
    run_experiment()