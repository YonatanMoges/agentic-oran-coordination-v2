# experiments/experiment_4_baseline_vs_proposed_scenarios.py

import csv
import os
import random
import sys
from datetime import datetime

sys.path.append(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)

from config import SCENARIOS
from main import run_mode


RANDOM_SEED = 42
STEPS = 20
MODES = ["baseline", "proposed"]


class Tee:
    """
    Write terminal output to both the console and a log file.
    """

    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        self.log.close()


def summarize_for_csv(results, coordination_logs, scenario, mode):
    """
    Produce one summary row for one scenario and coordination mode.
    """

    count = len(results)

    if count == 0:
        raise ValueError(
            f"No simulation results produced for "
            f"scenario={scenario}, mode={mode}"
        )

    conflicts_detected = sum(
        1
        for log in coordination_logs
        if log.get("conflict_detected", False)
    )

    negotiations_triggered = sum(
        1
        for log in coordination_logs
        if (
            log.get("coordination_type") == "proposed"
            and len(log.get("negotiation_rounds", [])) > 1
        )
    )

    actions_changed = sum(
        1
        for log in coordination_logs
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
        "mode": mode,
        "steps": count,
        "avg_throughput": round(
            sum(result["throughput"] for result in results) / count,
            2,
        ),
        "avg_interference": round(
            sum(result["interference"] for result in results) / count,
            2,
        ),
        "avg_energy": round(
            sum(result["energy"] for result in results) / count,
            2,
        ),
        "avg_reward": round(
            sum(result["reward"] for result in results) / count,
            2,
        ),
        "avg_delay": round(
            sum(result["avg_delay"] for result in results) / count,
            4,
        ),
        "avg_fairness": round(
            sum(result["fairness"] for result in results) / count,
            4,
        ),
        "conflicts_detected": conflicts_detected,
        "negotiations_triggered": negotiations_triggered,
        "actions_changed": actions_changed,
    }


def save_summary_csv(rows, filename):
    """
    Save all scenario and mode summary rows to CSV.
    """

    

    fieldnames = [
        "scenario",
        "mode",
        "steps",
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

    with open(filename, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)


def run_experiment():
    """
    Compare baseline and proposed coordination under every scenario.
    """

    os.makedirs("results", exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    log_filename = (
        f"results/experiment_4_log_{timestamp}.txt"
    )

    csv_filename = (
        f"results/experiment_4_summary_{timestamp}.csv"
    )

    tee = Tee(log_filename)
    original_stdout = sys.stdout
    sys.stdout = tee

    summaries = []

    try:
        print(
            "Experiment 4: Baseline vs Proposed "
            "Across Network Scenarios"
        )
        print(f"Random seed: {RANDOM_SEED}")
        print(f"Steps per run: {STEPS}")

        for scenario in SCENARIOS:
            print(
                f"\n{'=' * 70}\n"
                f"Scenario: {scenario}\n"
                f"{'=' * 70}"
            )

            for mode in MODES:
                print(
                    f"\n----- Running Mode: {mode} -----"
                )

                # Both methods begin with the same random seed
                # within each scenario.
                random.seed(RANDOM_SEED)

                results, logs = run_mode(
                    mode=mode,
                    steps=STEPS,
                    scenario=scenario,
                )

                summary = summarize_for_csv(
                    results=results,
                    coordination_logs=logs,
                    scenario=scenario,
                    mode=mode,
                )

                summaries.append(summary)

        save_summary_csv(
            summaries,
            csv_filename,
        )

        print("\n===== Experiment 4 Summary =====")

        for row in summaries:
            print(row)

    finally:
        sys.stdout = original_stdout
        tee.close()

        print(
            f"Saved experiment log to: "
            f"{log_filename}"
        )
        print(
            f"Saved experiment summary to: "
            f"{csv_filename}"
        )


if __name__ == "__main__":
    run_experiment()