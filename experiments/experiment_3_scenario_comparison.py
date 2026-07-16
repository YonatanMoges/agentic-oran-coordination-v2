# experiments/experiment_3_scenario_comparison.py

import csv
import os
import random
import sys
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import SCENARIOS
from main import run_mode

RANDOM_SEED = 42
STEPS = 20


class Tee:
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


def summarize_for_csv(results, coordination_logs, scenario):
    count = len(results)
    return {
        "scenario": scenario,
        "steps": count,
        "avg_throughput": round(sum(r["throughput"] for r in results) / count, 2),
        "avg_interference": round(sum(r["interference"] for r in results) / count, 2),
        "avg_energy": round(sum(r["energy"] for r in results) / count, 2),
        "avg_reward": round(sum(r["reward"] for r in results) / count, 2),
        "conflicts_detected": sum(
            1 for log in coordination_logs if log["conflict_detected"]
        ),
        "negotiations_triggered": sum(
            1 for log in coordination_logs if len(log["negotiation_rounds"]) > 1
        ),
        "actions_changed": sum(
            1
            for log in coordination_logs
            if log["coordination_type"] == "proposed"
            and log.get("initial_power") != log.get("final_power")
        ),
    }


def save_summary_csv(rows, filename):
    fieldnames = [
        "scenario",
        "steps",
        "avg_throughput",
        "avg_interference",
        "avg_energy",
        "avg_reward",
        "conflicts_detected",
        "negotiations_triggered",
        "actions_changed",
    ]

    with open(filename, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_experiment():
    os.makedirs("results", exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"results/experiment_3_log_{timestamp}.txt"
    csv_filename = f"results/experiment_3_summary_{timestamp}.csv"

    tee = Tee(log_filename)
    original_stdout = sys.stdout
    sys.stdout = tee
    summaries = []

    try:
        print("Experiment 3: Scenario Comparison")
        print(f"Random seed: {RANDOM_SEED}")
        print(f"Steps per scenario: {STEPS}")

        for scenario in SCENARIOS:
            print(f"\n===== Running Scenario: {scenario} =====")
            random.seed(RANDOM_SEED)
            results, logs = run_mode(
                mode="proposed",
                steps=STEPS,
                scenario=scenario,
            )
            summaries.append(summarize_for_csv(results, logs, scenario))

        save_summary_csv(summaries, csv_filename)

        print("\n===== Experiment 3 Summary =====")
        for row in summaries:
            print(row)

    finally:
        sys.stdout = original_stdout
        tee.close()
        print(f"Saved experiment log to: {log_filename}")
        print(f"Saved experiment summary to: {csv_filename}")


if __name__ == "__main__":
    run_experiment()
