# experiments/experiment_1_baseline_vs_proposed.py

import os
import sys
import csv
import random
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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


def summarize_for_csv(results, coordination_logs, label):
    avg_throughput = sum(r["throughput"] for r in results) / len(results)
    avg_interference = sum(r["interference"] for r in results) / len(results)
    avg_energy = sum(r["energy"] for r in results) / len(results)
    avg_reward = sum(r["reward"] for r in results) / len(results)

    conflicts = sum(1 for log in coordination_logs if log["conflict_detected"])
    negotiations = sum(1 for log in coordination_logs if len(log["negotiation_rounds"]) > 1)
    actions_changed = sum(
        1
        for log in coordination_logs
        if log["coordination_type"] == "proposed"
        and log["initial_power"] != log["final_power"]
    )

    return {
        "mode": label,
        "steps": len(results),
        "avg_throughput": round(avg_throughput, 2),
        "avg_interference": round(avg_interference, 2),
        "avg_energy": round(avg_energy, 2),
        "avg_reward": round(avg_reward, 2),
        "conflicts_detected": conflicts,
        "negotiations_triggered": negotiations,
        "actions_changed": actions_changed
    }


def save_summary_csv(rows, filename):
    fieldnames = [
        "mode",
        "steps",
        "avg_throughput",
        "avg_interference",
        "avg_energy",
        "avg_reward",
        "conflicts_detected",
        "negotiations_triggered",
        "actions_changed"
    ]

    with open(filename, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_experiment():
    os.makedirs("results", exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"results/experiment_1_log_{timestamp}.txt"
    csv_filename = f"results/experiment_1_summary_{timestamp}.csv"

    tee = Tee(log_filename)
    original_stdout = sys.stdout
    sys.stdout = tee

    try:
        print("Experiment 1: Baseline vs Proposed")
        print(f"Random seed: {RANDOM_SEED}")
        print(f"Steps: {STEPS}")
        print(f"Log file: {log_filename}")
        print(f"CSV summary file: {csv_filename}")

        print("\n===== Running Baseline =====")
        random.seed(RANDOM_SEED)
        baseline_results, baseline_logs = run_mode(mode="baseline", steps=STEPS)

        print("\n===== Running Proposed =====")
        random.seed(RANDOM_SEED)
        proposed_results, proposed_logs = run_mode(mode="proposed", steps=STEPS)

        baseline_summary = summarize_for_csv(
            baseline_results,
            baseline_logs,
            "Baseline"
        )

        proposed_summary = summarize_for_csv(
            proposed_results,
            proposed_logs,
            "Proposed"
        )

        save_summary_csv(
            [baseline_summary, proposed_summary],
            csv_filename
        )

        print("\n===== Experiment 1 Summary =====")
        print(baseline_summary)
        print(proposed_summary)

    finally:
        sys.stdout = original_stdout
        tee.close()
        print(f"Saved experiment log to: {log_filename}")
        print(f"Saved experiment summary to: {csv_filename}")


if __name__ == "__main__":
    run_experiment()