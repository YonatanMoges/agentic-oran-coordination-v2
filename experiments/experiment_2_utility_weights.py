# experiments/experiment_2_utility_weights.py

import os
import sys
import csv
import random
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import coordination
from main import run_mode


RANDOM_SEED = 42
STEPS = 20


EXPERIMENTS = {
    "throughput_focused": {
        "throughput_weight": 1.0,
        "interference_weight": 0.5,
        "energy_weight": 0.3
    },
    "balanced": {
        "throughput_weight": 1.0,
        "interference_weight": 1.0,
        "energy_weight": 0.8
    },
    "safety_focused": {
        "throughput_weight": 1.0,
        "interference_weight": 2.0,
        "energy_weight": 1.5
    }
}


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


def set_utility_weights(settings):
    coordination.THROUGHPUT_WEIGHT = settings[
        "throughput_weight"
    ]
    coordination.INTERFERENCE_WEIGHT = settings[
        "interference_weight"
    ]
    coordination.ENERGY_WEIGHT = settings[
        "energy_weight"
    ]

    # Experiment 2 preserves the original three-objective utility.
    coordination.DELAY_WEIGHT = settings.get(
        "delay_weight",
        0.0,
    )
    coordination.FAIRNESS_WEIGHT = settings.get(
        "fairness_weight",
        0.0,
    )


def summarize_for_csv(results, coordination_logs, label, settings):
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
        and log.get("initial_power") != log.get("final_power")
    )

    return {
        "policy": label,
        "steps": len(results),
        "throughput_weight": settings["throughput_weight"],
        "interference_weight": settings["interference_weight"],
        "energy_weight": settings["energy_weight"],
        "delay_weight": settings.get("delay_weight", 0.0),
        "fairness_weight": settings.get("fairness_weight", 0.0),
        "avg_throughput": round(avg_throughput, 2),
        "avg_interference": round(avg_interference, 2),
        "avg_energy": round(avg_energy, 2),
        "avg_reward": round(avg_reward, 2),
        "avg_delay": round(
            sum(result["avg_delay"] for result in results)
            / len(results),
            4,
        ),
        "avg_fairness": round(
            sum(result["fairness"] for result in results)
            / len(results),
            4,
        ),
        "conflicts_detected": conflicts,
        "negotiations_triggered": negotiations,
        "actions_changed": actions_changed,
    }


def save_summary_csv(rows, filename):
    fieldnames = [
        "policy",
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

    with open(filename, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_experiment():
    os.makedirs("results", exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"results/experiment_2_log_{timestamp}.txt"
    csv_filename = f"results/experiment_2_summary_{timestamp}.csv"

    tee = Tee(log_filename)
    original_stdout = sys.stdout
    sys.stdout = tee

    all_summaries = []

    try:
        print("Experiment 2: Utility Weight Sensitivity")
        print(f"Random seed: {RANDOM_SEED}")
        print(f"Steps per policy: {STEPS}")
        print(f"Log file: {log_filename}")
        print(f"CSV summary file: {csv_filename}")

        for name, settings in EXPERIMENTS.items():
            print(f"\n===== Running Policy: {name} =====")
            print(f"Utility weights: {settings}")

            set_utility_weights(settings)

            random.seed(RANDOM_SEED)
            proposed_results, proposed_logs = run_mode(mode="proposed", steps=STEPS)

            summary = summarize_for_csv(
                proposed_results,
                proposed_logs,
                name,
                settings
            )

            all_summaries.append(summary)

        save_summary_csv(all_summaries, csv_filename)

        print("\n===== Experiment 2 Summary =====")
        for row in all_summaries:
            print(row)

    finally:
        sys.stdout = original_stdout
        tee.close()
        print(f"Saved experiment log to: {log_filename}")
        print(f"Saved experiment summary to: {csv_filename}")


if __name__ == "__main__":
    run_experiment()