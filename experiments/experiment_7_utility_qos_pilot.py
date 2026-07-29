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
SCENARIO = "poor_channel"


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


def set_policy(settings):
    coordination.THROUGHPUT_WEIGHT = settings["throughput_weight"]
    coordination.INTERFERENCE_WEIGHT = settings["interference_weight"]
    coordination.ENERGY_WEIGHT = settings["energy_weight"]
    coordination.DELAY_WEIGHT = settings["delay_weight"]
    coordination.FAIRNESS_WEIGHT = settings["fairness_weight"]


def summarize_results(results, logs, policy_name, settings):
    count = len(results)

    conflicts = sum(
        1 for log in logs
        if log.get("conflict_detected", False)
    )

    negotiations = sum(
        1 for log in logs
        if len(log.get("negotiation_rounds", [])) > 1
    )

    actions_changed = sum(
        1
        for log in logs
        if (
            log.get("initial_power") != log.get("final_power")
            or log.get("initial_allocation")
            != log.get("final_allocation")
        )
    )

    return {
        "scenario": SCENARIO,
        "policy": policy_name,
        "steps": count,
        "throughput_weight": settings["throughput_weight"],
        "interference_weight": settings["interference_weight"],
        "energy_weight": settings["energy_weight"],
        "delay_weight": settings["delay_weight"],
        "fairness_weight": settings["fairness_weight"],
        "avg_throughput": round(
            sum(r["throughput"] for r in results) / count,
            4,
        ),
        "avg_interference": round(
            sum(r["interference"] for r in results) / count,
            4,
        ),
        "avg_energy": round(
            sum(r["energy"] for r in results) / count,
            4,
        ),
        "avg_reward": round(
            sum(r["reward"] for r in results) / count,
            4,
        ),
        "avg_delay": round(
            sum(r["avg_delay"] for r in results) / count,
            4,
        ),
        "avg_fairness": round(
            sum(r["fairness"] for r in results) / count,
            4,
        ),
        "conflicts_detected": conflicts,
        "negotiations_triggered": negotiations,
        "actions_changed": actions_changed,
    }


def save_csv(rows, filename):
    fieldnames = [
        "scenario",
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
    csv_filename = (
        f"results/experiment_7_pilot_summary_{timestamp}.csv"
    )

    summaries = []

    print("Experiment 7 Pilot: QoS-Aware Utility Comparison")
    print(f"Scenario: {SCENARIO}")
    print(f"Seed: {RANDOM_SEED}")
    print(f"Steps per policy: {STEPS}")

    for policy_name, settings in POLICIES.items():
        print(f"\n===== Policy: {policy_name} =====")
        print(f"Settings: {settings}")

        set_policy(settings)
        random.seed(RANDOM_SEED)

        results, logs = run_mode(
            mode="proposed",
            steps=STEPS,
            scenario=SCENARIO,
        )

        summary = summarize_results(
            results,
            logs,
            policy_name,
            settings,
        )

        summaries.append(summary)

    save_csv(summaries, csv_filename)

    print("\n===== Experiment 7 Pilot Summary =====")
    for row in summaries:
        print(row)

    print(f"\nSaved summary to: {csv_filename}")


if __name__ == "__main__":
    run_experiment()