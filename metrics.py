# metrics.py

def log_metrics(step, result, label, coordination_log=None):
    print(f"\n{label} | Step {step}")
    print(f"Throughput: {result['throughput']}")
    print(f"Interference: {result['interference']}")
    print(f"Energy: {result['energy']}")
    print(f"Reward: {result['reward']}")

    if coordination_log:
        print("Coordination Summary:", coordination_log["summary"])
        print("Conflict Detected:", coordination_log["conflict_detected"])

        if coordination_log["negotiation_rounds"]:
            print("Negotiation Rounds:")
            for round_info in coordination_log["negotiation_rounds"]:
                print(f"  Round {round_info['round']} | {round_info['type']} | {round_info['agent']}")


def summarize_results(results, label, coordination_logs=None):
    avg_throughput = sum(r["throughput"] for r in results) / len(results)
    avg_interference = sum(r["interference"] for r in results) / len(results)
    avg_energy = sum(r["energy"] for r in results) / len(results)
    avg_reward = sum(r["reward"] for r in results) / len(results)

    print(f"\n==== {label} Summary ====")
    print(f"Average Throughput: {avg_throughput:.2f}")
    print(f"Average Interference: {avg_interference:.2f}")
    print(f"Average Energy: {avg_energy:.2f}")
    print(f"Average Reward: {avg_reward:.2f}")

    if coordination_logs:
        conflicts = sum(1 for log in coordination_logs if log["conflict_detected"])
        negotiations = sum(
            1 for log in coordination_logs
            if len(log["negotiation_rounds"]) > 1
        )
        actions_changed = sum(
            1
            for log in coordination_logs
            if log["coordination_type"] == "proposed"
            and log.get("initial_power") != log.get("final_power")
        )

        print(f"Conflicts Detected: {conflicts}")
        print(f"Negotiations Triggered: {negotiations}")
        print(f"Actions Changed: {actions_changed}")