# metrics.py


def log_metrics(step, result, label, coordination_log=None):
    """
    Print per-step system metrics and optional coordination details.
    """

    print(f"\n{label} | Step {step}")
    print(f"Throughput: {result['throughput']}")
    print(f"Interference: {result['interference']}")
    print(f"Energy: {result['energy']}")
    print(f"Reward: {result['reward']}")
    print(f"Average Delay: {result.get('avg_delay', 0.0)}")
    print(f"Fairness: {result.get('fairness', 0.0)}")

    if coordination_log:
        print(
            "Coordination Summary:",
            coordination_log.get("summary", "No summary available"),
        )
        print(
            "Conflict Detected:",
            coordination_log.get("conflict_detected", False),
        )

        negotiation_rounds = coordination_log.get(
            "negotiation_rounds",
            [],
        )

        if negotiation_rounds:
            print("Negotiation Rounds:")

            for round_info in negotiation_rounds:
                print(
                    f"  Round {round_info.get('round')} | "
                    f"{round_info.get('type')} | "
                    f"{round_info.get('agent')}"
                )


def summarize_results(results, label, coordination_logs=None):
    """
    Calculate, print, and return aggregate simulation metrics.
    """

    if not results:
        raise ValueError("Cannot summarize an empty results list.")

    count = len(results)

    avg_throughput = sum(
        result["throughput"] for result in results
    ) / count

    avg_interference = sum(
        result["interference"] for result in results
    ) / count

    avg_energy = sum(
        result["energy"] for result in results
    ) / count

    avg_reward = sum(
        result["reward"] for result in results
    ) / count

    avg_delay = sum(
        result.get("avg_delay", 0.0)
        for result in results
    ) / count

    avg_fairness = sum(
        result.get("fairness", 0.0)
        for result in results
    ) / count

    summary = {
        "steps": count,
        "avg_throughput": round(avg_throughput, 2),
        "avg_interference": round(avg_interference, 2),
        "avg_energy": round(avg_energy, 2),
        "avg_reward": round(avg_reward, 2),
        "avg_delay": round(avg_delay, 4),
        "avg_fairness": round(avg_fairness, 4),
        "conflicts_detected": 0,
        "negotiations_triggered": 0,
        "actions_changed": 0,
    }

    if coordination_logs:
        summary["conflicts_detected"] = sum(
            1
            for log in coordination_logs
            if log.get("conflict_detected", False)
        )

        summary["negotiations_triggered"] = sum(
            1
            for log in coordination_logs
            if (
                log.get("coordination_type") == "proposed"
                and len(log.get("negotiation_rounds", [])) > 1
            )
        )

        summary["actions_changed"] = sum(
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

    print(f"\n==== {label} Summary ====")
    print(f"Average Throughput: {summary['avg_throughput']:.2f}")
    print(f"Average Interference: {summary['avg_interference']:.2f}")
    print(f"Average Energy: {summary['avg_energy']:.2f}")
    print(f"Average Reward: {summary['avg_reward']:.2f}")
    print(f"Average Delay: {summary['avg_delay']:.4f}")
    print(f"Average Fairness: {summary['avg_fairness']:.4f}")

    if coordination_logs:
        print(
            f"Conflicts Detected: "
            f"{summary['conflicts_detected']}"
        )
        print(
            f"Negotiations Triggered: "
            f"{summary['negotiations_triggered']}"
        )
        print(
            f"Actions Changed: "
            f"{summary['actions_changed']}"
        )

    return summary