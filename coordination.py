# coordination.py

from config import (
    INTERFERENCE_THRESHOLD,
    THROUGHPUT_WEIGHT,
    INTERFERENCE_WEIGHT,
    ENERGY_WEIGHT
)


CONFLICT_PENALTY_WEIGHT = 2.0


def calculate_utility(result):
    """
    Utility function used by the Coordination Engine.
    Higher throughput is good.
    Higher interference and energy are bad.
    Extra penalty is applied if interference exceeds the threshold.
    """

    utility = (
        THROUGHPUT_WEIGHT * result["throughput"]
        - INTERFERENCE_WEIGHT * result["interference"]
        - ENERGY_WEIGHT * result["energy"]
    )

    if result["interference"] > INTERFERENCE_THRESHOLD:
        conflict_penalty = CONFLICT_PENALTY_WEIGHT * (
            result["interference"] - INTERFERENCE_THRESHOLD
        )
        utility -= conflict_penalty

    return utility


def detect_conflict(power, interference):
    return interference > INTERFERENCE_THRESHOLD


def baseline_coordination(power, allocation):
    coordination_log = {
        "coordination_type": "baseline",
        "conflict_detected": False,
        "negotiation_rounds": [],
        "final_power": power,
        "final_allocation": allocation,
        "summary": "Baseline mode: actions executed without explicit coordination."
    }

    return power, allocation, coordination_log


def proposed_coordination(power_message, resource_message, interference, env):
    power = power_message["proposal"]
    allocation = resource_message["proposal"]

    negotiation_rounds = []

    print("\nCoordination Engine")
    print(f"Received from PowerAgent: {power_message}")
    print(f"Received from ResourceAgent: {resource_message}")
    print(
        f"Initial -> Power: {power}, Allocation: {allocation}, "
        f"Interference: {interference}"
    )

    conflict_detected = detect_conflict(power, interference)

    if conflict_detected:
        print("Conflict detected: High interference")

        objection = {
            "round": 1,
            "type": "objection",
            "agent": "ResourceAgent",
            "message": "High interference may negatively affect resource allocation.",
            "observed_interference": interference
        }
        negotiation_rounds.append(objection)

        candidate_powers = ["low", "medium", "high"]
        candidate_evaluations = []

        best_power = power
        best_utility = float("-inf")

        for candidate in candidate_powers:
            candidate_result = env.evaluate_action(candidate, allocation)
            utility = calculate_utility(candidate_result)

            candidate_evaluations.append({
                "power": candidate,
                "throughput": candidate_result["throughput"],
                "interference": candidate_result["interference"],
                "energy": candidate_result["energy"],
                "utility": round(utility, 2)
            })

            if utility > best_utility:
                best_utility = utility
                best_power = candidate

        old_power = power
        power = best_power

        revision_reason = (
            f"Selected {power} after comparing candidate utilities. "
            f"Best utility score: {best_utility:.2f}."
        )

        revision = {
            "round": 2,
            "type": "utility_evaluation",
            "agent": "CoordinationEngine",
            "candidate_evaluations": candidate_evaluations,
            "old_proposal": old_power,
            "new_proposal": power,
            "reason": revision_reason
        }
        negotiation_rounds.append(revision)

        agreement = {
            "round": 3,
            "type": "agreement",
            "agent": "CoordinationEngine",
            "final_power": power,
            "final_allocation": allocation,
            "message": "Final coordinated action accepted after negotiation."
        }
        negotiation_rounds.append(agreement)

        print("Candidate Evaluations:")
        for item in candidate_evaluations:
            print(
                f"  Power={item['power']} | "
                f"Throughput={item['throughput']} | "
                f"Interference={item['interference']} | "
                f"Energy={item['energy']} | "
                f"Utility={item['utility']} | "
                f"Weights(T={THROUGHPUT_WEIGHT}, I={INTERFERENCE_WEIGHT}, E={ENERGY_WEIGHT})"
            )

        print(f"Negotiation Result -> Power: {power}, Allocation: {allocation}")
        print(f"Negotiation Reason -> {revision_reason}")

    else:
        print("No conflict detected. Original proposals accepted.")

        agreement = {
            "round": 1,
            "type": "agreement",
            "agent": "CoordinationEngine",
            "final_power": power,
            "final_allocation": allocation,
            "message": "No conflict detected. Original proposals accepted."
        }
        negotiation_rounds.append(agreement)

    coordination_log = {
        "coordination_type": "proposed",
        "conflict_detected": conflict_detected,
        "initial_power": power_message["proposal"],
        "initial_allocation": resource_message["proposal"],
        "final_power": power,
        "final_allocation": allocation,
        "interference": interference,
        "negotiation_rounds": negotiation_rounds,
        "summary": "Proposed mode: structured messages used for explicit conflict detection, utility-aware negotiation, and action selection."
    }

    return power, allocation, coordination_log
