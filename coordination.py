# coordination.py
#
# V2: pre-execution indirect-conflict coordination.
#
# Main idea:
#   1. Evaluate the current/original configuration -> T0
#   2. Evaluate the Power Agent proposal alone     -> TP
#   3. Evaluate the Resource Agent proposal alone  -> TR
#   4. Evaluate both proposals together            -> TJ
#
# A pre-execution indirect conflict is declared when:
#
#   TP >= T0
#   TR >= T0
#   TJ < min(TP, TR)
#
# In words:
#   each proposal is acceptable by itself, but combining them
#   produces a worse throughput outcome than either proposal alone.
#
# If a conflict exists, the coordinator compares candidate configurations
# using a normalized throughput-energy utility and selects the best one.

from copy import deepcopy


# ---------------------------------------------------------------------------
# V2 coordination policy
# ---------------------------------------------------------------------------

THROUGHPUT_WEIGHT = 0.70
ENERGY_WEIGHT = 0.30

# Numerical tolerance so tiny floating-point differences do not create
# artificial conflicts.
EPSILON = 1e-9


def baseline_coordination(power_message, resource_message):
    """
    Baseline: execute both agent proposals without explicit coordination.

    This is the comparison case for the proposed coordinator.
    """
    power = deepcopy(power_message["proposal"])
    allocation = deepcopy(resource_message["proposal"])

    coordination_log = {
        "coordination_type": "baseline",
        "conflict_detected": False,
        "initial_power": deepcopy(power),
        "initial_allocation": deepcopy(allocation),
        "final_power": deepcopy(power),
        "final_allocation": deepcopy(allocation),
        "negotiation_rounds": [],
        "summary": (
            "Baseline mode: both agent proposals are executed together "
            "without pre-execution interaction checking."
        ),
    }

    return power, allocation, coordination_log


def evaluate_interaction(
    env,
    current_power,
    current_allocation,
    power_proposal,
    resource_proposal,
):
    """
    Evaluate the four configurations needed to isolate interaction effects.

    T0:
        current power + current allocation

    TP:
        proposed power + current allocation

    TR:
        current power + proposed allocation

    TJ:
        proposed power + proposed allocation
    """

    original = env.evaluate_action(
        current_power,
        current_allocation,
    )

    power_only = env.evaluate_action(
        power_proposal,
        current_allocation,
    )

    resource_only = env.evaluate_action(
        current_power,
        resource_proposal,
    )

    joint = env.evaluate_action(
        power_proposal,
        resource_proposal,
    )

    return {
        "original": original,
        "power_only": power_only,
        "resource_only": resource_only,
        "joint": joint,
    }


def detect_indirect_conflict(interaction_results):
    """
    Detect the V2 pre-execution indirect conflict.

    A conflict exists only if:
      1. Power proposal alone is not worse than current configuration.
      2. Resource proposal alone is not worse than current configuration.
      3. Their joint execution is worse than BOTH individual proposals.

    This operational criterion is intentionally stricter than merely checking
    whether the joint action has lower throughput than the current state.
    It isolates degradation caused by the interaction between the proposals.
    """

    t0 = interaction_results["original"]["throughput"]
    tp = interaction_results["power_only"]["throughput"]
    tr = interaction_results["resource_only"]["throughput"]
    tj = interaction_results["joint"]["throughput"]

    power_individually_acceptable = (
        tp + EPSILON >= t0
    )

    resource_individually_acceptable = (
        tr + EPSILON >= t0
    )

    joint_is_worse = (
        tj + EPSILON < min(tp, tr)
    )

    conflict = (
        power_individually_acceptable
        and resource_individually_acceptable
        and joint_is_worse
    )

    return conflict

def classify_interaction(interaction_results):
    """
    Classify the relationship between the two agent proposals.

    Returns:
        "individual_proposal_issue"
            At least one proposal reduces throughput by itself.

        "indirect_conflict"
            Both proposals are individually acceptable, but their
            combination performs worse than both individual outcomes.

        "safe_joint"
            No harmful interaction is detected and both proposals
            are individually acceptable.
    """

    t0 = interaction_results["original"]["throughput"]
    tp = interaction_results["power_only"]["throughput"]
    tr = interaction_results["resource_only"]["throughput"]

    power_acceptable = (
        tp + EPSILON >= t0
    )

    resource_acceptable = (
        tr + EPSILON >= t0
    )

    if not power_acceptable or not resource_acceptable:
        return "individual_proposal_issue"

    if detect_indirect_conflict(interaction_results):
        return "indirect_conflict"

    return "safe_joint"

def calculate_conflict_severity(interaction_results):
    """
    Measure how much worse the joint proposal is than the weaker of the
    two individually acceptable proposals.

        severity = (min(TP, TR) - TJ) / min(TP, TR)

    Returns a fraction:
        0.069 -> 6.9%
    """

    tp = interaction_results["power_only"]["throughput"]
    tr = interaction_results["resource_only"]["throughput"]
    tj = interaction_results["joint"]["throughput"]

    reference = min(tp, tr)

    if reference <= 0:
        return 0.0

    severity = (
        reference - tj
    ) / reference

    return max(0.0, severity)


def _candidate_configurations(
    current_power,
    current_allocation,
    power_proposal,
    resource_proposal,
):
    """
    Four transparent alternatives.

    For the first V2 implementation we intentionally avoid a large search
    space. The coordinator compares:
      - original configuration
      - Power Agent proposal only
      - Resource Agent proposal only
      - both proposals together
    """

    return {
        "original": {
            "power": deepcopy(current_power),
            "allocation": deepcopy(current_allocation),
        },
        "power_only": {
            "power": deepcopy(power_proposal),
            "allocation": deepcopy(current_allocation),
        },
        "resource_only": {
            "power": deepcopy(current_power),
            "allocation": deepcopy(resource_proposal),
        },
        "joint": {
            "power": deepcopy(power_proposal),
            "allocation": deepcopy(resource_proposal),
        },
    }


def evaluate_candidates(
    env,
    current_power,
    current_allocation,
    power_proposal,
    resource_proposal,
    throughput_weight=None,
    energy_weight=None,
):
    """
    Evaluate candidate configurations and calculate normalized utility.

        U(a) =
            w_T * T(a) / T_max
            -
            w_E * E(a) / E_max

    Throughput is rewarded.
    Power/energy cost is penalized.

    Only candidates preserving at least the original throughput
    are considered feasible.
    """

    if throughput_weight is None:
        throughput_weight = THROUGHPUT_WEIGHT

    if energy_weight is None:
        energy_weight = ENERGY_WEIGHT

    if throughput_weight < 0 or energy_weight < 0:
        raise ValueError(
            "Utility weights must be non-negative."
        )

    if abs(
        (throughput_weight + energy_weight) - 1.0
    ) > 1e-9:
        raise ValueError(
            "V2 utility weights must sum to 1.0."
        )

    configs = _candidate_configurations(
        current_power=current_power,
        current_allocation=current_allocation,
        power_proposal=power_proposal,
        resource_proposal=resource_proposal,
    )

    evaluated = {}

    for name, config in configs.items():
        result = env.evaluate_action(
            config["power"],
            config["allocation"],
        )

        evaluated[name] = {
            "power": deepcopy(config["power"]),
            "allocation": deepcopy(config["allocation"]),
            "result": result,
        }

    baseline_throughput = (
        evaluated["original"]["result"]["throughput"]
    )

    for item in evaluated.values():
        item["throughput_feasible"] = (
            item["result"]["throughput"] + EPSILON
            >= baseline_throughput
        )

    max_throughput = max(
        item["result"]["throughput"]
        for item in evaluated.values()
    )

    max_energy = max(
        item["result"]["energy"]
        for item in evaluated.values()
    )

    for item in evaluated.values():
        result = item["result"]

        normalized_throughput = (
            result["throughput"] / max_throughput
            if max_throughput > 0
            else 0.0
        )

        normalized_energy = (
            result["energy"] / max_energy
            if max_energy > 0
            else 0.0
        )

        utility = (
            throughput_weight
            * normalized_throughput
            -
            energy_weight
            * normalized_energy
        )

        item["normalized_throughput"] = (
            normalized_throughput
        )
        item["normalized_energy"] = (
            normalized_energy
        )
        item["utility"] = utility

    return evaluated


def _select_best_candidate(candidate_evaluations):
    """
    Select the highest-utility candidate among configurations
    that preserve at least the original throughput.

    The original configuration is always feasible, so a valid
    candidate will always exist.
    """

    best_name = None
    best_utility = float("-inf")

    for name, item in candidate_evaluations.items():

        if not item["throughput_feasible"]:
            continue

        utility = item["utility"]

        if utility > best_utility + EPSILON:
            best_name = name
            best_utility = utility

    return (
        best_name,
        candidate_evaluations[best_name],
    )


def proposed_coordination(
    power_message,
    resource_message,
    env,
    current_power,
    current_allocation,
    throughput_weight=None,
    energy_weight=None,
):
    """
    V2 explicit coordination.

    Inputs:
        power_message["proposal"]
            proposed per-BS power action

        resource_message["proposal"]
            proposed RBG allocation

        current_power
            currently active per-BS power configuration

        current_allocation
            currently active RBG allocation

    The function predicts the effect of both proposals BEFORE execution.
    """
    if throughput_weight is None:
        throughput_weight = THROUGHPUT_WEIGHT

    if energy_weight is None:
        energy_weight = ENERGY_WEIGHT

    power_proposal = deepcopy(
        power_message["proposal"]
    )
    resource_proposal = deepcopy(
        resource_message["proposal"]
    )

    interaction = evaluate_interaction(
        env=env,
        current_power=current_power,
        current_allocation=current_allocation,
        power_proposal=power_proposal,
        resource_proposal=resource_proposal,
    )

    interaction_classification = (
        classify_interaction(interaction)
    )

    conflict_detected = (
        interaction_classification
        == "indirect_conflict"
    )

    requires_resolution = (
        interaction_classification
        != "safe_joint"
    )

    severity = (
        calculate_conflict_severity(interaction)
        if conflict_detected
        else 0.0
    )

    t0 = interaction["original"]["throughput"]
    tp = interaction["power_only"]["throughput"]
    tr = interaction["resource_only"]["throughput"]
    tj = interaction["joint"]["throughput"]

    print("\n=== V2 COORDINATION ENGINE ===")
    print(f"T0  (original):      {t0}")
    print(f"TP  (power only):    {tp}")
    print(f"TR  (resource only): {tr}")
    print(f"TJ  (joint):         {tj}")

    negotiation_rounds = []

    if not requires_resolution:
        final_power = power_proposal
        final_allocation = resource_proposal

        print(
            "Both proposals are individually acceptable and "
            "no harmful interaction was detected. "
            "Joint proposal accepted."
        )

        negotiation_rounds.append(
            {
                "round": 1,
                "type": "agreement",
                "agent": "CoordinationEngine",
                "message": (
                    "The joint proposal did not satisfy the "
                    "indirect-conflict condition and was accepted."
                ),
            }
        )

        candidate_evaluations = {}

    else:
        if interaction_classification == "indirect_conflict":
            print(
                "Indirect conflict detected."
            )
            print(
                f"Conflict severity: "
                f"{severity * 100:.2f}%"
            )
        else:
            print(
                "Individual proposal issue detected."
            )
            print(
                "At least one proposal reduces throughput "
                "when evaluated independently."
            )

        if interaction_classification == "indirect_conflict":
            negotiation_rounds.append(
                {
                    "round": 1,
                    "type": "objection",
                    "agent": "CoordinationEngine",
                    "classification": "indirect_conflict",
                    "message": (
                        "Each proposal is acceptable individually, "
                        "but their predicted joint execution reduces "
                        "throughput below both individual outcomes."
                    ),
                    "throughput": {
                        "T0": t0,
                        "TP": tp,
                        "TR": tr,
                        "TJ": tj,
                    },
                    "severity": severity,
                }
            )

        else:
            negotiation_rounds.append(
                {
                    "round": 1,
                    "type": "objection",
                    "agent": "CoordinationEngine",
                    "classification": "individual_proposal_issue",
                    "message": (
                        "At least one proposal reduces throughput "
                        "when evaluated independently. Candidate "
                        "resolution is required, but this is not "
                        "classified as an indirect interaction conflict."
                    ),
                    "throughput": {
                        "T0": t0,
                        "TP": tp,
                        "TR": tr,
                        "TJ": tj,
                    },
                }
            )
        candidate_evaluations = (
            evaluate_candidates(
                env=env,
                current_power=current_power,
                current_allocation=current_allocation,
                power_proposal=power_proposal,
                resource_proposal=resource_proposal,
                throughput_weight=throughput_weight,
                energy_weight=energy_weight,
            )
        )

        best_name, best = (
            _select_best_candidate(
                candidate_evaluations
            )
        )

        final_power = deepcopy(
            best["power"]
        )
        final_allocation = deepcopy(
            best["allocation"]
        )

        negotiation_rounds.append(
            {
                "round": 2,
                "type": "candidate_evaluation",
                "agent": "CoordinationEngine",
                "selected_candidate": best_name,
                "candidate_evaluations": {
                    name: {
                        "throughput": round(
                            item["result"]["throughput"],
                            4,
                        ),
                        "energy": round(
                            item["result"]["energy"],
                            4,
                        ),
                        "normalized_throughput": round(
                            item["normalized_throughput"],
                            4,
                        ),
                        "normalized_energy": round(
                            item["normalized_energy"],
                            4,
                        ),
                        "utility": round(
                            item["utility"],
                            4,
                        ),
                        "throughput_feasible": (
                            item["throughput_feasible"]
                        ),
                    }
                    for name, item
                    in candidate_evaluations.items()
                },
            }
        )

        print("\nCandidate evaluations:")

        for name, item in candidate_evaluations.items():
            print(
                f"{name:14} | "
                f"T={item['result']['throughput']:.4f} | "
                f"E={item['result']['energy']:.4f} | "
                f"U={item['utility']:.4f} | "
                f"Feasible={item['throughput_feasible']}"
            )

        print(
            f"\nSelected candidate: {best_name}"
        )

        negotiation_rounds.append(
            {
                "round": 3,
                "type": "agreement",
                "agent": "CoordinationEngine",
                "message": (
                    "Final action selected after transparent "
                    "candidate comparison."
                ),
                "final_power": deepcopy(
                    final_power
                ),
                "final_allocation": deepcopy(
                    final_allocation
                ),
            }
        )

    coordination_log = {
        "coordination_type": "proposed_v2",
        "interaction_classification": (
            interaction_classification
        ),
        "conflict_detected": (
            conflict_detected
        ),
        "conflict_severity": round(
            severity,
            6,
        ),
        "throughput_comparison": {
            "T0": t0,
            "TP": tp,
            "TR": tr,
            "TJ": tj,
        },
        "initial_power_proposal": deepcopy(
            power_proposal
        ),
        "initial_resource_proposal": deepcopy(
            resource_proposal
        ),
        "final_power": deepcopy(
            final_power
        ),
        "final_allocation": deepcopy(
            final_allocation
        ),
        "utility_weights": {
            "throughput": throughput_weight,
            "energy": energy_weight,
        },
        "negotiation_rounds": (
            negotiation_rounds
        ),
        "summary": (
            "V2 proposed mode: pre-execution evaluation "
            "isolates harmful interaction between independently "
            "acceptable power and resource proposals, then "
            "selects a transparent throughput-energy compromise."
        ),
    }

    return (
        final_power,
        final_allocation,
        coordination_log,
    )
