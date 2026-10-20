# test_v2_2_strategy_mapping.py
#
# Controlled validation of the six bounded mitigation strategies.
#
# Purpose:
#
#   Verify that every supervisory strategy label maps to the
#   intended deterministic candidate family and still respects
#   the throughput feasibility rule.
#
# No Gemini API call is made in this test.


from environment import ORANEnvironment

from coordination import (
    evaluate_interaction,
    classify_interaction,
)

from coordination_v2_2 import (
    coordinate_with_mitigation,
)


# ============================================================
# CONTROLLED STRICT INDIRECT-CONFLICT STATE
# ============================================================

env = ORANEnvironment()


# Current Power configuration
current_power = {
    "BS1": 2.0,
    "BS2": 2.0,
}


# Power Agent proposal
power_proposal = {
    "BS1": 2.0,
    "BS2": 3.0,
}


# Current Resource allocation
current_allocation = {
    "RBG1": "UE1",
    "RBG2": "UE2",
    "RBG3": "UE3",
    "RBG4": "UE4",
}


# Resource Agent proposal
resource_proposal = {
    "RBG1": "UE1",
    "RBG2": "UE1",
    "RBG3": "UE1",
    "RBG4": "UE2",
}


power_message = {
    "agent": "PowerAgent",
    "proposal": power_proposal,
}


resource_message = {
    "agent": "ResourceAgent",
    "proposal": resource_proposal,
}


# ============================================================
# FIRST-ROUND CHECK
# ============================================================

interaction = evaluate_interaction(
    env=env,
    current_power=current_power,
    current_allocation=current_allocation,
    power_proposal=power_proposal,
    resource_proposal=resource_proposal,
)


classification = classify_interaction(
    interaction
)


print()
print("========================================")
print("CONTROLLED INTERACTION")
print("========================================")

print(
    "T0:",
    round(
        interaction["original"]["throughput"],
        4,
    ),
)

print(
    "TP:",
    round(
        interaction["power_only"]["throughput"],
        4,
    ),
)

print(
    "TR:",
    round(
        interaction["resource_only"]["throughput"],
        4,
    ),
)

print(
    "TJ:",
    round(
        interaction["joint"]["throughput"],
        4,
    ),
)

print(
    "Classification:",
    classification,
)


if classification != "indirect_conflict":

    raise RuntimeError(
        "Controlled test state is not an indirect conflict."
    )


# ============================================================
# SIX BOUNDED STRATEGIES
# ============================================================

strategies = [
    "retain_original",
    "prefer_power",
    "prefer_resource",
    "moderate_power",
    "moderate_resource",
    "revise_both",
]


# Use balanced policy for this mapping test.
#
# We are testing strategy semantics here, not yet comparing
# different policies.
selected_policy = "balanced"


# ============================================================
# RUN EACH STRATEGY
# ============================================================

print()
print("========================================")
print("STRATEGY MAPPING TEST")
print("========================================")


for strategy in strategies:

    supervisory_decision = {
        "selected_policy": (
            selected_policy
        ),

        "selected_strategy": (
            strategy
        ),

        "diagnosis": (
            "Controlled strategy-mapping test."
        ),

        "reason": (
            "Testing deterministic strategy translation."
        ),

        "confidence": 1.0,

        "used_fallback": False,
    }


    (
        final_power,
        final_allocation,
        log,

    ) = coordinate_with_mitigation(

        supervisory_decision=(
            supervisory_decision
        ),

        power_message=(
            power_message
        ),

        resource_message=(
            resource_message
        ),

        env=env,

        current_power=(
            current_power
        ),

        current_allocation=(
            current_allocation
        ),
    )


    print()
    print("----------------------------------------")
    print(
        "Strategy:",
        strategy,
    )

    print(
        "Candidate count:",
        log[
            "candidate_count"
        ],
    )

    print(
        "Final candidate:",
        log[
            "final_candidate"
        ],
    )

    print(
        "Final source:",
        log[
            "final_candidate_source"
        ],
    )

    print(
        "Final throughput:",
        round(
            log[
                "final_throughput"
            ],
            4,
        ),
    )

    print(
        "Final energy:",
        round(
            log[
                "final_energy"
            ],
            4,
        ),
    )

    print(
        "Final utility:",
        round(
            log[
                "final_utility"
            ],
            6,
        ),
    )

    print(
        "Throughput feasible:",
        log[
            "throughput_feasible"
        ],
    )

    print(
        "Final power:",
        final_power,
    )

    print(
        "Final allocation:",
        final_allocation,
    )


    # --------------------------------------------------------
    # SAFETY ASSERTION
    # --------------------------------------------------------

    if not log[
        "throughput_feasible"
    ]:

        raise RuntimeError(
            f"Safety violation under strategy: {strategy}"
        )


print()
print("========================================")
print("ALL SIX STRATEGIES PASSED SAFETY CHECK")
print("========================================")