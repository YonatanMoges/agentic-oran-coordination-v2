# test_v2_2_gemini_mitigation.py
#
# First live Gemini test for the negotiation-augmented
# agentic O-RAN architecture.
#
# Flow:
#
#   1. Build controlled indirect-conflict state.
#   2. Evaluate first-round interaction.
#   3. Build bounded mitigation context.
#   4. Ask Gemini to choose:
#
#          selected_policy
#          selected_strategy
#
#   5. Pass Gemini's bounded decision to the deterministic
#      mitigation coordinator.
#   6. Verify final throughput feasibility.


from environment import ORANEnvironment

from coordination import (
    evaluate_interaction,
    classify_interaction,
)

from mitigation_context import (
    build_mitigation_context,
)

from mitigation_llm_supervisor import (
    select_mitigation_with_llm,
)

from coordination_v2_2 import (
    coordinate_with_mitigation,
)


# ============================================================
# CONTROLLED STRICT INDIRECT-CONFLICT STATE
# ============================================================

env = ORANEnvironment()


current_power = {
    "BS1": 2.0,
    "BS2": 2.0,
}


power_proposal = {
    "BS1": 2.0,
    "BS2": 3.0,
}


current_allocation = {
    "RBG1": "UE1",
    "RBG2": "UE2",
    "RBG3": "UE3",
    "RBG4": "UE4",
}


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
# FIRST-ROUND INTERACTION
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
print("FIRST-ROUND INTERACTION")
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
# BUILD GEMINI CONTEXT
# ============================================================

context = build_mitigation_context(

    interaction_results=(
        interaction
    ),

    current_power=(
        current_power
    ),

    power_proposal=(
        power_proposal
    ),

    current_allocation=(
        current_allocation
    ),

    resource_proposal=(
        resource_proposal
    ),

    operator_priority=(
        "balanced"
    ),

    throughput_trend=(
        "stable"
    ),
)


print()
print("========================================")
print("CALLING GEMINI")
print("========================================")


# ============================================================
# LIVE GEMINI DECISION
# ============================================================

(
    decision,
    metadata,

) = select_mitigation_with_llm(
    context
)


print()
print("========================================")
print("GEMINI DECISION")
print("========================================")

print(
    "Diagnosis:",
    decision[
        "diagnosis"
    ],
)

print(
    "Selected policy:",
    decision[
        "selected_policy"
    ],
)

print(
    "Selected strategy:",
    decision[
        "selected_strategy"
    ],
)

print(
    "Reason:",
    decision[
        "reason"
    ],
)

print(
    "Confidence:",
    decision[
        "confidence"
    ],
)

print(
    "Used fallback:",
    decision[
        "used_fallback"
    ],
)


print()
print("========================================")
print("GEMINI METADATA")
print("========================================")

print(
    "Model:",
    metadata[
        "model"
    ],
)

print(
    "Latency:",
    round(
        metadata[
            "latency_seconds"
        ],
        3,
    ),
    "seconds",
)

print(
    "Valid response:",
    metadata[
        "valid_response"
    ],
)

print(
    "Semantic rejected:",
    metadata[
        "semantic_rejected"
    ],
)

print(
    "API attempts:",
    metadata[
        "api_attempts"
    ],
)

print(
    "Transient retries:",
    metadata[
        "transient_retry_count"
    ],
)

print(
    "Final API status:",
    metadata[
        "final_api_status"
    ],
)

print(
    "Error:",
    metadata[
        "error"
    ],
)


# ============================================================
# DETERMINISTIC EXECUTION
# ============================================================

(
    final_power,
    final_allocation,
    coordination_log,

) = coordinate_with_mitigation(

    supervisory_decision=(
        decision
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
print("========================================")
print("FINAL COORDINATION RESULT")
print("========================================")

print(
    "Coordination type:",
    coordination_log[
        "coordination_type"
    ],
)


if coordination_log[
    "coordination_type"
] == "deterministic_fallback":

    print(
        "Gemini fallback:",
        coordination_log[
            "gemini_fallback"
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


else:

    print(
        "Selected policy:",
        coordination_log[
            "selected_policy"
        ],
    )

    print(
        "Selected strategy:",
        coordination_log[
            "selected_strategy"
        ],
    )

    print(
        "Final candidate:",
        coordination_log[
            "final_candidate"
        ],
    )

    print(
        "Final source:",
        coordination_log[
            "final_candidate_source"
        ],
    )

    print(
        "Final throughput:",
        round(
            coordination_log[
                "final_throughput"
            ],
            4,
        ),
    )

    print(
        "Final energy:",
        round(
            coordination_log[
                "final_energy"
            ],
            4,
        ),
    )

    print(
        "Final utility:",
        round(
            coordination_log[
                "final_utility"
            ],
            6,
        ),
    )

    print(
        "Throughput feasible:",
        coordination_log[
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


print()
print("========================================")
print("END-TO-END TEST COMPLETE")
print("========================================")