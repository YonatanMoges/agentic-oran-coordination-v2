# test_v2_2_fallback.py
#
# Verify graceful fallback from Gemini supervision to the
# original deterministic four-candidate coordinator.


from environment import ORANEnvironment

from coordination_v2_2 import (
    coordinate_with_mitigation,
)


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


# Simulate Gemini failure.
supervisory_decision = {
    "diagnosis": (
        "Gemini unavailable."
    ),

    "selected_policy": (
        "balanced"
    ),

    "selected_strategy": (
        "retain_original"
    ),

    "reason": (
        "Controlled fallback test."
    ),

    "confidence": 0.50,

    "used_fallback": True,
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
print("========================================")
print("GEMINI FALLBACK TEST")
print("========================================")

print(
    "Coordination type:",
    log[
        "coordination_type"
    ],
)

print(
    "Gemini fallback:",
    log[
        "gemini_fallback"
    ],
)

print(
    "Selected policy:",
    log[
        "selected_policy"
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


original_log = (
    log[
        "original_coordinator_log"
    ]
)


print(
    "Interaction classification:",
    original_log[
        "interaction_classification"
    ],
)

print(
    "Final deterministic action:",
    original_log[
        "final_power"
    ],
    original_log[
        "final_allocation"
    ],
)

print()
print(
    "Fallback completed successfully."
)