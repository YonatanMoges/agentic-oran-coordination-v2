from environment import ORANEnvironment
from coordination import proposed_coordination


CURRENT_POWER = {
    "BS1": 2.0,
    "BS2": 2.0,
}

CURRENT_ALLOCATION = {
    "RBG1": "UE1",
    "RBG2": "UE1",
    "RBG3": "UE3",
    "RBG4": "UE3",
}


def run_case(
    name,
    power_proposal,
    resource_proposal,
    expected_classification,
):
    env = ORANEnvironment()

    power_message = {
        "agent": "PowerAgent",
        "proposal": power_proposal,
        "reason": "V2 test proposal",
    }

    resource_message = {
        "agent": "ResourceAgent",
        "proposal": resource_proposal,
        "reason": "V2 test proposal",
    }

    final_power, final_allocation, log = (
        proposed_coordination(
            power_message=power_message,
            resource_message=resource_message,
            env=env,
            current_power=CURRENT_POWER,
            current_allocation=CURRENT_ALLOCATION,
        )
    )

    print(f"\n--- {name} RESULT ---")
    print(
        "Classification:",
        log["interaction_classification"],
    )
    print("Final power:", final_power)
    print("Final allocation:", final_allocation)

    assert (
        log["interaction_classification"]
        == expected_classification
    )

    final_result = env.evaluate_action(
        final_power,
        final_allocation,
    )

    original_result = env.evaluate_action(
        CURRENT_POWER,
        CURRENT_ALLOCATION,
    )

    # Any resolved action must preserve baseline throughput.
    assert (
        final_result["throughput"] + 1e-9
        >= original_result["throughput"]
    )


# --------------------------------------------------
# CASE 1: SAFE JOINT
# Expected: execute both proposals.
# --------------------------------------------------

run_case(
    "CASE 1 - SAFE JOINT",
    {
        "BS1": 3.0,
        "BS2": 2.0,
    },
    {
        "RBG1": "UE1",
        "RBG2": "UE1",
        "RBG3": "UE1",
        "RBG4": "UE3",
    },
    "safe_joint",
)


# --------------------------------------------------
# CASE 2: INDIVIDUAL PROPOSAL ISSUE
# Expected: resolution prevents throughput degradation.
# --------------------------------------------------

run_case(
    "CASE 2 - INDIVIDUAL ISSUE",
    {
        "BS1": 1.0,
        "BS2": 2.0,
    },
    {
        "RBG1": "UE1",
        "RBG2": "UE1",
        "RBG3": "UE1",
        "RBG4": "UE3",
    },
    "individual_proposal_issue",
)


# --------------------------------------------------
# CASE 3: INDIRECT CONFLICT
# Expected: conflict detected and resolved.
# --------------------------------------------------

run_case(
    "CASE 3 - INDIRECT CONFLICT",
    {
        "BS1": 2.0,
        "BS2": 3.0,
    },
    {
        "RBG1": "UE1",
        "RBG2": "UE1",
        "RBG3": "UE1",
        "RBG4": "UE3",
    },
    "indirect_conflict",
)


print(
    "\nAll V2 end-to-end coordination checks passed."
)