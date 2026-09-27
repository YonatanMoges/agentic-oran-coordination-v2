from environment import ORANEnvironment
from coordination import (
    evaluate_interaction,
    classify_interaction,
)


env = ORANEnvironment()

current_power = {
    "BS1": 2.0,
    "BS2": 2.0,
}

current_allocation = {
    "RBG1": "UE1",
    "RBG2": "UE1",
    "RBG3": "UE3",
    "RBG4": "UE3",
}


def check_case(
    name,
    power_proposal,
    resource_proposal,
    expected,
):
    interaction = evaluate_interaction(
        env=env,
        current_power=current_power,
        current_allocation=current_allocation,
        power_proposal=power_proposal,
        resource_proposal=resource_proposal,
    )

    result = classify_interaction(interaction)

    print(f"{name}: {result}")

    assert result == expected


# Case 1: safe joint action
check_case(
    "Case 1",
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


# Case 2: one proposal is already throughput-degrading
check_case(
    "Case 2",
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


# Case 3: genuine indirect interaction conflict
check_case(
    "Case 3",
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
    "\nAll V2 interaction-classification checks passed."
)