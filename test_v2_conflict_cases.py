from environment import ORANEnvironment
from coordination import (
    evaluate_interaction,
    detect_indirect_conflict,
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


def run_case(
    name,
    power_proposal,
    resource_proposal,
    expected_conflict,
):
    interaction = evaluate_interaction(
        env=env,
        current_power=current_power,
        current_allocation=current_allocation,
        power_proposal=power_proposal,
        resource_proposal=resource_proposal,
    )

    conflict = detect_indirect_conflict(interaction)

    t0 = interaction["original"]["throughput"]
    tp = interaction["power_only"]["throughput"]
    tr = interaction["resource_only"]["throughput"]
    tj = interaction["joint"]["throughput"]

    print(f"\n=== {name} ===")
    print(f"T0 = {t0:.4f}")
    print(f"TP = {tp:.4f}")
    print(f"TR = {tr:.4f}")
    print(f"TJ = {tj:.4f}")
    print(f"Conflict detected: {conflict}")
    print(f"Expected conflict: {expected_conflict}")

    assert conflict is expected_conflict


# ---------------------------------------------------------
# CASE 1
# NO CONFLICT
#
# Power Agent increases BS1 power.
# Resource Agent gives more resources to UE1.
#
# These two actions support the same user, so their
# combination should improve performance rather than clash.
# ---------------------------------------------------------

run_case(
    name="CASE 1 - NO CONFLICT",
    power_proposal={
        "BS1": 3.0,
        "BS2": 2.0,
    },
    resource_proposal={
        "RBG1": "UE1",
        "RBG2": "UE1",
        "RBG3": "UE1",
        "RBG4": "UE3",
    },
    expected_conflict=False,
)


# ---------------------------------------------------------
# CASE 2
# BAD INDIVIDUAL PROPOSAL
#
# Power Agent reduces BS1 power.
# This already hurts throughput by itself.
#
# Even if the joint result is poor, this should NOT be
# classified as an indirect interaction conflict because
# the Power Agent proposal was already harmful alone.
# ---------------------------------------------------------

run_case(
    name="CASE 2 - BAD INDIVIDUAL PROPOSAL",
    power_proposal={
        "BS1": 1.0,
        "BS2": 2.0,
    },
    resource_proposal={
        "RBG1": "UE1",
        "RBG2": "UE1",
        "RBG3": "UE1",
        "RBG4": "UE3",
    },
    expected_conflict=False,
)


# ---------------------------------------------------------
# CASE 3
# TRUE INDIRECT CONFLICT
#
# This is our original hand-worked example.
#
# Power Agent increases BS2 power.
# Resource Agent gives more resources to UE1.
#
# Both are acceptable separately, but together the extra
# BS2 interference hurts the UE receiving more resources.
# ---------------------------------------------------------

run_case(
    name="CASE 3 - INDIRECT CONFLICT",
    power_proposal={
        "BS1": 2.0,
        "BS2": 3.0,
    },
    resource_proposal={
        "RBG1": "UE1",
        "RBG2": "UE1",
        "RBG3": "UE1",
        "RBG4": "UE3",
    },
    expected_conflict=True,
)


print("\nAll V2 conflict-classification checks passed.")