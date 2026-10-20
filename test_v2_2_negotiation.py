# test_v2_2_negotiation.py
#
# Standalone test for V2.2 bounded second-round negotiation.
#
# Goal:
#   Verify that the negotiation layer can:
#     1. identify joint pressure,
#     2. generate informed Power counterproposals,
#     3. generate informed Resource counterproposals.
#
# This test does NOT call the coordinator yet.


from negotiation import (
    count_rbgs_per_bs,
    identify_joint_pressure,
    generate_informed_power_counterproposals,
    generate_informed_resource_counterproposals,
)


# ============================================================
# CONTROLLED TEST STATE
# ============================================================

SERVING_BS = {
    "UE1": "BS1",
    "UE2": "BS1",
    "UE3": "BS2",
    "UE4": "BS2",
}


CURRENT_POWER = {
    "BS1": 2.0,
    "BS2": 2.0,
}


POWER_PROPOSAL = {
    "BS1": 3.0,
    "BS2": 2.0,
}


CURRENT_ALLOCATION = {
    "RBG1": "UE1",
    "RBG2": "UE2",
    "RBG3": "UE3",
    "RBG4": "UE4",
}


RESOURCE_PROPOSAL = {
    "RBG1": "UE1",
    "RBG2": "UE1",
    "RBG3": "UE1",
    "RBG4": "UE4",
}


# ============================================================
# DISPLAY FIRST-ROUND STATE
# ============================================================

print("\n" + "=" * 72)
print("V2.2 NEGOTIATION STANDALONE TEST")
print("=" * 72)

print("\nFIRST-ROUND POWER")
print("Current:", CURRENT_POWER)
print("Proposal:", POWER_PROPOSAL)

print("\nFIRST-ROUND RESOURCE")
print("Current:", CURRENT_ALLOCATION)
print("Proposal:", RESOURCE_PROPOSAL)


# ============================================================
# RBG COUNTS
# ============================================================

current_counts = count_rbgs_per_bs(
    CURRENT_ALLOCATION,
    SERVING_BS,
)

proposed_counts = count_rbgs_per_bs(
    RESOURCE_PROPOSAL,
    SERVING_BS,
)

print("\nRBG SUPPORT PER BS")
print("Current:", current_counts)
print("Proposed:", proposed_counts)


# ============================================================
# IDENTIFY INTERACTION PRESSURE
# ============================================================

pressured_bs = identify_joint_pressure(
    current_power=CURRENT_POWER,
    power_proposal=POWER_PROPOSAL,
    current_allocation=CURRENT_ALLOCATION,
    resource_proposal=RESOURCE_PROPOSAL,
    serving_bs=SERVING_BS,
)

print("\nJOINT PRESSURE")
print("Pressured BSs:", pressured_bs)


# ============================================================
# POWER SECOND ROUND
# ============================================================

power_counterproposals = (
    generate_informed_power_counterproposals(
        current_power=CURRENT_POWER,
        power_proposal=POWER_PROPOSAL,
        current_allocation=CURRENT_ALLOCATION,
        resource_proposal=RESOURCE_PROPOSAL,
        serving_bs=SERVING_BS,
    )
)

print("\nPOWER COUNTERPROPOSALS")

if not power_counterproposals:
    print("None")
else:
    for i, item in enumerate(
        power_counterproposals,
        start=1,
    ):
        print(
            f"{i}. BS={item['changed_bs']}"
        )
        print(
            "   Proposal:",
            item["proposal"],
        )
        print(
            "   Reason:",
            item["reason"],
        )


# ============================================================
# RESOURCE SECOND ROUND
# ============================================================

resource_counterproposals = (
    generate_informed_resource_counterproposals(
        current_power=CURRENT_POWER,
        power_proposal=POWER_PROPOSAL,
        current_allocation=CURRENT_ALLOCATION,
        resource_proposal=RESOURCE_PROPOSAL,
        serving_bs=SERVING_BS,
    )
)

print("\nRESOURCE COUNTERPROPOSALS")

if not resource_counterproposals:
    print("None")
else:
    for i, item in enumerate(
        resource_counterproposals,
        start=1,
    ):
        print(
            f"{i}. BS={item['changed_bs']}, "
            f"RBG={item['changed_rbg']}"
        )
        print(
            "   Proposal:",
            item["proposal"],
        )
        print(
            "   Reason:",
            item["reason"],
        )


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("SUMMARY")
print("=" * 72)

print(
    "Joint pressure detected:",
    bool(pressured_bs),
)

print(
    "Power counterproposals:",
    len(power_counterproposals),
)

print(
    "Resource counterproposals:",
    len(resource_counterproposals),
)