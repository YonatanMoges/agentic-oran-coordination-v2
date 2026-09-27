# test_v2_dynamic_run.py
#
# First multi-step V2 integration run.
#
# Pipeline:
#
# Environment state
#       ↓
# Power Agent + Resource Agent
#       ↓
# Coordination Engine
#       ↓
# Selected action
#       ↓
# Environment
#       ↓
# Updated state
#
# This is NOT yet the final experiment.
# Its purpose is to verify that the complete V2 system behaves
# dynamically across multiple time steps.

import random

from environment import ORANEnvironment
from agents import PowerAgent, ResourceAgent
from coordination import proposed_coordination


# ------------------------------------------------------------
# REPRODUCIBILITY
# ------------------------------------------------------------

random.seed(42)


# ------------------------------------------------------------
# SIMULATION SETTINGS
# ------------------------------------------------------------

STEPS = 30


# ------------------------------------------------------------
# INITIALIZE SYSTEM
# ------------------------------------------------------------

env = ORANEnvironment(
    scenario="normal"
)

power_agent = PowerAgent()
resource_agent = ResourceAgent()


# ------------------------------------------------------------
# INITIAL OPERATING CONFIGURATION
# ------------------------------------------------------------
#
# Start from a neutral balanced allocation:
# one RBG per UE.
#
# We deliberately do NOT initialize the simulation with the
# throughput-maximizing UE1/UE3 allocation used in the hand-built
# conflict example. Otherwise the coordinator begins at a local
# throughput optimum and repeatedly rejects demand-driven changes.
#
# The hand-built tests remain unchanged.

current_power = {
    "BS1": 2.0,
    "BS2": 2.0,
}

current_allocation = {
    "RBG1": "UE1",
    "RBG2": "UE2",
    "RBG3": "UE3",
    "RBG4": "UE4",
}


# ------------------------------------------------------------
# METRICS
# ------------------------------------------------------------

throughputs = []
power_costs = []

classification_counts = {
    "safe_joint": 0,
    "individual_proposal_issue": 0,
    "indirect_conflict": 0,
}

actions_changed = 0


print("\n========================================")
print("V2 DYNAMIC MULTI-STEP RUN")
print("========================================")


# ------------------------------------------------------------
# MAIN LOOP
# ------------------------------------------------------------

for step in range(1, STEPS + 1):

    # --------------------------------------------------------
    # 1. Observe current network state.
    # --------------------------------------------------------

    state = env.get_state()

    # --------------------------------------------------------
    # 2. Independent agents generate proposals.
    # --------------------------------------------------------

    power_message = (
        power_agent.propose_action(state)
    )

    resource_message = (
        resource_agent.propose_action(state)
    )

    # --------------------------------------------------------
    # 3. Coordinator evaluates their interaction.
    # --------------------------------------------------------

    (
        final_power,
        final_allocation,
        coordination_log,
    ) = proposed_coordination(
        power_message=power_message,
        resource_message=resource_message,
        env=env,
        current_power=current_power,
        current_allocation=current_allocation,
    )

    classification = (
        coordination_log[
            "interaction_classification"
        ]
    )

    classification_counts[
        classification
    ] += 1

    # --------------------------------------------------------
    # 4. Check whether coordinator changed the joint proposal.
    # --------------------------------------------------------

    proposed_power = (
        power_message["proposal"]
    )

    proposed_allocation = (
        resource_message["proposal"]
    )

    changed = (
        final_power != proposed_power
        or final_allocation != proposed_allocation
    )

    if changed:
        actions_changed += 1

    # --------------------------------------------------------
    # 5. Execute selected action.
    # --------------------------------------------------------

    result = env.step(
        final_power,
        final_allocation,
    )

    throughputs.append(
        result["throughput"]
    )

    power_costs.append(
        result["energy"]
    )

    # --------------------------------------------------------
    # 6. Print compact step summary.
    # --------------------------------------------------------

    print(
        f"\nSTEP {step:02d}"
        f" | T={result['throughput']:.4f}"
        f" | P={result['energy']:.2f}"
        f" | {classification}"
        f" | Changed={changed}"
    )

    print(
        "Power proposal:",
        proposed_power,
        "->",
        final_power,
    )

    print(
        "Resource proposal:",
        proposed_allocation,
    )

    if changed:
        print(
            "Final allocation:",
            final_allocation,
        )

    # --------------------------------------------------------
    # 7. Selected action becomes next step's current action.
    # --------------------------------------------------------

    current_power = dict(
        final_power
    )

    current_allocation = dict(
        final_allocation
    )


# ------------------------------------------------------------
# SUMMARY
# ------------------------------------------------------------

average_throughput = (
    sum(throughputs)
    / len(throughputs)
)

average_power = (
    sum(power_costs)
    / len(power_costs)
)


print("\n========================================")
print("V2 DYNAMIC RUN SUMMARY")
print("========================================")

print(
    f"Steps: {STEPS}"
)

print(
    f"Average throughput: "
    f"{average_throughput:.4f}"
)

print(
    f"Average power cost: "
    f"{average_power:.4f}"
)

print(
    "Safe joint actions:",
    classification_counts[
        "safe_joint"
    ],
)

print(
    "Individual proposal issues:",
    classification_counts[
        "individual_proposal_issue"
    ],
)

print(
    "Indirect conflicts:",
    classification_counts[
        "indirect_conflict"
    ],
)

print(
    "Joint proposals changed:",
    actions_changed,
)


# ------------------------------------------------------------
# SANITY CHECKS
# ------------------------------------------------------------

assert len(
    throughputs
) == STEPS

assert sum(
    classification_counts.values()
) == STEPS

assert all(
    throughput >= 0
    for throughput in throughputs
)


print(
    "\nV2 dynamic multi-step run completed successfully."
)