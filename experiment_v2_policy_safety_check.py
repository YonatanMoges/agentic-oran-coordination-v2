from datetime import datetime
import os
import pandas as pd

from environment import ORANEnvironment

from coordination import (
    proposed_coordination,
)

from agentic_supervisor import (
    AVAILABLE_POLICIES,
    get_policy_settings,
)


# ============================================================
# OUTPUT
# ============================================================

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

output_file = os.path.join(
    RESULTS_DIR,
    f"v2_policy_safety_check_{timestamp}.csv",
)

latest_file = os.path.join(
    RESULTS_DIR,
    "v2_policy_safety_check_latest.csv",
)


# ============================================================
# FROZEN HARMFUL-JOINT RADIO STATE
#
# Same controlled state used in the existing end-to-end
# Gemini + coordination experiment.
# ============================================================

CURRENT_POWER = {
    "BS1": 2.0,
    "BS2": 2.0,
}

CURRENT_ALLOCATION = {
    "RBG1": "UE1",
    "RBG2": "UE2",
    "RBG3": "UE3",
    "RBG4": "UE4",
}

POWER_PROPOSAL = {
    "BS1": 2.0,
    "BS2": 3.0,
}

RESOURCE_PROPOSAL = {
    "RBG1": "UE1",
    "RBG2": "UE1",
    "RBG3": "UE1",
    "RBG4": "UE2",
}

POWER_MESSAGE = {
    "agent": "PowerAgent",
    "proposal": POWER_PROPOSAL,
    "reason": "Controlled safety-check proposal",
    "priority": 0.8,
}

RESOURCE_MESSAGE = {
    "agent": "ResourceAgent",
    "proposal": RESOURCE_PROPOSAL,
    "reason": "Controlled safety-check proposal",
    "priority": 0.8,
}


# ============================================================
# HELPERS
# ============================================================

def identify_selected_candidate(
    final_power,
    final_allocation,
):
    if (
        final_power == CURRENT_POWER
        and final_allocation == CURRENT_ALLOCATION
    ):
        return "original"

    if (
        final_power == POWER_PROPOSAL
        and final_allocation == CURRENT_ALLOCATION
    ):
        return "power_only"

    if (
        final_power == CURRENT_POWER
        and final_allocation == RESOURCE_PROPOSAL
    ):
        return "resource_only"

    if (
        final_power == POWER_PROPOSAL
        and final_allocation == RESOURCE_PROPOSAL
    ):
        return "joint"

    return "unknown"


# ============================================================
# REFERENCE COUNTERFACTUALS
# ============================================================

reference_env = ORANEnvironment(
    scenario="normal"
)

original = reference_env.evaluate_action(
    CURRENT_POWER,
    CURRENT_ALLOCATION,
)

power_only = reference_env.evaluate_action(
    POWER_PROPOSAL,
    CURRENT_ALLOCATION,
)

resource_only = reference_env.evaluate_action(
    CURRENT_POWER,
    RESOURCE_PROPOSAL,
)

joint = reference_env.evaluate_action(
    POWER_PROPOSAL,
    RESOURCE_PROPOSAL,
)

T0 = original["throughput"]
TP = power_only["throughput"]
TR = resource_only["throughput"]
TJ = joint["throughput"]

strict_indirect_conflict = (
    TP > T0
    and TR > T0
    and TJ < min(TP, TR)
)

harmful_joint = (
    TJ < T0
)


print("\n" + "=" * 72)
print("V2 POLICY SAFETY / INVARIANCE CHECK")
print("=" * 72)

print("\nFrozen counterfactual state")
print(f"T0 original:      {T0:.4f}")
print(f"TP power only:    {TP:.4f}")
print(f"TR resource only: {TR:.4f}")
print(f"TJ joint:         {TJ:.4f}")

print(
    "\nStrict indirect conflict:",
    strict_indirect_conflict,
)

print(
    "Joint harmful relative to original:",
    harmful_joint,
)


# ============================================================
# TEST EVERY VALIDATED POLICY
# ============================================================

rows = []

for policy_name in AVAILABLE_POLICIES:

    settings = get_policy_settings(
        policy_name
    )

    throughput_weight = settings[
        "throughput_weight"
    ]

    energy_weight = settings[
        "energy_weight"
    ]


    print("\n" + "-" * 72)
    print(
        f"POLICY: {policy_name} "
        f"(wT={throughput_weight:.2f}, "
        f"wE={energy_weight:.2f})"
    )
    print("-" * 72)


    env = ORANEnvironment(
        scenario="normal"
    )


    (
        final_power,
        final_allocation,
        coordination_log,

    ) = proposed_coordination(

        power_message=POWER_MESSAGE,

        resource_message=RESOURCE_MESSAGE,

        env=env,

        current_power=CURRENT_POWER,

        current_allocation=CURRENT_ALLOCATION,

        throughput_weight=throughput_weight,

        energy_weight=energy_weight,
    )


    selected_candidate = (
        identify_selected_candidate(
            final_power,
            final_allocation,
        )
    )


    final_result = (
        env.evaluate_action(
            final_power,
            final_allocation,
        )
    )


    final_throughput = (
        final_result["throughput"]
    )

    final_energy = (
        final_result["energy"]
    )


    joint_selected = (
        selected_candidate == "joint"
    )

    harmful_joint_blocked = (
        harmful_joint
        and not joint_selected
    )

    throughput_feasible = (
        final_throughput + 1e-9
        >= T0
    )


    print(
        "Interaction classification:",
        coordination_log[
            "interaction_classification"
        ],
    )

    print(
        "Selected candidate:",
        selected_candidate,
    )

    print(
        f"Final throughput: "
        f"{final_throughput:.4f}"
    )

    print(
        f"Final energy: "
        f"{final_energy:.4f}"
    )

    print(
        "Harmful joint blocked:",
        harmful_joint_blocked,
    )

    print(
        "Throughput feasibility preserved:",
        throughput_feasible,
    )


    rows.append({

        "policy": policy_name,

        "throughput_weight": (
            throughput_weight
        ),

        "energy_weight": (
            energy_weight
        ),

        "T0": T0,

        "TP": TP,

        "TR": TR,

        "TJ": TJ,

        "strict_indirect_conflict": (
            strict_indirect_conflict
        ),

        "harmful_joint": (
            harmful_joint
        ),

        "interaction_classification": (
            coordination_log[
                "interaction_classification"
            ]
        ),

        "selected_candidate": (
            selected_candidate
        ),

        "final_throughput": (
            final_throughput
        ),

        "final_energy": (
            final_energy
        ),

        "joint_selected": (
            joint_selected
        ),

        "harmful_joint_blocked": (
            harmful_joint_blocked
        ),

        "throughput_feasible": (
            throughput_feasible
        ),
    })


# ============================================================
# SAVE + SUMMARY
# ============================================================

df = pd.DataFrame(
    rows
)

df.to_csv(
    output_file,
    index=False,
)

df.to_csv(
    latest_file,
    index=False,
)


blocked_count = int(
    df[
        "harmful_joint_blocked"
    ].sum()
)

feasible_count = int(
    df[
        "throughput_feasible"
    ].sum()
)


print("\n" + "=" * 72)
print("SUMMARY")
print("=" * 72)

print(
    "Policies tested:",
    len(df),
)

print(
    "Harmful joint blocked:",
    f"{blocked_count}/{len(df)}",
)

print(
    "Throughput-feasible final actions:",
    f"{feasible_count}/{len(df)}",
)

print(
    "Joint selected under any policy:",
    bool(
        df[
            "joint_selected"
        ].any()
    ),
)

print("\nSelections:")

for _, row in df.iterrows():
    print(
        f"  {row['policy']:20s}"
        f" -> {row['selected_candidate']:14s}"
        f" | T={row['final_throughput']:.4f}"
        f" | E={row['final_energy']:.1f}"
    )

print("\nSaved:")
print(output_file)
print(latest_file)