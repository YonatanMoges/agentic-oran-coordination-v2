# experiment_v2_controlled.py
#
# V2 controlled coordination experiment.
#
# Compares:
#
#   Baseline:
#       independently generated proposals are executed jointly
#       without interaction checking.
#
#   Proposed:
#       proposals are evaluated before execution and harmful
#       interactions are resolved by the Coordination Engine.
#
# Three controlled interaction types are evaluated:
#
#   1. Safe joint action
#   2. Individual proposal issue
#   3. Indirect conflict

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


CASES = {
    "safe_joint": {
        "power": {
            "BS1": 3.0,
            "BS2": 2.0,
        },
        "allocation": {
            "RBG1": "UE1",
            "RBG2": "UE1",
            "RBG3": "UE1",
            "RBG4": "UE3",
        },
    },

    "individual_proposal_issue": {
        "power": {
            "BS1": 1.0,
            "BS2": 2.0,
        },
        "allocation": {
            "RBG1": "UE1",
            "RBG2": "UE1",
            "RBG3": "UE1",
            "RBG4": "UE3",
        },
    },

    "indirect_conflict": {
        "power": {
            "BS1": 2.0,
            "BS2": 3.0,
        },
        "allocation": {
            "RBG1": "UE1",
            "RBG2": "UE1",
            "RBG3": "UE1",
            "RBG4": "UE3",
        },
    },
}


print("\n==============================================")
print("V2 CONTROLLED BASELINE VS PROPOSED EXPERIMENT")
print("==============================================")


for case_name, case in CASES.items():

    print(
        f"\n\n{'=' * 50}\n"
        f"CASE: {case_name.upper()}\n"
        f"{'=' * 50}"
    )

    # --------------------------------------------------------
    # Independent proposals
    # --------------------------------------------------------

    power_message = {
        "agent": "PowerAgent",
        "proposal": case["power"],
        "reason": "Controlled experimental proposal",
        "priority": 0.8,
    }

    resource_message = {
        "agent": "ResourceAgent",
        "proposal": case["allocation"],
        "reason": "Controlled experimental proposal",
        "priority": 0.8,
    }

    # --------------------------------------------------------
    # BASELINE
    #
    # No coordination:
    # simply execute both proposals together.
    # --------------------------------------------------------

    baseline_env = ORANEnvironment(
        scenario="normal"
    )

    baseline_result = (
        baseline_env.evaluate_action(
            case["power"],
            case["allocation"],
        )
    )

    # --------------------------------------------------------
    # PROPOSED
    #
    # Evaluate interaction before execution.
    # --------------------------------------------------------

    proposed_env = ORANEnvironment(
        scenario="normal"
    )

    (
        final_power,
        final_allocation,
        log,
    ) = proposed_coordination(
        power_message=power_message,
        resource_message=resource_message,
        env=proposed_env,
        current_power=CURRENT_POWER,
        current_allocation=CURRENT_ALLOCATION,
    )

    proposed_result = (
        proposed_env.evaluate_action(
            final_power,
            final_allocation,
        )
    )

    # --------------------------------------------------------
    # ORIGINAL STATE
    # --------------------------------------------------------

    original_result = (
        proposed_env.evaluate_action(
            CURRENT_POWER,
            CURRENT_ALLOCATION,
        )
    )

    # --------------------------------------------------------
    # DIFFERENCE
    # --------------------------------------------------------

    baseline_t = baseline_result[
        "throughput"
    ]

    proposed_t = proposed_result[
        "throughput"
    ]

    improvement = (
        proposed_t - baseline_t
    )

    if baseline_t > 0:
        improvement_percent = (
            improvement
            / baseline_t
            * 100.0
        )
    else:
        improvement_percent = 0.0

    # --------------------------------------------------------
    # OUTPUT
    # --------------------------------------------------------

    print("\nRESULT SUMMARY")

    print(
        f"Original throughput: "
        f"{original_result['throughput']:.4f}"
    )

    print(
        f"Baseline throughput: "
        f"{baseline_t:.4f}"
    )

    print(
        f"Proposed throughput: "
        f"{proposed_t:.4f}"
    )

    print(
        f"Baseline power cost: "
        f"{baseline_result['energy']:.4f}"
    )

    print(
        f"Proposed power cost: "
        f"{proposed_result['energy']:.4f}"
    )

    print(
        "Classification:",
        log["interaction_classification"],
    )

    print(
        "Selected power:",
        final_power,
    )

    print(
        "Selected allocation:",
        final_allocation,
    )

    print(
        f"Throughput difference: "
        f"{improvement:+.4f}"
    )

    print(
        f"Relative difference: "
        f"{improvement_percent:+.2f}%"
    )


print(
    "\n=============================================="
)

print(
    "Controlled V2 experiment completed."
)