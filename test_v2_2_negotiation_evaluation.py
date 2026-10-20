# test_v2_2_negotiation_evaluation.py
#
# V2.2 conflict-triggered negotiation evaluation.
#
# This test uses the previously validated strict
# indirect-conflict state.
#
# Flow:
#
#   1. Evaluate original four candidates.
#   2. Confirm indirect conflict.
#   3. Only then generate second-round proposals.
#   4. Evaluate those proposals in the actual radio model.
#
# coordination.py remains unchanged.


from environment import ORANEnvironment

from negotiation import (
    generate_second_round,
)


# ============================================================
# VALIDATED STRICT-CONFLICT STATE
# ============================================================

CURRENT_POWER = {
    "BS1": 2.0,
    "BS2": 2.0,
}


POWER_PROPOSAL = {
    "BS1": 2.0,
    "BS2": 3.0,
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
    "RBG4": "UE2",
}


# ============================================================
# ENVIRONMENT
# ============================================================

env = ORANEnvironment(
    scenario="normal"
)


# ============================================================
# FIRST-ROUND COUNTERFACTUALS
# ============================================================

original = env.evaluate_action(
    CURRENT_POWER,
    CURRENT_ALLOCATION,
)

power_only = env.evaluate_action(
    POWER_PROPOSAL,
    CURRENT_ALLOCATION,
)

resource_only = env.evaluate_action(
    CURRENT_POWER,
    RESOURCE_PROPOSAL,
)

joint = env.evaluate_action(
    POWER_PROPOSAL,
    RESOURCE_PROPOSAL,
)


interaction_results = {
    "original": original,
    "power_only": power_only,
    "resource_only": resource_only,
    "joint": joint,
}


T0 = original[
    "throughput"
]

TP = power_only[
    "throughput"
]

TR = resource_only[
    "throughput"
]

TJ = joint[
    "throughput"
]


print(
    "\n"
    + "=" * 80
)

print(
    "V2.2 CONFLICT-TRIGGERED NEGOTIATION TEST"
)

print(
    "=" * 80
)


print(
    "\nFIRST-ROUND CANDIDATES"
)

print(
    f"Original       "
    f"T={T0:.4f} "
    f"E={original['energy']:.4f}"
)

print(
    f"Power only     "
    f"T={TP:.4f} "
    f"E={power_only['energy']:.4f}"
)

print(
    f"Resource only  "
    f"T={TR:.4f} "
    f"E={resource_only['energy']:.4f}"
)

print(
    f"Joint          "
    f"T={TJ:.4f} "
    f"E={joint['energy']:.4f}"
)


strict_conflict = (
    TP > T0
    and TR > T0
    and TJ < min(
        TP,
        TR,
    )
)


print(
    "\nStrict indirect conflict:",
    strict_conflict,
)


# ============================================================
# SECOND ROUND
# ============================================================

second_round = (
    generate_second_round(
        interaction_results=(
            interaction_results
        ),
        current_power=(
            CURRENT_POWER
        ),
        power_proposal=(
            POWER_PROPOSAL
        ),
        current_allocation=(
            CURRENT_ALLOCATION
        ),
        resource_proposal=(
            RESOURCE_PROPOSAL
        ),
    )
)


print(
    "Negotiation triggered:",
    second_round[
        "negotiation_triggered"
    ],
)

print(
    "Reason:",
    second_round[
        "reason"
    ],
)


if not second_round[
    "negotiation_triggered"
]:

    print(
        "\nNo second-round "
        "candidates generated."
    )

    raise SystemExit


# ============================================================
# EVALUATE POWER COUNTERPROPOSALS
# ============================================================

negotiated_candidates = []


print(
    "\n"
    + "-" * 80
)

print(
    "POWER COUNTERPROPOSALS"
)

print(
    "-" * 80
)


for index, item in enumerate(
    second_round[
        "power_counterproposals"
    ],
    start=1,
):

    revised_power = (
        item[
            "proposal"
        ]
    )


    # --------------------------------------------------------
    # Revised Power with current Resource configuration
    # --------------------------------------------------------

    result_alone = (
        env.evaluate_action(
            revised_power,
            CURRENT_ALLOCATION,
        )
    )

    name_alone = (
        f"power_revision_{index}_only"
    )

    negotiated_candidates.append({
        "name": name_alone,
        "power": revised_power,
        "allocation": (
            CURRENT_ALLOCATION
        ),
        "result": result_alone,
    })


    print(
        f"{name_alone:32s}"
        f"T={result_alone['throughput']:.4f} "
        f"E={result_alone['energy']:.4f}"
    )


    # --------------------------------------------------------
    # Revised Power with original Resource proposal
    # --------------------------------------------------------

    result_with_resource = (
        env.evaluate_action(
            revised_power,
            RESOURCE_PROPOSAL,
        )
    )

    name_with_resource = (
        f"power_revision_{index}_with_resource"
    )

    negotiated_candidates.append({
        "name": (
            name_with_resource
        ),
        "power": revised_power,
        "allocation": (
            RESOURCE_PROPOSAL
        ),
        "result": (
            result_with_resource
        ),
    })


    print(
        f"{name_with_resource:32s}"
        f"T="
        f"{result_with_resource['throughput']:.4f} "
        f"E="
        f"{result_with_resource['energy']:.4f}"
    )


# ============================================================
# EVALUATE RESOURCE COUNTERPROPOSALS
# ============================================================

print(
    "\n"
    + "-" * 80
)

print(
    "RESOURCE COUNTERPROPOSALS"
)

print(
    "-" * 80
)


for index, item in enumerate(
    second_round[
        "resource_counterproposals"
    ],
    start=1,
):

    revised_allocation = (
        item[
            "proposal"
        ]
    )


    # --------------------------------------------------------
    # Revised Resource with current Power
    # --------------------------------------------------------

    result_alone = (
        env.evaluate_action(
            CURRENT_POWER,
            revised_allocation,
        )
    )

    name_alone = (
        f"resource_revision_{index}_only"
    )

    negotiated_candidates.append({
        "name": name_alone,
        "power": (
            CURRENT_POWER
        ),
        "allocation": (
            revised_allocation
        ),
        "result": (
            result_alone
        ),
    })


    print(
        f"{name_alone:32s}"
        f"T={result_alone['throughput']:.4f} "
        f"E={result_alone['energy']:.4f}"
    )


    # --------------------------------------------------------
    # Revised Resource with original Power proposal
    # --------------------------------------------------------

    result_with_power = (
        env.evaluate_action(
            POWER_PROPOSAL,
            revised_allocation,
        )
    )

    name_with_power = (
        f"resource_revision_{index}_with_power"
    )

    negotiated_candidates.append({
        "name": (
            name_with_power
        ),
        "power": (
            POWER_PROPOSAL
        ),
        "allocation": (
            revised_allocation
        ),
        "result": (
            result_with_power
        ),
    })


    print(
        f"{name_with_power:32s}"
        f"T="
        f"{result_with_power['throughput']:.4f} "
        f"E="
        f"{result_with_power['energy']:.4f}"
    )


# ============================================================
# REVISED POWER + REVISED RESOURCE
# ============================================================

print(
    "\n"
    + "-" * 80
)

print(
    "REVISED JOINT COUNTERPROPOSALS"
)

print(
    "-" * 80
)


for power_index, power_item in enumerate(
    second_round[
        "power_counterproposals"
    ],
    start=1,
):

    for resource_index, resource_item in enumerate(
        second_round[
            "resource_counterproposals"
        ],
        start=1,
    ):

        revised_power = (
            power_item[
                "proposal"
            ]
        )

        revised_allocation = (
            resource_item[
                "proposal"
            ]
        )


        result = (
            env.evaluate_action(
                revised_power,
                revised_allocation,
            )
        )


        name = (
            f"revised_joint_"
            f"P{power_index}_"
            f"R{resource_index}"
        )


        negotiated_candidates.append({
            "name": name,
            "power": (
                revised_power
            ),
            "allocation": (
                revised_allocation
            ),
            "result": result,
        })


        print(
            f"{name:32s}"
            f"T={result['throughput']:.4f} "
            f"E={result['energy']:.4f}"
        )


# ============================================================
# FEASIBILITY
# ============================================================

print(
    "\n"
    + "=" * 80
)

print(
    "NEGOTIATED CANDIDATE FEASIBILITY"
)

print(
    "=" * 80
)


feasible_candidates = []


for item in negotiated_candidates:

    throughput = (
        item[
            "result"
        ][
            "throughput"
        ]
    )


    feasible = (
        throughput
        + 1e-9
        >= T0
    )


    if feasible:

        feasible_candidates.append(
            item
        )


    print(
        f"{item['name']:32s}"
        f"T={throughput:.4f} "
        f"E="
        f"{item['result']['energy']:.4f} "
        f"Feasible={feasible}"
    )


# ============================================================
# SUMMARY
# ============================================================

print(
    "\n"
    + "=" * 80
)

print(
    "SUMMARY"
)

print(
    "=" * 80
)


print(
    "Negotiation triggered:",
    second_round[
        "negotiation_triggered"
    ],
)

print(
    "Negotiated candidates:",
    len(
        negotiated_candidates
    ),
)

print(
    "Feasible negotiated candidates:",
    len(
        feasible_candidates
    ),
)


if feasible_candidates:

    best = max(
        feasible_candidates,
        key=lambda item: (
            item[
                "result"
            ][
                "throughput"
            ]
        ),
    )


    print(
        "\nBest negotiated candidate "
        "by throughput:"
    )

    print(
        "Name:",
        best[
            "name"
        ],
    )

    print(
        "Throughput:",
        best[
            "result"
        ][
            "throughput"
        ],
    )

    print(
        "Energy:",
        best[
            "result"
        ][
            "energy"
        ],
    )

    print(
        "Power:",
        best[
            "power"
        ],
    )

    print(
        "Allocation:",
        best[
            "allocation"
        ],
    )