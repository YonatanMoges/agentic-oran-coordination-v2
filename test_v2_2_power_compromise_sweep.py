# test_v2_2_power_compromise_sweep.py
#
# V2.2 bounded Power compromise sweep.
#
# Purpose:
#
#   Starting from the validated strict indirect conflict,
#   test different amounts of the Power Agent's original
#   requested change while keeping the Resource Agent's
#   first-round proposal.
#
# We want to determine whether any bounded Power compromise:
#
#   1. remains feasible:
#          T >= T0
#
#   2. improves over Resource-only.
#
# This does not modify coordination.py.


from environment import ORANEnvironment

from negotiation import (
    generate_power_counterproposals,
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
# REFERENCE RESULTS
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


T0 = original[
    "throughput"
]

TR = resource_only[
    "throughput"
]


print(
    "\n"
    + "=" * 86
)

print(
    "V2.2 POWER COMPROMISE SWEEP"
)

print(
    "=" * 86
)


print(
    "\nREFERENCE RESULTS"
)

print(
    f"Original       "
    f"T={original['throughput']:.4f} "
    f"E={original['energy']:.4f}"
)

print(
    f"Power only     "
    f"T={power_only['throughput']:.4f} "
    f"E={power_only['energy']:.4f}"
)

print(
    f"Resource only  "
    f"T={resource_only['throughput']:.4f} "
    f"E={resource_only['energy']:.4f}"
)

print(
    f"Joint          "
    f"T={joint['throughput']:.4f} "
    f"E={joint['energy']:.4f}"
)


# ============================================================
# SWEEP
# ============================================================

fractions = [
    0.10,
    0.20,
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
    0.90,
]


results = []


print(
    "\n"
    + "-" * 86
)

print(
    "COMPROMISE RESULTS"
)

print(
    "-" * 86
)


print(
    f"{'Fraction':<12}"
    f"{'BS2 Power':<14}"
    f"{'Throughput':<14}"
    f"{'Energy':<10}"
    f"{'Feasible':<12}"
    f"{'vs Resource':<14}"
)


for fraction in fractions:

    candidates = (
        generate_power_counterproposals(
            current_power=(
                CURRENT_POWER
            ),
            power_proposal=(
                POWER_PROPOSAL
            ),
            compromise_fraction=(
                fraction
            ),
        )
    )


    if not candidates:
        continue


    revised_power = (
        candidates[
            0
        ][
            "proposal"
        ]
    )


    result = env.evaluate_action(
        revised_power,
        RESOURCE_PROPOSAL,
    )


    throughput = (
        result[
            "throughput"
        ]
    )


    feasible = (
        throughput
        + 1e-9
        >= T0
    )


    improvement_vs_resource = (
        throughput
        - TR
    )


    results.append({
        "fraction": fraction,
        "power": revised_power,
        "throughput": throughput,
        "energy": (
            result[
                "energy"
            ]
        ),
        "feasible": feasible,
        "improvement_vs_resource": (
            improvement_vs_resource
        ),
    })


    print(
        f"{fraction:<12.2f}"
        f"{revised_power['BS2']:<14.2f}"
        f"{throughput:<14.4f}"
        f"{result['energy']:<10.4f}"
        f"{str(feasible):<12}"
        f"{improvement_vs_resource:<+14.4f}"
    )


# ============================================================
# SUMMARY
# ============================================================

feasible_results = [
    item
    for item in results
    if item[
        "feasible"
    ]
]


better_than_resource = [
    item
    for item in feasible_results
    if (
        item[
            "throughput"
        ]
        >
        TR + 1e-9
    )
]


print(
    "\n"
    + "=" * 86
)

print(
    "SUMMARY"
)

print(
    "=" * 86
)


print(
    "Compromise levels tested:",
    len(
        results
    ),
)


print(
    "Feasible compromises:",
    len(
        feasible_results
    ),
)


print(
    "Feasible compromises better "
    "than Resource-only:",
    len(
        better_than_resource
    ),
)


if feasible_results:

    best_feasible = max(
        feasible_results,
        key=lambda item: (
            item[
                "throughput"
            ]
        ),
    )


    print(
        "\nBest feasible compromise:"
    )

    print(
        "Fraction:",
        best_feasible[
            "fraction"
        ],
    )

    print(
        "Power:",
        best_feasible[
            "power"
        ],
    )

    print(
        "Throughput:",
        best_feasible[
            "throughput"
        ],
    )

    print(
        "Energy:",
        best_feasible[
            "energy"
        ],
    )

    print(
        "Difference vs Resource-only:",
        round(
            best_feasible[
                "improvement_vs_resource"
            ],
            4,
        ),
    )


if not better_than_resource:

    print(
        "\nNo tested intermediate Power "
        "compromise outperformed the "
        "Resource-only resolution."
    )

    print(
        "In this conflict, full Power "
        "concession remains the stronger "
        "resolution."
    )