# test_v2_2_strategy_preview.py
#
# Validate deterministic strategy previews on the five
# naturally discovered conflict structures.
#
# No Gemini calls are made.


import json

from environment import ORANEnvironment

from coordination import (
    evaluate_interaction,
)

from mitigation_preview import (
    build_strategy_preview,
)


INPUT_FILE = (
    "results/"
    "v2_2_conflict_structures.json"
)


ARCHETYPE_ORDER = [
    "power_only",
    "resource_only",
    "moderate_power",
    "moderate_resource",
    "revise_both",
]


REFERENCE_TO_STRATEGY = {
    "power_only": "prefer_power",
    "resource_only": "prefer_resource",
    "moderate_power": "moderate_power",
    "moderate_resource": "moderate_resource",
    "revise_both": "revise_both",
}


with open(
    INPUT_FILE,
    "r",
) as file:

    discovered = json.load(
        file
    )


for reference_strategy in (
    ARCHETYPE_ORDER
):

    record = (
        discovered[
            reference_strategy
        ]
    )


    env = ORANEnvironment(
        scenario="normal"
    )


    env.channel_gains = (
        record[
            "channel_gains"
        ]
    )


    env.noise_power = float(
        record[
            "noise_power"
        ]
    )


    env.users = (
        record[
            "users"
        ]
    )


    current_power = (
        record[
            "current_power"
        ]
    )


    power_proposal = (
        record[
            "power_proposal"
        ]
    )


    current_allocation = (
        record[
            "current_allocation"
        ]
    )


    resource_proposal = (
        record[
            "resource_proposal"
        ]
    )


    interaction = (
        evaluate_interaction(
            env=env,
            current_power=(
                current_power
            ),
            current_allocation=(
                current_allocation
            ),
            power_proposal=(
                power_proposal
            ),
            resource_proposal=(
                resource_proposal
            ),
        )
    )


    t0 = (
        interaction[
            "original"
        ][
            "throughput"
        ]
    )


    preview = (
        build_strategy_preview(
            env=env,
            current_power=(
                current_power
            ),
            power_proposal=(
                power_proposal
            ),
            current_allocation=(
                current_allocation
            ),
            resource_proposal=(
                resource_proposal
            ),
            baseline_throughput=(
                t0
            ),
        )
    )


    print()
    print("========================================")

    print(
        "REFERENCE STRUCTURE:",
        reference_strategy,
    )

    print("========================================")


    for strategy_name, info in (
        preview[
            "strategies"
        ].items()
    ):

        balanced = (
            info[
                "best_by_policy"
            ][
                "balanced"
            ]
        )


        if balanced is None:

            print(
                f"{strategy_name:18} | "
                f"feasible="
                f"{info['feasible_candidate_count']:3d}/"
                f"{info['candidate_count']:3d} | "
                "balanced_best="
                "NO FEASIBLE NATIVE CANDIDATE"
            )

        else:

            print(
                f"{strategy_name:18} | "
                f"feasible="
                f"{info['feasible_candidate_count']:3d}/"
                f"{info['candidate_count']:3d} | "
                f"balanced_best="
                f"{balanced['candidate_name']:20} | "
                f"T={balanced['throughput']:.4f} | "
                f"E={balanced['energy']:.4f} | "
                f"U={balanced['utility']:.6f}"
            )


    strategy_name = (
        REFERENCE_TO_STRATEGY[
            reference_strategy
        ]
    )


    reference_preview = (
        preview[
            "strategies"
        ][
            strategy_name
        ][
            "best_by_policy"
        ][
            "balanced"
        ]
    )


    print()

    print(
        "Reference family:",
        strategy_name,
    )


    if reference_preview is None:

        print(
            "Reference family has no "
            "feasible native candidate."
        )

    else:

        print(
            "Reference family balanced outcome:",
            reference_preview[
                "candidate_name"
            ],
        )

        print(
            "T=",
            round(
                reference_preview[
                    "throughput"
                ],
                4,
            ),
            "E=",
            round(
                reference_preview[
                    "energy"
                ],
                4,
            ),
            "U=",
            round(
                reference_preview[
                    "utility"
                ],
                6,
            ),
        )


print()
print("========================================")
print("STRATEGY PREVIEW TEST COMPLETE")
print("========================================")