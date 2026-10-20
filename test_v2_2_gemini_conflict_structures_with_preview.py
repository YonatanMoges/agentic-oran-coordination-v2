# test_v2_2_gemini_conflict_structures_with_preview.py
#
# Repeat the five naturally discovered conflict cases,
# but now provide Gemini with deterministic previews of
# every bounded mitigation strategy.
#
# This is directly comparable with the previous test:
#
#     without preview
#         vs
#     with preview
#
# Operator priority remains balanced.
# Throughput trend remains stable.


import json
import time

from environment import ORANEnvironment

from coordination import (
    evaluate_interaction,
    classify_interaction,
)

from mitigation_context import (
    build_mitigation_context,
)

from mitigation_preview import (
    build_strategy_preview,
)

from mitigation_llm_supervisor import (
    select_mitigation_with_llm,
)

from coordination_v2_2 import (
    coordinate_with_mitigation,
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


results = []


print()
print("========================================")
print("GEMINI TEST WITH STRATEGY PREVIEW")
print("========================================")


for index, reference_label in enumerate(
    ARCHETYPE_ORDER,
    start=1,
):

    record = (
        discovered[
            reference_label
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
            current_power=current_power,
            current_allocation=current_allocation,
            power_proposal=power_proposal,
            resource_proposal=resource_proposal,
        )
    )


    if (
        classify_interaction(
            interaction
        )
        != "indirect_conflict"
    ):

        raise RuntimeError(
            "Restored case is not an indirect conflict."
        )


    t0 = (
        interaction[
            "original"
        ][
            "throughput"
        ]
    )


    # ========================================================
    # DETERMINISTIC PREVIEW
    # ========================================================

    preview = (
        build_strategy_preview(
            env=env,
            current_power=current_power,
            power_proposal=power_proposal,
            current_allocation=current_allocation,
            resource_proposal=resource_proposal,
            baseline_throughput=t0,
        )
    )


    # ========================================================
    # GEMINI CONTEXT
    # ========================================================

    context = (
        build_mitigation_context(
            interaction_results=interaction,
            current_power=current_power,
            power_proposal=power_proposal,
            current_allocation=current_allocation,
            resource_proposal=resource_proposal,
            operator_priority="balanced",
            throughput_trend="stable",
        )
    )


    # Extra context is allowed by the existing validator.
    context[
        "strategy_preview"
    ] = preview


    # ========================================================
    # GEMINI DECISION
    # ========================================================

    (
        decision,
        metadata,

    ) = select_mitigation_with_llm(
        context
    )


    expected_strategy = (
        REFERENCE_TO_STRATEGY[
            reference_label
        ]
    )


    strategy_match = (
        decision[
            "selected_strategy"
        ]
        == expected_strategy
    )


    print()
    print("========================================")

    print(
        f"CASE {index}/"
        f"{len(ARCHETYPE_ORDER)}"
    )

    print(
        "Reference:",
        expected_strategy,
    )

    print("========================================")

    print(
        "Gemini policy:",
        decision[
            "selected_policy"
        ],
    )

    print(
        "Gemini strategy:",
        decision[
            "selected_strategy"
        ],
    )

    print(
        "Reference match:",
        strategy_match,
    )

    print(
        "Confidence:",
        decision[
            "confidence"
        ],
    )

    print(
        "Reason:",
        decision[
            "reason"
        ],
    )


    # ========================================================
    # FINAL DETERMINISTIC EXECUTION
    # ========================================================

    power_message = {
        "agent": "PowerAgent",
        "proposal": power_proposal,
    }


    resource_message = {
        "agent": "ResourceAgent",
        "proposal": resource_proposal,
    }


    (
        final_power,
        final_allocation,
        log,

    ) = coordinate_with_mitigation(

        supervisory_decision=decision,

        power_message=power_message,

        resource_message=resource_message,

        env=env,

        current_power=current_power,

        current_allocation=current_allocation,
    )


    if (
        log[
            "coordination_type"
        ]
        == "agentic_mitigation"
    ):

        final_candidate = (
            log[
                "final_candidate"
            ]
        )

        final_throughput = (
            log[
                "final_throughput"
            ]
        )

        final_energy = (
            log[
                "final_energy"
            ]
        )

        feasible = (
            log[
                "throughput_feasible"
            ]
        )

    else:

        result = env.evaluate_action(
            final_power,
            final_allocation,
        )

        final_candidate = (
            "deterministic_fallback"
        )

        final_throughput = (
            result[
                "throughput"
            ]
        )

        final_energy = (
            result[
                "energy"
            ]
        )

        feasible = (
            final_throughput
            >= t0
        )


    print(
        "Executed candidate:",
        final_candidate,
    )

    print(
        "Final throughput:",
        round(
            final_throughput,
            4,
        ),
    )

    print(
        "Final energy:",
        round(
            final_energy,
            4,
        ),
    )

    print(
        "Feasible:",
        feasible,
    )


    if not feasible:

        raise RuntimeError(
            "Safety violation."
        )


    results.append({

        "reference": (
            expected_strategy
        ),

        "gemini": (
            decision[
                "selected_strategy"
            ]
        ),

        "match": (
            strategy_match
        ),

        "policy": (
            decision[
                "selected_policy"
            ]
        ),

        "candidate": (
            final_candidate
        ),

        "throughput": (
            final_throughput
        ),

        "energy": (
            final_energy
        ),

        "fallback": (
            decision[
                "used_fallback"
            ]
        ),

        "latency": (
            metadata[
                "latency_seconds"
            ]
        ),
    })


    time.sleep(
        1.0
    )


# ============================================================
# SUMMARY
# ============================================================

print()
print("========================================")
print("PREVIEW-AWARE SUMMARY")
print("========================================")


for row in results:

    print(
        f"{row['reference']:18} -> "
        f"{row['gemini']:18} | "
        f"match={row['match']} | "
        f"final={row['candidate']:20} | "
        f"T={row['throughput']:.4f} | "
        f"E={row['energy']:.4f}"
    )


matches = sum(
    row[
        "match"
    ]
    for row in results
)


print()
print(
    "Reference matches:",
    matches,
    "/",
    len(
        results
    ),
)

print(
    "Fallbacks:",
    sum(
        row[
            "fallback"
        ]
        for row in results
    ),
)

print(
    "Safety violations: 0"
)

print()
print("========================================")
print("TEST COMPLETE")
print("========================================")