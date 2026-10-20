# test_v2_2_gemini_conflict_structures.py
#
# Gemini conflict-structure sensitivity validation.
#
# Five naturally discovered indirect-conflict states are
# loaded from:
#
#   results/v2_2_conflict_structures.json
#
# These states were discovered WITHOUT Gemini by searching
# randomized agent-driven O-RAN conditions.
#
# The deterministic balanced-policy reference winner belongs
# to one of:
#
#   power_only
#   resource_only
#   moderate_power
#   moderate_resource
#   revise_both
#
# In this experiment:
#
#   operator priority = balanced
#   throughput trend  = stable
#
# Therefore the supervisory context is held fixed while the
# underlying radio conflict structure changes.
#
# Purpose:
#
#   Determine whether Gemini's mitigation-strategy decision
#   responds to the structure of the conflict itself.
#
# IMPORTANT:
#
#   The deterministic reference strategy is NOT ground truth.
#   It is a transparent same-state reference obtained by
#   evaluating the complete bounded candidate universe.


import csv
import json
import os
import time

from environment import ORANEnvironment

from coordination import (
    evaluate_interaction,
    classify_interaction,
)

from mitigation_context import (
    build_mitigation_context,
)

from mitigation_llm_supervisor import (
    select_mitigation_with_llm,
)

from coordination_v2_2 import (
    coordinate_with_mitigation,
)


# ============================================================
# INPUT / OUTPUT
# ============================================================

INPUT_FILE = (
    "results/"
    "v2_2_conflict_structures.json"
)


OUTPUT_FILE = (
    "results/"
    "v2_2_gemini_conflict_structure_test.csv"
)


# ============================================================
# TEST ORDER
# ============================================================

ARCHETYPE_ORDER = [
    "power_only",
    "resource_only",
    "moderate_power",
    "moderate_resource",
    "revise_both",
]


# ============================================================
# LOAD DISCOVERED STATES
# ============================================================

if not os.path.exists(
    INPUT_FILE
):

    raise FileNotFoundError(
        f"Missing discovery file: {INPUT_FILE}"
    )


with open(
    INPUT_FILE,
    "r",
) as file:

    discovered = json.load(
        file
    )


# ============================================================
# SUMMARY STORAGE
# ============================================================

rows = []


print()
print("========================================")
print("GEMINI CONFLICT-STRUCTURE TEST")
print("========================================")

print(
    "Operator priority: balanced"
)

print(
    "Throughput trend: stable"
)

print(
    "Cases:",
    len(
        ARCHETYPE_ORDER
    ),
)


# ============================================================
# RUN EACH DISCOVERED CONFLICT
# ============================================================

for index, reference_strategy in enumerate(
    ARCHETYPE_ORDER,
    start=1,
):

    if (
        reference_strategy
        not in discovered
    ):

        print()
        print(
            "Skipping missing archetype:",
            reference_strategy,
        )

        continue


    record = (
        discovered[
            reference_strategy
        ]
    )


    # --------------------------------------------------------
    # RESTORE ENVIRONMENT
    # --------------------------------------------------------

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


    power_message = {
        "agent": "PowerAgent",
        "proposal": (
            power_proposal
        ),
    }


    resource_message = {
        "agent": "ResourceAgent",
        "proposal": (
            resource_proposal
        ),
    }


    # --------------------------------------------------------
    # RE-EVALUATE RESTORED STATE
    # --------------------------------------------------------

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


    classification = (
        classify_interaction(
            interaction
        )
    )


    if (
        classification
        != "indirect_conflict"
    ):

        raise RuntimeError(
            "Restored case "
            f"'{reference_strategy}' "
            "is no longer classified as "
            "an indirect conflict."
        )


    t0 = (
        interaction[
            "original"
        ][
            "throughput"
        ]
    )

    tp = (
        interaction[
            "power_only"
        ][
            "throughput"
        ]
    )

    tr = (
        interaction[
            "resource_only"
        ][
            "throughput"
        ]
    )

    tj = (
        interaction[
            "joint"
        ][
            "throughput"
        ]
    )


    e0 = (
        interaction[
            "original"
        ][
            "energy"
        ]
    )

    ep = (
        interaction[
            "power_only"
        ][
            "energy"
        ]
    )

    er = (
        interaction[
            "resource_only"
        ][
            "energy"
        ]
    )

    ej = (
        interaction[
            "joint"
        ][
            "energy"
        ]
    )


    print()
    print("========================================")

    print(
        f"CASE {index}/"
        f"{len(ARCHETYPE_ORDER)}"
    )

    print(
        "Reference strategy:",
        reference_strategy,
    )

    print("========================================")


    print(
        f"T0={t0:.4f}  "
        f"TP={tp:.4f}  "
        f"TR={tr:.4f}  "
        f"TJ={tj:.4f}"
    )


    print(
        f"E0={e0:.4f}  "
        f"EP={ep:.4f}  "
        f"ER={er:.4f}  "
        f"EJ={ej:.4f}"
    )


    print(
        "Reference candidate:",
        record[
            "best_candidate"
        ][
            "name"
        ],
    )


    print(
        "Reference candidate T:",
        round(
            record[
                "best_candidate"
            ][
                "throughput"
            ],
            4,
        ),
    )


    print(
        "Reference candidate E:",
        round(
            record[
                "best_candidate"
            ][
                "energy"
            ],
            4,
        ),
    )


    print(
        "Reference metadata:",
        record[
            "best_candidate"
        ][
            "metadata"
        ],
    )


    # --------------------------------------------------------
    # BUILD IDENTICAL SUPERVISORY CONTEXT TYPE
    # --------------------------------------------------------

    context = (
        build_mitigation_context(

            interaction_results=(
                interaction
            ),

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

            operator_priority=(
                "balanced"
            ),

            throughput_trend=(
                "stable"
            ),
        )
    )


    # --------------------------------------------------------
    # GEMINI
    # --------------------------------------------------------

    (
        decision,
        metadata,

    ) = select_mitigation_with_llm(
        context
    )


    selected_policy = (
        decision[
            "selected_policy"
        ]
    )


    selected_strategy = (
        decision[
            "selected_strategy"
        ]
    )


    strategy_match = (
        selected_strategy
        == reference_strategy
    )


    print()
    print(
        "Gemini policy:",
        selected_policy,
    )

    print(
        "Gemini strategy:",
        selected_strategy,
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
        "Fallback:",
        decision[
            "used_fallback"
        ],
    )

    print(
        "Reason:",
        decision[
            "reason"
        ],
    )


    # --------------------------------------------------------
    # EXECUTE GEMINI-GUIDED DECISION
    # --------------------------------------------------------

    (
        final_power,
        final_allocation,
        coordination_log,

    ) = coordinate_with_mitigation(

        supervisory_decision=(
            decision
        ),

        power_message=(
            power_message
        ),

        resource_message=(
            resource_message
        ),

        env=env,

        current_power=(
            current_power
        ),

        current_allocation=(
            current_allocation
        ),
    )


    # --------------------------------------------------------
    # NORMAL AGENTIC PATH
    # --------------------------------------------------------

    if (
        coordination_log[
            "coordination_type"
        ]
        == "agentic_mitigation"
    ):

        final_candidate = (
            coordination_log[
                "final_candidate"
            ]
        )

        final_source = (
            coordination_log[
                "final_candidate_source"
            ]
        )

        final_throughput = (
            coordination_log[
                "final_throughput"
            ]
        )

        final_energy = (
            coordination_log[
                "final_energy"
            ]
        )

        final_utility = (
            coordination_log[
                "final_utility"
            ]
        )

        throughput_feasible = (
            coordination_log[
                "throughput_feasible"
            ]
        )


    # --------------------------------------------------------
    # FALLBACK PATH
    # --------------------------------------------------------

    else:

        final_result = (
            env.evaluate_action(
                final_power,
                final_allocation,
            )
        )


        final_candidate = (
            "deterministic_fallback"
        )

        final_source = (
            "deterministic_fallback"
        )

        final_throughput = (
            final_result[
                "throughput"
            ]
        )

        final_energy = (
            final_result[
                "energy"
            ]
        )

        final_utility = None

        throughput_feasible = (
            final_throughput
            >= t0
        )


    print()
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
        "Throughput feasible:",
        throughput_feasible,
    )

    print(
        "Gemini latency:",
        round(
            metadata[
                "latency_seconds"
            ],
            3,
        ),
        "seconds",
    )


    if not throughput_feasible:

        raise RuntimeError(
            "Throughput safety violation "
            f"in {reference_strategy} case."
        )


    # --------------------------------------------------------
    # STORE
    # --------------------------------------------------------

    rows.append({

        "reference_strategy": (
            reference_strategy
        ),

        "reference_candidate": (
            record[
                "best_candidate"
            ][
                "name"
            ]
        ),

        "reference_throughput": (
            record[
                "best_candidate"
            ][
                "throughput"
            ]
        ),

        "reference_energy": (
            record[
                "best_candidate"
            ][
                "energy"
            ]
        ),

        "T0": t0,
        "TP": tp,
        "TR": tr,
        "TJ": tj,

        "E0": e0,
        "EP": ep,
        "ER": er,
        "EJ": ej,

        "selected_policy": (
            selected_policy
        ),

        "selected_strategy": (
            selected_strategy
        ),

        "strategy_match_reference": (
            strategy_match
        ),

        "confidence": (
            decision[
                "confidence"
            ]
        ),

        "used_fallback": (
            decision[
                "used_fallback"
            ]
        ),

        "final_candidate": (
            final_candidate
        ),

        "final_candidate_source": (
            final_source
        ),

        "final_throughput": (
            final_throughput
        ),

        "final_energy": (
            final_energy
        ),

        "final_utility": (
            final_utility
        ),

        "throughput_feasible": (
            throughput_feasible
        ),

        "latency_seconds": (
            metadata[
                "latency_seconds"
            ]
        ),

        "api_attempts": (
            metadata[
                "api_attempts"
            ]
        ),

        "transient_retry_count": (
            metadata[
                "transient_retry_count"
            ]
        ),

        "reason": (
            decision[
                "reason"
            ]
        ),
    })


    time.sleep(
        1.0
    )


# ============================================================
# SAVE RESULTS
# ============================================================

with open(
    OUTPUT_FILE,
    "w",
    newline="",
) as csvfile:

    writer = csv.DictWriter(
        csvfile,
        fieldnames=(
            rows[
                0
            ].keys()
        ),
    )


    writer.writeheader()

    writer.writerows(
        rows
    )


# ============================================================
# SUMMARY
# ============================================================

print()
print("========================================")
print("CONFLICT-STRUCTURE SUMMARY")
print("========================================")


for row in rows:

    print(
        f"{row['reference_strategy']:18} -> "
        f"{row['selected_strategy']:18} | "
        f"policy={row['selected_policy']:20} | "
        f"match={row['strategy_match_reference']} | "
        f"T={row['final_throughput']:.4f} | "
        f"E={row['final_energy']:.4f} | "
        f"fallback={row['used_fallback']}"
    )


matches = sum(
    1
    for row in rows
    if row[
        "strategy_match_reference"
    ]
)


fallbacks = sum(
    1
    for row in rows
    if row[
        "used_fallback"
    ]
)


violations = sum(
    1
    for row in rows
    if not row[
        "throughput_feasible"
    ]
)


selected_strategies = sorted(
    {
        row[
            "selected_strategy"
        ]
        for row in rows
    }
)


print()
print(
    "Reference-strategy matches:",
    matches,
    "/",
    len(
        rows
    ),
)


print(
    "Distinct Gemini strategies:",
    selected_strategies,
)


print(
    "Fallbacks:",
    fallbacks,
    "/",
    len(
        rows
    ),
)


print(
    "Safety violations:",
    violations,
)


print()
print(
    "Saved to:",
    OUTPUT_FILE,
)


print()
print("========================================")
print("TEST COMPLETE")
print("========================================")