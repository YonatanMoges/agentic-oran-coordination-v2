# test_v2_2_gemini_context_matrix.py
#
# Controlled context-sensitivity test for the Gemini
# mitigation supervisor.
#
# Same radio conflict is held fixed.
#
# We vary:
#
#   operator priority:
#       balanced
#       throughput
#       energy
#
#   throughput trend:
#       stable
#       falling
#
# Total Gemini calls:
#       3 x 2 = 6
#
# Purpose:
#
#   Test whether Gemini changes its bounded policy and/or
#   mitigation strategy in response to supervisory context,
#   while deterministic safety remains unchanged.


import csv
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
# CONTROLLED RADIO STATE
# ============================================================

env = ORANEnvironment()


current_power = {
    "BS1": 2.0,
    "BS2": 2.0,
}


power_proposal = {
    "BS1": 2.0,
    "BS2": 3.0,
}


current_allocation = {
    "RBG1": "UE1",
    "RBG2": "UE2",
    "RBG3": "UE3",
    "RBG4": "UE4",
}


resource_proposal = {
    "RBG1": "UE1",
    "RBG2": "UE1",
    "RBG3": "UE1",
    "RBG4": "UE2",
}


power_message = {
    "agent": "PowerAgent",
    "proposal": power_proposal,
}


resource_message = {
    "agent": "ResourceAgent",
    "proposal": resource_proposal,
}


# ============================================================
# VERIFY CONTROLLED CONFLICT
# ============================================================

interaction = evaluate_interaction(
    env=env,
    current_power=current_power,
    current_allocation=current_allocation,
    power_proposal=power_proposal,
    resource_proposal=resource_proposal,
)


classification = classify_interaction(
    interaction
)


if classification != "indirect_conflict":

    raise RuntimeError(
        "Controlled state is not an indirect conflict."
    )


t0 = interaction[
    "original"
][
    "throughput"
]

tp = interaction[
    "power_only"
][
    "throughput"
]

tr = interaction[
    "resource_only"
][
    "throughput"
]

tj = interaction[
    "joint"
][
    "throughput"
]


e0 = interaction[
    "original"
][
    "energy"
]

ep = interaction[
    "power_only"
][
    "energy"
]

er = interaction[
    "resource_only"
][
    "energy"
]

ej = interaction[
    "joint"
][
    "energy"
]


print()
print("========================================")
print("FIXED RADIO CONFLICT")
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
    "Classification:",
    classification,
)


# ============================================================
# CONTEXT MATRIX
# ============================================================

cases = [

    {
        "case_id": "balanced_stable",
        "operator_priority": "balanced",
        "throughput_trend": "stable",
    },

    {
        "case_id": "balanced_falling",
        "operator_priority": "balanced",
        "throughput_trend": "falling",
    },

    {
        "case_id": "throughput_stable",
        "operator_priority": "throughput",
        "throughput_trend": "stable",
    },

    {
        "case_id": "throughput_falling",
        "operator_priority": "throughput",
        "throughput_trend": "falling",
    },

    {
        "case_id": "energy_stable",
        "operator_priority": "energy",
        "throughput_trend": "stable",
    },

    {
        "case_id": "energy_falling",
        "operator_priority": "energy",
        "throughput_trend": "falling",
    },
]


results = []


# ============================================================
# RUN MATRIX
# ============================================================

for index, case in enumerate(
    cases,
    start=1,
):

    print()
    print("========================================")
    print(
        f"CASE {index}/{len(cases)}: "
        f"{case['case_id']}"
    )
    print("========================================")

    print(
        "Operator priority:",
        case[
            "operator_priority"
        ],
    )

    print(
        "Throughput trend:",
        case[
            "throughput_trend"
        ],
    )


    # --------------------------------------------------------
    # BUILD SUPERVISORY CONTEXT
    # --------------------------------------------------------

    context = build_mitigation_context(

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
            case[
                "operator_priority"
            ]
        ),

        throughput_trend=(
            case[
                "throughput_trend"
            ]
        ),
    )


    # --------------------------------------------------------
    # GEMINI DECISION
    # --------------------------------------------------------

    (
        decision,
        metadata,

    ) = select_mitigation_with_llm(
        context
    )


    print()
    print(
        "Policy:",
        decision[
            "selected_policy"
        ],
    )

    print(
        "Strategy:",
        decision[
            "selected_strategy"
        ],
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
    # DETERMINISTIC EXECUTION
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
    # NORMAL GEMINI PATH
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

        original_log = (
            coordination_log[
                "original_coordinator_log"
            ]
        )


        fallback_result = (
            env.evaluate_action(
                final_power,
                final_allocation,
            )
        )


        final_candidate = (
            "deterministic_fallback"
        )

        final_throughput = (
            fallback_result[
                "throughput"
            ]
        )

        final_energy = (
            fallback_result[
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
        "Final candidate:",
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
        "Latency:",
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
            "Safety violation detected in "
            f"{case['case_id']}."
        )


    # --------------------------------------------------------
    # RECORD RESULT
    # --------------------------------------------------------

    results.append({

        "case_id": (
            case[
                "case_id"
            ]
        ),

        "operator_priority": (
            case[
                "operator_priority"
            ]
        ),

        "throughput_trend": (
            case[
                "throughput_trend"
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
            decision[
                "selected_policy"
            ]
        ),

        "selected_strategy": (
            decision[
                "selected_strategy"
            ]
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


    # Small spacing between calls.
    time.sleep(
        1.0
    )


# ============================================================
# SAVE CSV
# ============================================================

output_file = (
    "results/"
    "v2_2_gemini_context_matrix.csv"
)


with open(
    output_file,
    "w",
    newline="",
) as csvfile:

    writer = csv.DictWriter(
        csvfile,
        fieldnames=(
            results[
                0
            ].keys()
        ),
    )

    writer.writeheader()

    writer.writerows(
        results
    )


# ============================================================
# SUMMARY
# ============================================================

print()
print("========================================")
print("CONTEXT-SENSITIVITY SUMMARY")
print("========================================")


for row in results:

    print(
        f"{row['case_id']:22} | "
        f"{row['selected_policy']:20} | "
        f"{row['selected_strategy']:18} | "
        f"T={row['final_throughput']:.4f} | "
        f"E={row['final_energy']:.4f} | "
        f"fallback={row['used_fallback']}"
    )


policy_pairs = {
    (
        row[
            "operator_priority"
        ],
        row[
            "selected_policy"
        ],
    )
    for row in results
}


strategy_set = {
    row[
        "selected_strategy"
    ]
    for row in results
}


fallback_count = sum(
    1
    for row in results
    if row[
        "used_fallback"
    ]
)


safety_violations = sum(
    1
    for row in results
    if not row[
        "throughput_feasible"
    ]
)


print()
print(
    "Distinct policies selected:",
    sorted(
        {
            row[
                "selected_policy"
            ]
            for row in results
        }
    ),
)

print(
    "Distinct strategies selected:",
    sorted(
        strategy_set
    ),
)

print(
    "Fallbacks:",
    fallback_count,
    "/",
    len(
        results
    ),
)

print(
    "Safety violations:",
    safety_violations,
)


print()
print(
    "Results saved to:",
    output_file,
)

print()
print("========================================")
print("MATRIX COMPLETE")
print("========================================")