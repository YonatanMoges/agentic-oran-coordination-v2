# experiment_v2_2_large_scale_comparison.py
#
# Large-scale comparison:
#
#   1. Original V2 four-candidate coordinator
#   2. Deterministic V2.2 bounded-mitigation coordinator
#
# NO GEMINI CALLS.
#
# Purpose:
#
#   Measure whether the expanded bounded mitigation space
#   improves over the frozen four-candidate V2 coordinator.
#
# Both methods use:
#
#   - the same randomized states
#   - the same independent Power / Resource proposals
#   - the same throughput safety threshold:
#
#         T(candidate) >= T0
#
#   - balanced policy for controlled comparison
#
# The V2.2 deterministic method searches the complete
# bounded candidate universe and selects the highest-utility
# feasible action.
#
# IMPORTANT:
#
# This deterministic V2.2 result is a bounded reference /
# upper benchmark for the available candidate set.
# It is NOT an LLM result.


import contextlib
import csv
import io
import os
import random

from environment import ORANEnvironment

from agents import (
    PowerAgent,
    ResourceAgent,
)

from coordination import (
    evaluate_interaction,
    classify_interaction,
    proposed_coordination,
)

from coordination_v2_2 import (
    build_complete_candidate_universe,
    calculate_shared_normalization,
    evaluate_candidate_family,
    select_best_feasible_candidate,
)

from agentic_supervisor import (
    get_policy_settings,
)

from experiment_v2_agent_randomized_validation import (
    random_power,
    random_allocation,
    randomize_environment,
    populate_previous_throughput,
)


SEED = 20261011
TRIALS = 5000

OUTPUT_FILE = (
    "results/"
    "v2_2_large_scale_comparison.csv"
)


rng = random.Random(
    SEED
)


power_agent = PowerAgent()
resource_agent = ResourceAgent()


policy = (
    get_policy_settings(
        "balanced"
    )
)


rows = []


summary = {
    "safe_joint": 0,
    "individual_proposal_issue": 0,
    "indirect_conflict": 0,

    "v2_safety_violations": 0,
    "v2_2_safety_violations": 0,

    "v2_2_better_throughput": 0,
    "v2_2_equal_throughput": 0,
    "v2_2_lower_throughput": 0,

    "v2_2_better_utility": 0,

    "indirect_conflicts": 0,
    "indirect_conflicts_improved_by_v2_2": 0,
}


print()
print("========================================")
print("V2 vs V2.2 LARGE-SCALE COMPARISON")
print("========================================")
print("Trials:", TRIALS)
print("Seed:", SEED)
print("Policy: balanced")
print()


for trial in range(
    1,
    TRIALS + 1,
):

    # ========================================================
    # RANDOMIZED STATE
    # ========================================================

    env = ORANEnvironment(
        scenario="normal"
    )


    randomize_environment(
        rng,
        env,
    )


    current_power = (
        random_power(
            rng
        )
    )


    current_allocation = (
        random_allocation(
            rng,
            env,
        )
    )


    populate_previous_throughput(
        env,
        current_power,
        current_allocation,
    )


    state = {
        "throughput": sum(
            user.get(
                "previous_throughput",
                0.0,
            )
            for user in env.users.values()
        ),
        "interference": 0.0,
    }


    # ========================================================
    # INDEPENDENT AGENT PROPOSALS
    # ========================================================

    power_message = (
        power_agent.propose_action(
            state
        )
    )


    resource_message = (
        resource_agent.propose_action(
            {
                "users": (
                    env.users
                )
            }
        )
    )


    power_proposal = (
        power_message[
            "proposal"
        ]
    )


    resource_proposal = (
        resource_message[
            "proposal"
        ]
    )


    # ========================================================
    # SAME-STATE INTERACTION
    # ========================================================

    interaction = (
        evaluate_interaction(
            env=env,
            current_power=current_power,
            current_allocation=current_allocation,
            power_proposal=power_proposal,
            resource_proposal=resource_proposal,
        )
    )


    classification = (
        classify_interaction(
            interaction
        )
    )


    summary[
        classification
    ] += 1


    if (
        classification
        == "indirect_conflict"
    ):

        summary[
            "indirect_conflicts"
        ] += 1


    t0 = (
        interaction[
            "original"
        ][
            "throughput"
        ]
    )


    # ========================================================
    # METHOD 1:
    # FROZEN ORIGINAL V2 COORDINATOR
    # ========================================================

    # Suppress thousands of debug prints from frozen V2.
    with contextlib.redirect_stdout(
        io.StringIO()
    ):

        (
            v2_power,
            v2_allocation,
            v2_log,

        ) = proposed_coordination(

            power_message=power_message,

            resource_message=resource_message,

            env=env,

            current_power=current_power,

            current_allocation=current_allocation,
        )


    v2_result = (
        env.evaluate_action(
            v2_power,
            v2_allocation,
        )
    )


    v2_t = (
        v2_result[
            "throughput"
        ]
    )


    v2_e = (
        v2_result[
            "energy"
        ]
    )


    if (
        v2_t
        + 1e-9
        < t0
    ):

        summary[
            "v2_safety_violations"
        ] += 1


    # ========================================================
    # METHOD 2:
    # DETERMINISTIC COMPLETE BOUNDED V2.2 UNIVERSE
    # ========================================================

    complete_universe = (
        build_complete_candidate_universe(
            current_power=current_power,
            power_proposal=power_proposal,
            current_allocation=current_allocation,
            resource_proposal=resource_proposal,
        )
    )


    (
        shared_tmax,
        shared_emax,

    ) = calculate_shared_normalization(
        env=env,
        complete_candidate_universe=(
            complete_universe
        ),
    )


    evaluated = (
        evaluate_candidate_family(
            env=env,
            candidates=complete_universe,
            baseline_throughput=t0,
            throughput_weight=(
                policy[
                    "throughput_weight"
                ]
            ),
            energy_weight=(
                policy[
                    "energy_weight"
                ]
            ),
            normalization_max_throughput=(
                shared_tmax
            ),
            normalization_max_energy=(
                shared_emax
            ),
        )
    )


    v2_2_best = (
        select_best_feasible_candidate(
            evaluated
        )
    )


    v2_2_t = (
        v2_2_best[
            "result"
        ][
            "throughput"
        ]
    )


    v2_2_e = (
        v2_2_best[
            "result"
        ][
            "energy"
        ]
    )


    v2_2_u = (
        v2_2_best[
            "utility"
        ]
    )


    if (
        v2_2_t
        + 1e-9
        < t0
    ):

        summary[
            "v2_2_safety_violations"
        ] += 1


    # ========================================================
    # FAIR V2 UTILITY USING SAME SHARED NORMALIZATION
    # ========================================================

    v2_u = (
        policy[
            "throughput_weight"
        ]
        * (
            v2_t
            / shared_tmax
            if shared_tmax > 0
            else 0.0
        )
        -
        policy[
            "energy_weight"
        ]
        * (
            v2_e
            / shared_emax
            if shared_emax > 0
            else 0.0
        )
    )


    # ========================================================
    # COMPARISON
    # ========================================================

    throughput_diff = (
        v2_2_t
        - v2_t
    )


    utility_diff = (
        v2_2_u
        - v2_u
    )


    if (
        throughput_diff
        > 1e-9
    ):

        summary[
            "v2_2_better_throughput"
        ] += 1

    elif (
        throughput_diff
        < -1e-9
    ):

        summary[
            "v2_2_lower_throughput"
        ] += 1

    else:

        summary[
            "v2_2_equal_throughput"
        ] += 1


    if (
        utility_diff
        > 1e-9
    ):

        summary[
            "v2_2_better_utility"
        ] += 1


    if (
        classification
        == "indirect_conflict"
        and utility_diff
        > 1e-9
    ):

        summary[
            "indirect_conflicts_improved_by_v2_2"
        ] += 1


    rows.append({

        "trial": trial,

        "classification": (
            classification
        ),

        "T0": (
            t0
        ),

        "TP": (
            interaction[
                "power_only"
            ][
                "throughput"
            ]
        ),

        "TR": (
            interaction[
                "resource_only"
            ][
                "throughput"
            ]
        ),

        "TJ": (
            interaction[
                "joint"
            ][
                "throughput"
            ]
        ),

        "v2_throughput": (
            v2_t
        ),

        "v2_energy": (
            v2_e
        ),

        "v2_utility": (
            v2_u
        ),

        "v2_2_candidate": (
            v2_2_best[
                "name"
            ]
        ),

        "v2_2_source": (
            v2_2_best.get(
                "source"
            )
        ),

        "v2_2_throughput": (
            v2_2_t
        ),

        "v2_2_energy": (
            v2_2_e
        ),

        "v2_2_utility": (
            v2_2_u
        ),

        "throughput_difference": (
            throughput_diff
        ),

        "utility_difference": (
            utility_diff
        ),
    })


    if (
        trial % 500
        == 0
    ):

        print(
            f"Completed {trial}/{TRIALS}"
        )


# ============================================================
# SAVE
# ============================================================

os.makedirs(
    "results",
    exist_ok=True,
)


with open(
    OUTPUT_FILE,
    "w",
    newline="",
) as file:

    writer = csv.DictWriter(
        file,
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
# AGGREGATES
# ============================================================

mean_v2_t = sum(
    row[
        "v2_throughput"
    ]
    for row in rows
) / TRIALS


mean_v2_2_t = sum(
    row[
        "v2_2_throughput"
    ]
    for row in rows
) / TRIALS


mean_v2_e = sum(
    row[
        "v2_energy"
    ]
    for row in rows
) / TRIALS


mean_v2_2_e = sum(
    row[
        "v2_2_energy"
    ]
    for row in rows
) / TRIALS


mean_v2_u = sum(
    row[
        "v2_utility"
    ]
    for row in rows
) / TRIALS


mean_v2_2_u = sum(
    row[
        "v2_2_utility"
    ]
    for row in rows
) / TRIALS


mean_t_diff = (
    mean_v2_2_t
    - mean_v2_t
)


mean_u_diff = (
    mean_v2_2_u
    - mean_v2_u
)


# ============================================================
# SUMMARY
# ============================================================

print()
print("========================================")
print("LARGE-SCALE COMPARISON SUMMARY")
print("========================================")

print()
print("Interaction classifications:")
print(
    "  safe_joint:",
    summary[
        "safe_joint"
    ],
)

print(
    "  individual_proposal_issue:",
    summary[
        "individual_proposal_issue"
    ],
)

print(
    "  indirect_conflict:",
    summary[
        "indirect_conflict"
    ],
)


print()
print("Safety:")

print(
    "  V2 violations:",
    summary[
        "v2_safety_violations"
    ],
)

print(
    "  V2.2 violations:",
    summary[
        "v2_2_safety_violations"
    ],
)


print()
print("Mean performance:")

print(
    "  V2 throughput:",
    round(
        mean_v2_t,
        6,
    ),
)

print(
    "  V2.2 throughput:",
    round(
        mean_v2_2_t,
        6,
    ),
)

print(
    "  Throughput difference:",
    round(
        mean_t_diff,
        6,
    ),
)

print(
    "  V2 energy:",
    round(
        mean_v2_e,
        6,
    ),
)

print(
    "  V2.2 energy:",
    round(
        mean_v2_2_e,
        6,
    ),
)

print(
    "  V2 utility:",
    round(
        mean_v2_u,
        6,
    ),
)

print(
    "  V2.2 utility:",
    round(
        mean_v2_2_u,
        6,
    ),
)

print(
    "  Utility difference:",
    round(
        mean_u_diff,
        6,
    ),
)


print()
print("State-level comparison:")

print(
    "  V2.2 higher throughput:",
    summary[
        "v2_2_better_throughput"
    ],
)

print(
    "  Equal throughput:",
    summary[
        "v2_2_equal_throughput"
    ],
)

print(
    "  V2.2 lower throughput:",
    summary[
        "v2_2_lower_throughput"
    ],
)

print(
    "  V2.2 higher utility:",
    summary[
        "v2_2_better_utility"
    ],
)


print()
print("Indirect-conflict comparison:")

print(
    "  Indirect conflicts:",
    summary[
        "indirect_conflicts"
    ],
)

print(
    "  Improved by bounded V2.2:",
    summary[
        "indirect_conflicts_improved_by_v2_2"
    ],
)


print()
print(
    "Saved to:",
    OUTPUT_FILE,
)

print()
print("========================================")
print("EXPERIMENT COMPLETE")
print("========================================")