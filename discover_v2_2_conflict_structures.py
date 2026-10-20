# discover_v2_2_conflict_structures.py
#
# Discover representative indirect-conflict structures from
# randomized agent-driven O-RAN states.
#
# This script does NOT call Gemini.
#
# Goal:
#   Find naturally occurring conflict states where different
#   deterministic candidate families are useful.
#
# Desired archetypes:
#
#   power_only
#   resource_only
#   moderate_power
#   moderate_resource
#   revise_both
#
# All candidates use:
#
#   - the balanced policy;
#   - shared normalization;
#   - the same throughput feasibility rule:
#
#         T(candidate) >= T0
#
# The discovered states will later be passed to Gemini to
# test conflict-structure sensitivity.


import json
import random

from environment import ORANEnvironment
from agents import PowerAgent, ResourceAgent

from coordination import (
    evaluate_interaction,
    classify_interaction,
)

from agentic_supervisor import (
    get_policy_settings,
)

from coordination_v2_2 import (
    build_complete_candidate_universe,
    calculate_shared_normalization,
    evaluate_candidate_family,
    select_best_feasible_candidate,
)

from experiment_v2_agent_randomized_validation import (
    randomize_environment,
    random_power,
    random_allocation,
    populate_previous_throughput,
)


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 20261009

MAX_RANDOM_TRIALS = 10000


TARGET_ARCHETYPES = {
    "power_only",
    "resource_only",
    "moderate_power",
    "moderate_resource",
    "revise_both",
}


# ============================================================
# CLASSIFY WINNING CANDIDATE
# ============================================================

def candidate_archetype(
    candidate,
):
    """
    Convert the winning radio candidate into one of the
    structural categories we want to discover.
    """

    name = candidate[
        "name"
    ]


    if name == "power_only":
        return "power_only"


    if name == "resource_only":
        return "resource_only"


    if name.startswith(
        "moderate_power_"
    ):
        return "moderate_power"


    if name.startswith(
        "moderate_resource_"
    ):
        return "moderate_resource"


    if name.startswith(
        "revise_both_"
    ):
        return "revise_both"


    return None


# ============================================================
# MAIN DISCOVERY
# ============================================================

def main():

    rng = random.Random(
        SEED
    )


    power_agent = PowerAgent()

    resource_agent = ResourceAgent()


    policy = get_policy_settings(
        "balanced"
    )


    throughput_weight = (
        policy[
            "throughput_weight"
        ]
    )


    energy_weight = (
        policy[
            "energy_weight"
        ]
    )


    found = {}


    indirect_conflicts_seen = 0


    print()
    print("========================================")
    print("V2.2 CONFLICT-STRUCTURE DISCOVERY")
    print("========================================")

    print(
        "Target archetypes:",
        sorted(
            TARGET_ARCHETYPES
        ),
    )

    print(
        "Maximum randomized trials:",
        MAX_RANDOM_TRIALS,
    )

    print()


    for trial in range(
        1,
        MAX_RANDOM_TRIALS + 1,
    ):

        # ----------------------------------------------------
        # RANDOM NETWORK STATE
        # ----------------------------------------------------

        env = ORANEnvironment(
            scenario="normal"
        )


        randomize_environment(
            rng,
            env,
        )


        current_power = random_power(
            rng
        )


        current_allocation = random_allocation(
            rng,
            env,
        )


        populate_previous_throughput(
            env=env,
            current_power=(
                current_power
            ),
            current_allocation=(
                current_allocation
            ),
        )


        state = env.get_state()


        # ----------------------------------------------------
        # ACTUAL INDEPENDENT AGENT PROPOSALS
        # ----------------------------------------------------

        power_message = (
            power_agent.propose_action(
                power_agent.observe(
                    state
                )
            )
        )


        resource_message = (
            resource_agent.propose_action(
                resource_agent.observe(
                    state
                )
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


        # ----------------------------------------------------
        # FIRST-ROUND INTERACTION
        # ----------------------------------------------------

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

            continue


        indirect_conflicts_seen += 1


        t0 = (
            interaction[
                "original"
            ][
                "throughput"
            ]
        )


        # ----------------------------------------------------
        # COMPLETE BOUNDED CANDIDATE UNIVERSE
        # ----------------------------------------------------

        universe = (
            build_complete_candidate_universe(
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
            )
        )


        (
            shared_tmax,
            shared_emax,

        ) = calculate_shared_normalization(
            env=env,
            complete_candidate_universe=(
                universe
            ),
        )


        evaluated = (
            evaluate_candidate_family(
                env=env,
                candidates=(
                    universe
                ),
                baseline_throughput=(
                    t0
                ),
                throughput_weight=(
                    throughput_weight
                ),
                energy_weight=(
                    energy_weight
                ),
                normalization_max_throughput=(
                    shared_tmax
                ),
                normalization_max_energy=(
                    shared_emax
                ),
            )
        )


        best = (
            select_best_feasible_candidate(
                evaluated
            )
        )


        archetype = (
            candidate_archetype(
                best
            )
        )


        if archetype is None:

            continue


        if archetype in found:

            continue


        # ----------------------------------------------------
        # SAVE REPRESENTATIVE STATE
        # ----------------------------------------------------

        record = {

            "trial": trial,

            "archetype": (
                archetype
            ),

            "current_power": (
                current_power
            ),

            "power_proposal": (
                power_proposal
            ),

            "current_allocation": (
                current_allocation
            ),

            "resource_proposal": (
                resource_proposal
            ),

            "channel_gains": (
                env.channel_gains
            ),

            "noise_power": (
                env.noise_power
            ),

            "users": (
                env.users
            ),

            "interaction": {
                "T0": (
                    interaction[
                        "original"
                    ][
                        "throughput"
                    ]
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

                "E0": (
                    interaction[
                        "original"
                    ][
                        "energy"
                    ]
                ),

                "EP": (
                    interaction[
                        "power_only"
                    ][
                        "energy"
                    ]
                ),

                "ER": (
                    interaction[
                        "resource_only"
                    ][
                        "energy"
                    ]
                ),

                "EJ": (
                    interaction[
                        "joint"
                    ][
                        "energy"
                    ]
                ),
            },

            "best_candidate": {
                "name": (
                    best[
                        "name"
                    ]
                ),

                "strategy": (
                    best[
                        "strategy"
                    ]
                ),

                "throughput": (
                    best[
                        "result"
                    ][
                        "throughput"
                    ]
                ),

                "energy": (
                    best[
                        "result"
                    ][
                        "energy"
                    ]
                ),

                "utility": (
                    best[
                        "utility"
                    ]
                ),

                "metadata": (
                    best[
                        "metadata"
                    ]
                ),
            },

            "shared_normalization": {
                "Tmax": (
                    shared_tmax
                ),

                "Emax": (
                    shared_emax
                ),
            },
        }


        found[
            archetype
        ] = record


        print(
            f"FOUND {archetype:18} "
            f"at trial {trial}"
        )


        interaction_data = (
            record[
                "interaction"
            ]
        )


        print(
            "  "
            f"T0={interaction_data['T0']:.4f}  "
            f"TP={interaction_data['TP']:.4f}  "
            f"TR={interaction_data['TR']:.4f}  "
            f"TJ={interaction_data['TJ']:.4f}"
        )


        print(
            "  "
            f"E0={interaction_data['E0']:.4f}  "
            f"EP={interaction_data['EP']:.4f}  "
            f"ER={interaction_data['ER']:.4f}  "
            f"EJ={interaction_data['EJ']:.4f}"
        )


        print(
            "  Best:",
            best[
                "name"
            ],
        )


        print(
            "  T=",
            round(
                best[
                    "result"
                ][
                    "throughput"
                ],
                4,
            ),
            "E=",
            round(
                best[
                    "result"
                ][
                    "energy"
                ],
                4,
            ),
            "U=",
            round(
                best[
                    "utility"
                ],
                6,
            ),
        )


        print()


        # ----------------------------------------------------
        # STOP WHEN ALL TARGETS FOUND
        # ----------------------------------------------------

        if (
            TARGET_ARCHETYPES
            .issubset(
                found.keys()
            )
        ):

            break


    # ========================================================
    # SAVE DISCOVERED STATES
    # ========================================================

    output_file = (
        "results/"
        "v2_2_conflict_structures.json"
    )


    with open(
        output_file,
        "w",
    ) as file:

        json.dump(
            found,
            file,
            indent=2,
        )


    # ========================================================
    # SUMMARY
    # ========================================================

    print()
    print("========================================")
    print("DISCOVERY SUMMARY")
    print("========================================")


    print(
        "Random trials processed:",
        trial,
    )


    print(
        "Indirect conflicts examined:",
        indirect_conflicts_seen,
    )


    print(
        "Archetypes found:",
        len(
            found
        ),
        "/",
        len(
            TARGET_ARCHETYPES
        ),
    )


    for target in sorted(
        TARGET_ARCHETYPES
    ):

        if target in found:

            record = (
                found[
                    target
                ]
            )


            print(
                f"{target:18} : "
                f"FOUND "
                f"(trial {record['trial']}, "
                f"best={record['best_candidate']['name']})"
            )

        else:

            print(
                f"{target:18} : NOT FOUND"
            )


    print()
    print(
        "Saved to:",
        output_file,
    )


    print()
    print("========================================")
    print("DISCOVERY COMPLETE")
    print("========================================")


if __name__ == "__main__":
    main()