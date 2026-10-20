# mitigation_preview.py
#
# Efficient deterministic preview of bounded mitigation strategies.
#
# Each radio candidate is evaluated exactly ONCE.
#
# The resulting physical metrics:
#
#     throughput
#     energy
#
# are then reused to calculate utility under:
#
#     energy_aware
#     balanced
#     throughput_focused
#
# This avoids repeatedly calling env.evaluate_action() for the
# same candidate under different policy weights.
#
# Safety remains:
#
#     T(candidate) >= T0


from copy import deepcopy

from agentic_supervisor import (
    AVAILABLE_POLICIES,
    get_policy_settings,
)

from mitigation_strategies import (
    get_strategy_names,
)

from mitigation_candidate_generator import (
    create_original_candidate,
    create_power_only_candidate,
    create_resource_only_candidate,
    generate_candidates_for_strategy,
)

from coordination_v2_2 import (
    build_complete_candidate_universe,
    calculate_shared_normalization,
)


EPSILON = 1e-9


# ============================================================
# NATIVE STRATEGY CANDIDATES
# ============================================================

def build_native_strategy_candidates(
    selected_strategy,
    current_power,
    power_proposal,
    current_allocation,
    resource_proposal,
):
    """
    Return only the candidates directly created by the
    selected mitigation strategy.

    Safety-anchor candidates used by the final coordinator
    are intentionally excluded from this preview.
    """

    if (
        selected_strategy
        == "retain_original"
    ):

        return [
            create_original_candidate(
                current_power=(
                    current_power
                ),
                current_allocation=(
                    current_allocation
                ),
            )
        ]


    if (
        selected_strategy
        == "prefer_power"
    ):

        return [
            create_power_only_candidate(
                power_proposal=(
                    power_proposal
                ),
                current_allocation=(
                    current_allocation
                ),
            )
        ]


    if (
        selected_strategy
        == "prefer_resource"
    ):

        return [
            create_resource_only_candidate(
                current_power=(
                    current_power
                ),
                resource_proposal=(
                    resource_proposal
                ),
            )
        ]


    if (
        selected_strategy
        in {
            "moderate_power",
            "moderate_resource",
            "revise_both",
        }
    ):

        return (
            generate_candidates_for_strategy(
                selected_strategy=(
                    selected_strategy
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
            )
        )


    raise ValueError(
        "Unsupported mitigation strategy: "
        f"{selected_strategy}"
    )


# ============================================================
# PHYSICAL EVALUATION
# ============================================================

def evaluate_native_candidates_once(
    env,
    candidates,
    baseline_throughput,
):
    """
    Evaluate each radio candidate exactly once.

    Utility is deliberately NOT calculated here.
    """

    evaluated = []


    for candidate in candidates:

        result = (
            env.evaluate_action(
                candidate[
                    "power"
                ],
                candidate[
                    "allocation"
                ],
            )
        )


        throughput = (
            result[
                "throughput"
            ]
        )


        energy = (
            result[
                "energy"
            ]
        )


        evaluated.append({

            **deepcopy(
                candidate
            ),

            "throughput": (
                throughput
            ),

            "energy": (
                energy
            ),

            "throughput_feasible": (
                throughput
                + EPSILON
                >= baseline_throughput
            ),
        })


    return evaluated


# ============================================================
# POLICY UTILITY
# ============================================================

def calculate_policy_utility(
    throughput,
    energy,
    policy_name,
    shared_tmax,
    shared_emax,
):
    """
    Calculate normalized utility using already evaluated
    throughput and energy.
    """

    settings = (
        get_policy_settings(
            policy_name
        )
    )


    throughput_weight = (
        settings[
            "throughput_weight"
        ]
    )


    energy_weight = (
        settings[
            "energy_weight"
        ]
    )


    normalized_throughput = (
        throughput
        / shared_tmax
        if shared_tmax > 0
        else 0.0
    )


    normalized_energy = (
        energy
        / shared_emax
        if shared_emax > 0
        else 0.0
    )


    return (
        throughput_weight
        * normalized_throughput
        -
        energy_weight
        * normalized_energy
    )


def select_best_for_policy(
    feasible_candidates,
    policy_name,
    shared_tmax,
    shared_emax,
):
    """
    Select the highest-utility feasible candidate under one
    validated policy without reevaluating the radio model.
    """

    if not feasible_candidates:

        return None


    best = None

    best_utility = float(
        "-inf"
    )


    for candidate in (
        feasible_candidates
    ):

        utility = (
            calculate_policy_utility(
                throughput=(
                    candidate[
                        "throughput"
                    ]
                ),
                energy=(
                    candidate[
                        "energy"
                    ]
                ),
                policy_name=(
                    policy_name
                ),
                shared_tmax=(
                    shared_tmax
                ),
                shared_emax=(
                    shared_emax
                ),
            )
        )


        if (
            best is None
            or utility
            > best_utility
            + EPSILON
        ):

            best = candidate

            best_utility = (
                utility
            )


    return {

        "candidate_name": (
            best[
                "name"
            ]
        ),

        "throughput": round(
            best[
                "throughput"
            ],
            6,
        ),

        "energy": round(
            best[
                "energy"
            ],
            6,
        ),

        "utility": round(
            best_utility,
            6,
        ),

        "throughput_feasible": True,
    }


# ============================================================
# SINGLE STRATEGY PREVIEW
# ============================================================

def preview_strategy(
    env,
    selected_strategy,
    current_power,
    power_proposal,
    current_allocation,
    resource_proposal,
    baseline_throughput,
    shared_tmax,
    shared_emax,
):
    """
    Build a compact deterministic summary of one strategy's
    native candidate family.
    """

    candidates = (
        build_native_strategy_candidates(
            selected_strategy=(
                selected_strategy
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
        )
    )


    if not candidates:

        return {
            "strategy": selected_strategy,
            "candidate_count": 0,
            "feasible_candidate_count": 0,
            "has_feasible_candidate": False,
            "best_feasible_throughput": None,
            "lowest_feasible_energy": None,
            "best_by_policy": {
                policy: None
                for policy
                in AVAILABLE_POLICIES
            },
        }


    evaluated = (
        evaluate_native_candidates_once(
            env=env,
            candidates=(
                candidates
            ),
            baseline_throughput=(
                baseline_throughput
            ),
        )
    )


    feasible = [
        item
        for item
        in evaluated
        if item[
            "throughput_feasible"
        ]
    ]


    if not feasible:

        return {
            "strategy": (
                selected_strategy
            ),

            "candidate_count": len(
                candidates
            ),

            "feasible_candidate_count": 0,

            "has_feasible_candidate": False,

            "best_feasible_throughput": None,

            "lowest_feasible_energy": None,

            "best_by_policy": {
                policy: None
                for policy
                in AVAILABLE_POLICIES
            },
        }


    # --------------------------------------------------------
    # BEST THROUGHPUT
    # --------------------------------------------------------

    best_throughput_item = max(
        feasible,
        key=lambda item: (
            item[
                "throughput"
            ]
        ),
    )


    # --------------------------------------------------------
    # LOWEST ENERGY
    #
    # Tie-break by higher throughput.
    # --------------------------------------------------------

    lowest_energy_item = min(
        feasible,
        key=lambda item: (
            item[
                "energy"
            ],
            -item[
                "throughput"
            ],
        ),
    )


    # --------------------------------------------------------
    # POLICY OUTCOMES
    # --------------------------------------------------------

    policy_outcomes = {}


    for policy_name in (
        AVAILABLE_POLICIES.keys()
    ):

        policy_outcomes[
            policy_name
        ] = (
            select_best_for_policy(
                feasible_candidates=(
                    feasible
                ),
                policy_name=(
                    policy_name
                ),
                shared_tmax=(
                    shared_tmax
                ),
                shared_emax=(
                    shared_emax
                ),
            )
        )


    return {

        "strategy": (
            selected_strategy
        ),

        "candidate_count": len(
            candidates
        ),

        "feasible_candidate_count": len(
            feasible
        ),

        "has_feasible_candidate": True,

        "best_feasible_throughput": {

            "candidate_name": (
                best_throughput_item[
                    "name"
                ]
            ),

            "throughput": round(
                best_throughput_item[
                    "throughput"
                ],
                6,
            ),

            "energy": round(
                best_throughput_item[
                    "energy"
                ],
                6,
            ),
        },

        "lowest_feasible_energy": {

            "candidate_name": (
                lowest_energy_item[
                    "name"
                ]
            ),

            "throughput": round(
                lowest_energy_item[
                    "throughput"
                ],
                6,
            ),

            "energy": round(
                lowest_energy_item[
                    "energy"
                ],
                6,
            ),
        },

        "best_by_policy": deepcopy(
            policy_outcomes
        ),
    }


# ============================================================
# COMPLETE PREVIEW
# ============================================================

def build_strategy_preview(
    env,
    current_power,
    power_proposal,
    current_allocation,
    resource_proposal,
    baseline_throughput,
):
    """
    Preview all bounded mitigation strategies.

    The complete candidate universe is evaluated once to
    establish shared normalization.

    Each strategy's native radio candidates are then
    evaluated only once.
    """

    complete_universe = (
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
            complete_universe
        ),
    )


    previews = {}


    for strategy_name in (
        get_strategy_names()
    ):

        previews[
            strategy_name
        ] = preview_strategy(
            env=env,
            selected_strategy=(
                strategy_name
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
            baseline_throughput=(
                baseline_throughput
            ),
            shared_tmax=(
                shared_tmax
            ),
            shared_emax=(
                shared_emax
            ),
        )


    return {

        "shared_normalization": {

            "Tmax": round(
                shared_tmax,
                6,
            ),

            "Emax": round(
                shared_emax,
                6,
            ),

            "candidate_universe_size": len(
                complete_universe
            ),
        },

        "strategies": (
            previews
        ),
    }