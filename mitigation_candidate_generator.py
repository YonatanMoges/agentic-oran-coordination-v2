# mitigation_candidate_generator.py
#
# Deterministic translation from a bounded supervisory
# mitigation strategy into radio-level candidate actions.
#
# Gemini may select:
#
#     retain_original
#     prefer_power
#     prefer_resource
#     moderate_power
#     moderate_resource
#     revise_both
#
# Gemini does NOT generate the radio values contained
# in these candidates.
#
# This module translates the selected strategy into a
# deterministic candidate family.
#
# IMPORTANT:
#
#   This module does NOT:
#       - declare a candidate safe;
#       - calculate final utility;
#       - execute an action.
#
#   Those responsibilities remain with the deterministic
#   coordinator.
#
# Final safety rule remains:
#
#       T(candidate) >= T0


from copy import deepcopy

from mitigation_strategies import (
    validate_strategy_name,
)


# ============================================================
# POWER MODERATION SEARCH
# ============================================================

# Intermediate fraction of the changed BS's first-round
# Power proposal that is retained.
#
# alpha = 0.00:
#     complete concession to current Power
#
# alpha = 1.00:
#     complete first-round Power proposal
#
# The endpoints already exist through original candidates,
# so only intermediate values are generated here.
POWER_MODERATION_ALPHAS = [
    i / 100.0
    for i in range(
        1,
        100,
    )
]


# ============================================================
# BASIC ORIGINAL CANDIDATES
# ============================================================

def create_original_candidate(
    current_power,
    current_allocation,
):
    """
    Retain the currently active configuration.
    """

    return {
        "name": "original",
        "source": "original_candidate",
        "strategy": "retain_original",

        "power": deepcopy(
            current_power
        ),

        "allocation": deepcopy(
            current_allocation
        ),

        "metadata": {},
    }


def create_power_only_candidate(
    power_proposal,
    current_allocation,
):
    """
    Preserve the Power proposal while retaining the
    current Resource allocation.
    """

    return {
        "name": "power_only",
        "source": "original_candidate",
        "strategy": "prefer_power",

        "power": deepcopy(
            power_proposal
        ),

        "allocation": deepcopy(
            current_allocation
        ),

        "metadata": {},
    }


def create_resource_only_candidate(
    current_power,
    resource_proposal,
):
    """
    Preserve the Resource proposal while retaining the
    current Power configuration.
    """

    return {
        "name": "resource_only",
        "source": "original_candidate",
        "strategy": "prefer_resource",

        "power": deepcopy(
            current_power
        ),

        "allocation": deepcopy(
            resource_proposal
        ),

        "metadata": {},
    }


# ============================================================
# MODERATE POWER
# ============================================================

def generate_power_moderation_candidates(
    current_power,
    power_proposal,
    resource_proposal,
):
    """
    Generate bounded per-BS Power revisions.

    Each changed BS is moderated independently.

    All OTHER Power controls remain exactly as proposed
    by the Power Agent.

    Example:

        current:
            BS1 = 2.0
            BS2 = 2.0

        proposal:
            BS1 = 3.0
            BS2 = 1.0

    If BS1 is being moderated with alpha=0.10:

        BS1 = 2.1
        BS2 = 1.0

    Notice that BS2 remains at the Power Agent's
    first-round value.

    Each revised Power action is paired with the
    Resource Agent's first-round proposal.
    """

    candidates = []

    changed_bs = [
        bs
        for bs in sorted(
            current_power.keys()
        )
        if (
            float(
                current_power[
                    bs
                ]
            )
            !=
            float(
                power_proposal[
                    bs
                ]
            )
        )
    ]


    counter = 0


    for bs in changed_bs:

        current_value = float(
            current_power[
                bs
            ]
        )

        proposed_value = float(
            power_proposal[
                bs
            ]
        )


        for alpha in (
            POWER_MODERATION_ALPHAS
        ):

            counter += 1

            revised_power = deepcopy(
                power_proposal
            )


            revised_value = (
                current_value
                +
                alpha
                * (
                    proposed_value
                    - current_value
                )
            )


            revised_power[
                bs
            ] = round(
                revised_value,
                4,
            )


            candidates.append({
                "name": (
                    f"moderate_power_"
                    f"{counter}"
                ),

                "source": (
                    "negotiated_candidate"
                ),

                "strategy": (
                    "moderate_power"
                ),

                "power": (
                    revised_power
                ),

                "allocation": deepcopy(
                    resource_proposal
                ),

                "metadata": {
                    "changed_bs": bs,
                    "alpha": alpha,
                },
            })


    return candidates


# ============================================================
# MODERATE RESOURCE
# ============================================================

def generate_resource_moderation_candidates(
    power_proposal,
    current_allocation,
    resource_proposal,
):
    """
    Generate bounded Resource revisions.

    Each changed RBG is individually restored toward
    its currently active assignment while every other
    Resource change remains intact.

    Example:

        current:
            RBG1 -> UE1
            RBG2 -> UE2
            RBG3 -> UE3

        proposal:
            RBG1 -> UE1
            RBG2 -> UE1
            RBG3 -> UE1

    Possible revision:

            RBG1 -> UE1
            RBG2 -> UE2
            RBG3 -> UE1

    These revised Resource actions are paired with the
    Power Agent's first-round proposal.
    """

    candidates = []

    counter = 0


    for rbg in sorted(
        current_allocation.keys()
    ):

        current_ue = (
            current_allocation[
                rbg
            ]
        )

        proposed_ue = (
            resource_proposal[
                rbg
            ]
        )


        if (
            current_ue
            == proposed_ue
        ):

            continue


        counter += 1


        revised_allocation = deepcopy(
            resource_proposal
        )


        revised_allocation[
            rbg
        ] = current_ue


        candidates.append({
            "name": (
                f"moderate_resource_"
                f"{counter}"
            ),

            "source": (
                "negotiated_candidate"
            ),

            "strategy": (
                "moderate_resource"
            ),

            "power": deepcopy(
                power_proposal
            ),

            "allocation": (
                revised_allocation
            ),

            "metadata": {
                "changed_rbg": rbg,
            },
        })


    return candidates


# ============================================================
# REVISE BOTH
# ============================================================

def generate_joint_revision_candidates(
    current_power,
    power_proposal,
    current_allocation,
    resource_proposal,
):
    """
    Generate candidates in which BOTH control dimensions
    make bounded concessions.

    Power:
        selectively moderates one changed BS.

    Resource:
        restores one changed RBG toward its current
        assignment.

    This creates explicit second-round compromises between
    the two independently acting agents.

    The candidate space may be larger than the single-agent
    strategies, but remains deterministic and bounded.
    """

    power_candidates = (
        generate_power_moderation_candidates(
            current_power=(
                current_power
            ),
            power_proposal=(
                power_proposal
            ),
            resource_proposal=(
                resource_proposal
            ),
        )
    )


    # We only need the revised allocations from the
    # Resource moderation family.
    resource_candidates = (
        generate_resource_moderation_candidates(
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


    candidates = []

    counter = 0


    for power_item in (
        power_candidates
    ):

        for resource_item in (
            resource_candidates
        ):

            counter += 1


            candidates.append({
                "name": (
                    f"revise_both_"
                    f"{counter}"
                ),

                "source": (
                    "negotiated_candidate"
                ),

                "strategy": (
                    "revise_both"
                ),

                "power": deepcopy(
                    power_item[
                        "power"
                    ]
                ),

                "allocation": deepcopy(
                    resource_item[
                        "allocation"
                    ]
                ),

                "metadata": {

                    "changed_bs": (
                        power_item[
                            "metadata"
                        ][
                            "changed_bs"
                        ]
                    ),

                    "alpha": (
                        power_item[
                            "metadata"
                        ][
                            "alpha"
                        ]
                    ),

                    "changed_rbg": (
                        resource_item[
                            "metadata"
                        ][
                            "changed_rbg"
                        ]
                    ),
                },
            })


    return candidates


# ============================================================
# STRATEGY TRANSLATOR
# ============================================================

def generate_candidates_for_strategy(
    selected_strategy,
    current_power,
    power_proposal,
    current_allocation,
    resource_proposal,
):
    """
    Translate one bounded supervisory strategy into its
    deterministic radio-level candidate family.

    This is the key interface between:

        Gemini supervisory reasoning

    and:

        deterministic radio control.

    No safety decision is made here.
    """

    if not validate_strategy_name(
        selected_strategy
    ):

        raise ValueError(
            "Unsupported mitigation strategy: "
            f"{selected_strategy}"
        )


    # --------------------------------------------------------
    # RETAIN ORIGINAL
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # PREFER POWER
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # PREFER RESOURCE
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # MODERATE POWER
    # --------------------------------------------------------

    if (
        selected_strategy
        == "moderate_power"
    ):

        return (
            generate_power_moderation_candidates(
                current_power=(
                    current_power
                ),
                power_proposal=(
                    power_proposal
                ),
                resource_proposal=(
                    resource_proposal
                ),
            )
        )


    # --------------------------------------------------------
    # MODERATE RESOURCE
    # --------------------------------------------------------

    if (
        selected_strategy
        == "moderate_resource"
    ):

        return (
            generate_resource_moderation_candidates(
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


    # --------------------------------------------------------
    # REVISE BOTH
    # --------------------------------------------------------

    if (
        selected_strategy
        == "revise_both"
    ):

        return (
            generate_joint_revision_candidates(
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


    # This should never be reachable because the strategy
    # name was already validated.
    raise RuntimeError(
        "Validated strategy had no "
        "candidate-generation mapping."
    )