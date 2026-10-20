# negotiation.py
#
# V2.2 bounded second-round negotiation.
#
# Core rule:
#
#   FIRST evaluate the original first-round proposals.
#
#   Only if they form a genuine indirect conflict:
#
#       TP >= T0
#       TR >= T0
#       TJ < min(TP, TR)
#
#   is second-round negotiation allowed.
#
# During negotiation:
#
#   - Power may moderate a changed power value toward
#     the currently active value.
#
#   - Resource may partially restore changed RBGs toward
#     the currently active allocation.
#
# These are COUNTERPROPOSALS only.
#
# The deterministic coordinator/environment must still
# evaluate every candidate before execution.


from copy import deepcopy


# ============================================================
# NEGOTIATION PARAMETERS
# ============================================================

# Fraction of the original Power change retained during
# a second-round compromise.
#
# Example:
#
#   current = 2.0
#   proposal = 3.0
#
#   midpoint =
#       2.0 + 0.5 * (3.0 - 2.0)
#       = 2.5
#
POWER_COMPROMISE_FRACTION = 0.50


# ============================================================
# NEGOTIATION TRIGGER
# ============================================================

def should_negotiate(
    interaction_results,
    epsilon=1e-9,
):
    """
    Return True only when the first-round proposals create
    a genuine indirect conflict.

    Required condition:

        TP >= T0
        TR >= T0
        TJ < min(TP, TR)

    This prevents unnecessary negotiation when the joint
    proposal is already safe or beneficial.
    """

    t0 = (
        interaction_results[
            "original"
        ][
            "throughput"
        ]
    )

    tp = (
        interaction_results[
            "power_only"
        ][
            "throughput"
        ]
    )

    tr = (
        interaction_results[
            "resource_only"
        ][
            "throughput"
        ]
    )

    tj = (
        interaction_results[
            "joint"
        ][
            "throughput"
        ]
    )

    power_acceptable = (
        tp + epsilon
        >= t0
    )

    resource_acceptable = (
        tr + epsilon
        >= t0
    )

    joint_is_harmful = (
        tj + epsilon
        < min(
            tp,
            tr,
        )
    )

    return (
        power_acceptable
        and resource_acceptable
        and joint_is_harmful
    )


# ============================================================
# POWER COUNTERPROPOSALS
# ============================================================

def generate_power_counterproposals(
    current_power,
    power_proposal,
    compromise_fraction=POWER_COMPROMISE_FRACTION,
):
    """
    Generate bounded Power counterproposals.

    Instead of completely reverting a changed BS to the
    current power setting, retain only part of the requested
    change.

    Formula:

        revised =
            current
            +
            compromise_fraction
            * (proposed - current)

    Default compromise_fraction = 0.50.

    Example:

        current:
            BS1 = 2.0
            BS2 = 2.0

        first proposal:
            BS1 = 2.0
            BS2 = 3.0

        second-round proposal:
            BS1 = 2.0
            BS2 = 2.5

    One candidate is generated for every BS whose proposed
    power differs from the current power.
    """

    if not (
        0.0
        < compromise_fraction
        < 1.0
    ):
        raise ValueError(
            "compromise_fraction must be "
            "strictly between 0 and 1."
        )

    candidates = []

    for bs in sorted(
        power_proposal.keys()
    ):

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

        if (
            proposed_value
            == current_value
        ):
            continue

        revised = deepcopy(
            power_proposal
        )

        revised_value = (
            current_value
            +
            compromise_fraction
            * (
                proposed_value
                - current_value
            )
        )

        revised[
            bs
        ] = round(
            revised_value,
            4,
        )

        candidates.append({
            "type": (
                "power_counterproposal"
            ),

            "changed_bs": bs,

            "original_value": (
                current_value
            ),

            "first_round_value": (
                proposed_value
            ),

            "revised_value": (
                revised[
                    bs
                ]
            ),

            "compromise_fraction": (
                compromise_fraction
            ),

            "proposal": revised,

            "reason": (
                f"After an indirect conflict was "
                f"detected, {bs} retains "
                f"{compromise_fraction:.0%} of its "
                f"first-round power change instead "
                f"of fully reverting to baseline."
            ),
        })

    return candidates


# ============================================================
# RESOURCE COUNTERPROPOSALS
# ============================================================

def generate_resource_counterproposals(
    current_allocation,
    resource_proposal,
):
    """
    Generate bounded Resource counterproposals.

    For every RBG changed by the first-round Resource
    proposal, create one candidate that restores only that
    RBG to its previous assignment.

    This creates partial Resource concessions rather than
    complete rejection of the first-round proposal.
    """

    candidates = []

    for rbg in sorted(
        resource_proposal.keys()
    ):

        current_user = (
            current_allocation[
                rbg
            ]
        )

        proposed_user = (
            resource_proposal[
                rbg
            ]
        )

        if (
            proposed_user
            == current_user
        ):
            continue

        revised = deepcopy(
            resource_proposal
        )

        revised[
            rbg
        ] = current_user

        candidates.append({
            "type": (
                "resource_counterproposal"
            ),

            "changed_rbg": rbg,

            "proposal": revised,

            "reason": (
                f"After an indirect conflict was "
                f"detected, {rbg} is restored to "
                f"its previous UE assignment while "
                f"the remaining Resource proposal "
                f"is preserved."
            ),
        })

    return candidates


# ============================================================
# COMPLETE SECOND-ROUND GENERATION
# ============================================================

def generate_second_round(
    interaction_results,
    current_power,
    power_proposal,
    current_allocation,
    resource_proposal,
    compromise_fraction=POWER_COMPROMISE_FRACTION,
):
    """
    Generate second-round negotiation candidates only
    after a confirmed indirect conflict.

    If no indirect conflict exists, return no revisions.
    """

    conflict = should_negotiate(
        interaction_results
    )

    if not conflict:

        return {
            "negotiation_triggered": False,

            "power_counterproposals": [],

            "resource_counterproposals": [],

            "reason": (
                "No indirect conflict was detected, "
                "so second-round negotiation was not "
                "necessary."
            ),
        }

    power_counterproposals = (
        generate_power_counterproposals(
            current_power=(
                current_power
            ),
            power_proposal=(
                power_proposal
            ),
            compromise_fraction=(
                compromise_fraction
            ),
        )
    )

    resource_counterproposals = (
        generate_resource_counterproposals(
            current_allocation=(
                current_allocation
            ),
            resource_proposal=(
                resource_proposal
            ),
        )
    )

    return {
        "negotiation_triggered": True,

        "power_counterproposals": (
            power_counterproposals
        ),

        "resource_counterproposals": (
            resource_counterproposals
        ),

        "reason": (
            "The first-round Power and Resource "
            "proposals were individually acceptable "
            "but harmful when executed jointly, so "
            "bounded second-round negotiation was "
            "triggered."
        ),
    }