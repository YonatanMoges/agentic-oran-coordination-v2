# mitigation_context.py
#
# Structured context for Gemini-guided mitigation.
#
# PRIMARY CONFLICT / SAFETY KPI:
#     throughput
#
# SECONDARY SUPERVISORY SIGNAL:
#     energy
#
# Gemini receives:
#
#     Throughput:
#         T0 = current configuration
#         TP = Power proposal alone
#         TR = Resource proposal alone
#         TJ = joint first-round proposal
#
#     Energy:
#         E0 = current configuration
#         EP = Power proposal alone
#         ER = Resource proposal alone
#         EJ = joint first-round proposal
#
#     Plus:
#         proposal-change summaries
#         operator priority
#         recent throughput trend
#         bounded policies
#         bounded mitigation strategies
#
# Gemini does NOT receive authority to:
#     - change the throughput safety threshold
#     - directly set BS power
#     - directly assign RBGs
#
# Final radio-level feasibility remains deterministic:
#
#     T(candidate) >= T0


from copy import deepcopy

from mitigation_strategies import (
    get_available_strategies,
    get_strategy_names,
)

from agentic_supervisor import (
    AVAILABLE_POLICIES,
)


# ============================================================
# CONSTANTS
# ============================================================

EPSILON = 1e-9


VALID_THROUGHPUT_TRENDS = {
    "rising",
    "falling",
    "stable",
    "unknown",
}


VALID_PRIORITIES = {
    "balanced",
    "throughput",
    "energy",
}


class MitigationContextError(
    ValueError
):
    """
    Raised when mitigation context is invalid.
    """


# ============================================================
# INTERACTION METRICS
# ============================================================

def calculate_interaction_summary(
    interaction_results,
):
    """
    Extract throughput and energy evidence from the four
    first-round counterfactual evaluations.

    Expected keys:

        original
        power_only
        resource_only
        joint
    """

    required = {
        "original",
        "power_only",
        "resource_only",
        "joint",
    }


    missing = (
        required
        - set(
            interaction_results
        )
    )


    if missing:

        raise MitigationContextError(
            "Missing interaction results: "
            f"{sorted(missing)}"
        )


    # --------------------------------------------------------
    # THROUGHPUT
    # --------------------------------------------------------

    t0 = float(
        interaction_results[
            "original"
        ][
            "throughput"
        ]
    )


    tp = float(
        interaction_results[
            "power_only"
        ][
            "throughput"
        ]
    )


    tr = float(
        interaction_results[
            "resource_only"
        ][
            "throughput"
        ]
    )


    tj = float(
        interaction_results[
            "joint"
        ][
            "throughput"
        ]
    )


    power_gain = (
        tp - t0
    )


    resource_gain = (
        tr - t0
    )


    joint_change = (
        tj - t0
    )


    weaker_individual = min(
        tp,
        tr,
    )


    interaction_loss = (
        weaker_individual
        - tj
    )


    if (
        weaker_individual
        > 0
    ):

        severity = (
            interaction_loss
            / weaker_individual
        )

    else:

        severity = 0.0


    severity = max(
        0.0,
        severity,
    )


    power_acceptable = (
        tp + EPSILON
        >= t0
    )


    resource_acceptable = (
        tr + EPSILON
        >= t0
    )


    indirect_conflict = (
        power_acceptable
        and resource_acceptable
        and (
            tj + EPSILON
            < min(
                tp,
                tr,
            )
        )
    )


    # --------------------------------------------------------
    # ENERGY
    # --------------------------------------------------------

    e0 = float(
        interaction_results[
            "original"
        ][
            "energy"
        ]
    )


    ep = float(
        interaction_results[
            "power_only"
        ][
            "energy"
        ]
    )


    er = float(
        interaction_results[
            "resource_only"
        ][
            "energy"
        ]
    )


    ej = float(
        interaction_results[
            "joint"
        ][
            "energy"
        ]
    )


    return {

        # ----------------------------------------------------
        # Throughput evidence
        # ----------------------------------------------------

        "T0": round(
            t0,
            6,
        ),

        "TP": round(
            tp,
            6,
        ),

        "TR": round(
            tr,
            6,
        ),

        "TJ": round(
            tj,
            6,
        ),


        "power_gain_vs_current": round(
            power_gain,
            6,
        ),

        "resource_gain_vs_current": round(
            resource_gain,
            6,
        ),

        "joint_change_vs_current": round(
            joint_change,
            6,
        ),

        "joint_loss_vs_weaker_individual": round(
            interaction_loss,
            6,
        ),

        "conflict_severity_percent": round(
            severity * 100.0,
            4,
        ),

        "indirect_conflict": (
            indirect_conflict
        ),


        # ----------------------------------------------------
        # Energy evidence
        # ----------------------------------------------------

        "E0": round(
            e0,
            6,
        ),

        "EP": round(
            ep,
            6,
        ),

        "ER": round(
            er,
            6,
        ),

        "EJ": round(
            ej,
            6,
        ),

        "power_energy_change_vs_current": round(
            ep - e0,
            6,
        ),

        "resource_energy_change_vs_current": round(
            er - e0,
            6,
        ),

        "joint_energy_change_vs_current": round(
            ej - e0,
            6,
        ),
    }


# ============================================================
# PROPOSAL CHANGE SUMMARY
# ============================================================

def summarize_power_changes(
    current_power,
    power_proposal,
):
    """
    Summarize the Power Agent's first-round control change.

    Gemini receives descriptive information about the
    proposal but does not generate radio values itself.
    """

    changed_bs = []

    increased_bs = []

    decreased_bs = []


    for bs in sorted(
        current_power.keys()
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


        changed_bs.append(
            bs
        )


        if (
            proposed_value
            > current_value
        ):

            increased_bs.append(
                bs
            )

        else:

            decreased_bs.append(
                bs
            )


    return {
        "changed_bs_count": len(
            changed_bs
        ),

        "changed_bs": (
            changed_bs
        ),

        "power_increase_count": len(
            increased_bs
        ),

        "power_decrease_count": len(
            decreased_bs
        ),
    }


def summarize_resource_changes(
    current_allocation,
    resource_proposal,
):
    """
    Summarize the Resource Agent's first-round RBG changes.
    """

    changed_rbgs = []


    for rbg in sorted(
        current_allocation.keys()
    ):

        if (
            current_allocation[
                rbg
            ]
            != resource_proposal[
                rbg
            ]
        ):

            changed_rbgs.append(
                rbg
            )


    return {
        "changed_rbg_count": len(
            changed_rbgs
        ),

        "changed_rbgs": (
            changed_rbgs
        ),
    }


# ============================================================
# CONTEXT BUILDER
# ============================================================

def build_mitigation_context(
    interaction_results,
    current_power,
    power_proposal,
    current_allocation,
    resource_proposal,
    operator_priority="balanced",
    throughput_trend="unknown",
):
    """
    Build the bounded supervisory context supplied to Gemini.

    Throughput remains the primary interaction/safety KPI.

    Energy is included only as a secondary policy-selection
    signal.
    """

    context = {

        "interaction": (
            calculate_interaction_summary(
                interaction_results
            )
        ),


        "power_change": (
            summarize_power_changes(
                current_power=(
                    current_power
                ),
                power_proposal=(
                    power_proposal
                ),
            )
        ),


        "resource_change": (
            summarize_resource_changes(
                current_allocation=(
                    current_allocation
                ),
                resource_proposal=(
                    resource_proposal
                ),
            )
        ),


        "operator_intent": {
            "priority": (
                operator_priority
            ),
        },


        "throughput_trend": (
            throughput_trend
        ),


        "available_policies": list(
            AVAILABLE_POLICIES.keys()
        ),


        "policy_definitions": deepcopy(
            AVAILABLE_POLICIES
        ),


        "available_strategies": (
            get_strategy_names()
        ),


        "strategy_definitions": (
            get_available_strategies()
        ),
    }


    validate_mitigation_context(
        context
    )


    return context


# ============================================================
# VALIDATION
# ============================================================

def validate_mitigation_context(
    context,
):
    """
    Validate all information before Gemini can receive it.
    """

    required_sections = {
        "interaction",
        "power_change",
        "resource_change",
        "operator_intent",
        "throughput_trend",
        "available_policies",
        "policy_definitions",
        "available_strategies",
        "strategy_definitions",
    }


    missing_sections = (
        required_sections
        - set(
            context
        )
    )


    if missing_sections:

        raise MitigationContextError(
            "Mitigation context missing sections: "
            f"{sorted(missing_sections)}"
        )


    # --------------------------------------------------------
    # Interaction evidence
    # --------------------------------------------------------

    required_interaction_fields = {
        "T0",
        "TP",
        "TR",
        "TJ",
        "power_gain_vs_current",
        "resource_gain_vs_current",
        "joint_change_vs_current",
        "joint_loss_vs_weaker_individual",
        "conflict_severity_percent",
        "indirect_conflict",
        "E0",
        "EP",
        "ER",
        "EJ",
        "power_energy_change_vs_current",
        "resource_energy_change_vs_current",
        "joint_energy_change_vs_current",
    }


    missing_interaction = (
        required_interaction_fields
        - set(
            context[
                "interaction"
            ]
        )
    )


    if missing_interaction:

        raise MitigationContextError(
            "Interaction summary missing fields: "
            f"{sorted(missing_interaction)}"
        )


    numeric_fields = [
        "T0",
        "TP",
        "TR",
        "TJ",
        "power_gain_vs_current",
        "resource_gain_vs_current",
        "joint_change_vs_current",
        "joint_loss_vs_weaker_individual",
        "conflict_severity_percent",
        "E0",
        "EP",
        "ER",
        "EJ",
        "power_energy_change_vs_current",
        "resource_energy_change_vs_current",
        "joint_energy_change_vs_current",
    ]


    for field in numeric_fields:

        if not isinstance(
            context[
                "interaction"
            ][
                field
            ],
            (int, float),
        ):

            raise MitigationContextError(
                f"Interaction field '{field}' "
                "must be numeric."
            )


    if not isinstance(
        context[
            "interaction"
        ][
            "indirect_conflict"
        ],
        bool,
    ):

        raise MitigationContextError(
            "'indirect_conflict' must be boolean."
        )


    # --------------------------------------------------------
    # Operator intent
    # --------------------------------------------------------

    priority = (
        context[
            "operator_intent"
        ].get(
            "priority"
        )
    )


    if (
        priority
        not in VALID_PRIORITIES
    ):

        raise MitigationContextError(
            "Invalid operator priority: "
            f"{priority}. "
            "Allowed values: "
            f"{sorted(VALID_PRIORITIES)}"
        )


    # --------------------------------------------------------
    # Throughput trend
    # --------------------------------------------------------

    throughput_trend = (
        context[
            "throughput_trend"
        ]
    )


    if (
        throughput_trend
        not in VALID_THROUGHPUT_TRENDS
    ):

        raise MitigationContextError(
            "Invalid throughput trend: "
            f"{throughput_trend}. "
            "Allowed values: "
            f"{sorted(VALID_THROUGHPUT_TRENDS)}"
        )


    # --------------------------------------------------------
    # Policy vocabulary
    # --------------------------------------------------------

    expected_policies = set(
        AVAILABLE_POLICIES.keys()
    )


    supplied_policies = set(
        context[
            "available_policies"
        ]
    )


    if (
        supplied_policies
        != expected_policies
    ):

        raise MitigationContextError(
            "Available policies do not match "
            "the validated policy set."
        )


    # --------------------------------------------------------
    # Strategy vocabulary
    # --------------------------------------------------------

    expected_strategies = set(
        get_strategy_names()
    )


    supplied_strategies = set(
        context[
            "available_strategies"
        ]
    )


    if (
        supplied_strategies
        != expected_strategies
    ):

        raise MitigationContextError(
            "Available mitigation strategies "
            "do not match the validated strategy set."
        )


    return True