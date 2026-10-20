# agentic_coordination_v2_2.py
#
# Preview-aware agentic orchestration for V2.2.
#
# Architecture:
#
#   Independent Power / Resource proposals
#               ↓
#   Same-state interaction evaluation
#               ↓
#   Confirmed indirect conflict
#               ↓
#   Deterministic bounded strategy preview
#               ↓
#   Gemini supervisory decision
#       - selected policy
#       - selected mitigation strategy
#               ↓
#   Deterministic candidate generation
#               ↓
#   Hard throughput feasibility:
#
#           T(candidate) >= T0
#
#               ↓
#   Final deterministic radio action
#
# Gemini never produces raw power values, RBG assignments,
# or safety thresholds.


from coordination import (
    evaluate_interaction,
    classify_interaction,
    proposed_coordination,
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


# ============================================================
# MAIN PREVIEW-AWARE AGENTIC COORDINATOR
# ============================================================

def preview_aware_agentic_coordination(
    env,
    current_power,
    current_allocation,
    power_proposal,
    resource_proposal,
    operator_priority="balanced",
    throughput_trend="stable",
):
    """
    Execute the complete preview-aware V2.2 coordination
    pipeline.

    Gemini is invoked only for confirmed indirect conflicts.

    For all other interaction classes, the validated
    deterministic coordinator is used directly.

    Returns:

        final_power
        final_allocation
        log
    """

    # --------------------------------------------------------
    # STEP 1:
    # SAME-STATE INTERACTION EVALUATION
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # STRUCTURED AGENT MESSAGES
    # --------------------------------------------------------

    power_message = {
        "agent": "PowerAgent",
        "proposal": power_proposal,
    }


    resource_message = {
        "agent": "ResourceAgent",
        "proposal": resource_proposal,
    }


    # --------------------------------------------------------
    # STEP 2:
    # ONLY CONFIRMED INDIRECT CONFLICTS REQUIRE AGENTIC
    # MITIGATION.
    #
    # Everything else stays on the validated deterministic
    # path.
    # --------------------------------------------------------

    if (
        classification
        != "indirect_conflict"
    ):

        (
            final_power,
            final_allocation,
            deterministic_log,

        ) = proposed_coordination(
            power_message=power_message,
            resource_message=resource_message,
            env=env,
            current_power=current_power,
            current_allocation=current_allocation,
        )


        log = {
            "coordination_type": (
                "deterministic_non_conflict"
            ),

            "classification": (
                classification
            ),

            "gemini_invoked": False,

            "operator_priority": (
                operator_priority
            ),

            "throughput_trend": (
                throughput_trend
            ),

            "interaction": (
                interaction
            ),

            "deterministic_log": (
                deterministic_log
            ),
        }


        return (
            final_power,
            final_allocation,
            log,
        )


    # --------------------------------------------------------
    # STEP 3:
    # HARD SAFETY BASELINE
    # --------------------------------------------------------

    baseline_throughput = (
        interaction[
            "original"
        ][
            "throughput"
        ]
    )


    # --------------------------------------------------------
    # STEP 4:
    # DETERMINISTIC STRATEGY PREVIEW
    # --------------------------------------------------------

    strategy_preview = (
        build_strategy_preview(
            env=env,
            current_power=current_power,
            power_proposal=power_proposal,
            current_allocation=current_allocation,
            resource_proposal=resource_proposal,
            baseline_throughput=baseline_throughput,
        )
    )


    # --------------------------------------------------------
    # STEP 5:
    # BUILD BOUNDED SUPERVISORY CONTEXT
    # --------------------------------------------------------

    context = (
        build_mitigation_context(
            interaction_results=interaction,
            current_power=current_power,
            power_proposal=power_proposal,
            current_allocation=current_allocation,
            resource_proposal=resource_proposal,
            operator_priority=operator_priority,
            throughput_trend=throughput_trend,
        )
    )


    context[
        "strategy_preview"
    ] = (
        strategy_preview
    )


    # --------------------------------------------------------
    # STEP 6:
    # GEMINI SELECTS:
    #
    #   - policy
    #   - bounded mitigation strategy
    #
    # It does NOT select radio parameters.
    # --------------------------------------------------------

    (
        supervisory_decision,
        supervisor_metadata,

    ) = select_mitigation_with_llm(
        context
    )


    # --------------------------------------------------------
    # STEP 7:
    # FINAL DETERMINISTIC EXECUTION
    # --------------------------------------------------------

    (
        final_power,
        final_allocation,
        coordination_log,

    ) = coordinate_with_mitigation(

        supervisory_decision=(
            supervisory_decision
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
    # STEP 8:
    # COMBINED EXPERIMENT / PAPER LOG
    # --------------------------------------------------------

    log = {

        "coordination_type": (
            coordination_log[
                "coordination_type"
            ]
        ),

        "classification": (
            classification
        ),

        "gemini_invoked": True,

        "operator_priority": (
            operator_priority
        ),

        "throughput_trend": (
            throughput_trend
        ),

        "interaction": (
            interaction
        ),

        "strategy_preview": (
            strategy_preview
        ),

        "supervisory_decision": (
            supervisory_decision
        ),

        "supervisor_metadata": (
            supervisor_metadata
        ),

        "coordination_log": (
            coordination_log
        ),
    }


    return (
        final_power,
        final_allocation,
        log,
    )