# agentic_supervisor.py

from copy import deepcopy


AVAILABLE_POLICIES = {
    "original": {
        "throughput_weight": 1.0,
        "interference_weight": 1.0,
        "energy_weight": 0.8,
        "delay_weight": 0.0,
        "fairness_weight": 0.0,
    },
    "moderate_delay_aware": {
        "throughput_weight": 1.0,
        "interference_weight": 1.0,
        "energy_weight": 0.8,
        "delay_weight": 1.0,
        "fairness_weight": 0.0,
    },
    "strong_delay_aware": {
        "throughput_weight": 1.0,
        "interference_weight": 1.0,
        "energy_weight": 0.8,
        "delay_weight": 2.0,
        "fairness_weight": 0.0,
    },
}


DEFAULT_POLICY = "moderate_delay_aware"

VALID_TRENDS = {
    "rising",
    "falling",
    "stable",
    "unknown",
}


class SupervisorValidationError(ValueError):
    """
    Raised when the supervisor receives an invalid context.
    """


def build_supervisor_context(
    operator_intent,
    recent_kpis,
    trends,
    current_policy=DEFAULT_POLICY,
    available_policies=None,
):
    """
    Build and validate the context provided to the supervisor.

    The same context structure can later be serialized and sent
    to an LLM without changing the surrounding architecture.
    """

    context = {
        "operator_intent": deepcopy(operator_intent),
        "recent_kpis": deepcopy(recent_kpis),
        "trends": deepcopy(trends),
        "current_policy": current_policy,
        "available_policies": (
            list(available_policies)
            if available_policies is not None
            else list(AVAILABLE_POLICIES.keys())
        ),
    }

    validate_context(context)

    return context


def validate_context(context):
    """
    Validate supervisor input before making a policy decision.
    """

    required_sections = {
        "operator_intent",
        "recent_kpis",
        "trends",
        "current_policy",
        "available_policies",
    }

    missing_sections = required_sections - set(context)

    if missing_sections:
        raise SupervisorValidationError(
            "Supervisor context is missing sections: "
            f"{sorted(missing_sections)}"
        )

    required_kpis = {
        "throughput",
        "interference",
        "energy",
        "delay",
        "fairness",
    }

    missing_kpis = (
        required_kpis
        - set(context["recent_kpis"])
    )

    if missing_kpis:
        raise SupervisorValidationError(
            "Supervisor context is missing KPIs: "
            f"{sorted(missing_kpis)}"
        )

    for name in required_kpis:
        value = context["recent_kpis"][name]

        if not isinstance(value, (int, float)):
            raise SupervisorValidationError(
                f"KPI '{name}' must be numeric."
            )

    if not isinstance(
        context["available_policies"],
        list,
    ):
        raise SupervisorValidationError(
            "'available_policies' must be a list."
        )

    if not context["available_policies"]:
        raise SupervisorValidationError(
            "'available_policies' cannot be empty."
        )

    unknown_policies = (
        set(context["available_policies"])
        - set(AVAILABLE_POLICIES)
    )

    if unknown_policies:
        raise SupervisorValidationError(
            "Unknown available policies: "
            f"{sorted(unknown_policies)}"
        )

    if (
        context["current_policy"]
        not in context["available_policies"]
    ):
        raise SupervisorValidationError(
            "Current policy must be included in "
            "'available_policies'."
        )

    for metric, trend in context["trends"].items():
        if trend not in VALID_TRENDS:
            raise SupervisorValidationError(
                f"Invalid trend '{trend}' for '{metric}'."
            )

    intent = context["operator_intent"]

    for optional_limit in (
        "max_interference",
        "max_energy",
        "max_delay",
    ):
        if optional_limit in intent:
            value = intent[optional_limit]

            if not isinstance(value, (int, float)):
                raise SupervisorValidationError(
                    f"Intent value '{optional_limit}' "
                    "must be numeric."
                )


def validate_supervisor_decision(
    decision,
    available_policies,
):
    """
    Validate a deterministic or future LLM supervisor response.
    """

    required_fields = {
        "diagnosis",
        "selected_policy",
        "reason",
        "confidence",
        "review_after_steps",
    }

    if not isinstance(decision, dict):
        return False

    if not required_fields.issubset(decision):
        return False

    if (
        decision["selected_policy"]
        not in available_policies
    ):
        return False

    confidence = decision["confidence"]

    if (
        not isinstance(confidence, (int, float))
        or confidence < 0.0
        or confidence > 1.0
    ):
        return False

    review_after_steps = decision[
        "review_after_steps"
    ]

    if (
        not isinstance(review_after_steps, int)
        or review_after_steps <= 0
    ):
        return False

    if not isinstance(decision["diagnosis"], str):
        return False

    if not isinstance(decision["reason"], str):
        return False

    return True


def create_fallback_decision(
    reason,
    available_policies,
):
    """
    Return a safe deterministic fallback decision.
    """

    fallback_policy = DEFAULT_POLICY

    if fallback_policy not in available_policies:
        fallback_policy = available_policies[0]

    return {
        "diagnosis": (
            "Supervisor output was invalid or unavailable."
        ),
        "selected_policy": fallback_policy,
        "reason": reason,
        "confidence": 0.50,
        "review_after_steps": 10,
        "used_fallback": True,
    }


def select_policy(context):
    """
    Deterministic supervisory policy selector.

    This is a mock implementation of the future Non-RT
    agentic supervisor. It uses KPI values, KPI trends,
    operator limits, and the current policy to choose among
    validated coordination policies.

    Decision order:
    1. Protect hard interference and energy constraints.
    2. Respond to severe or rising delay.
    3. Preserve the current policy under stable conditions.
    """

    validate_context(context)

    kpis = context["recent_kpis"]
    trends = context["trends"]
    intent = context["operator_intent"]
    current_policy = context["current_policy"]
    available = context["available_policies"]

    interference = kpis["interference"]
    energy = kpis["energy"]
    delay = kpis["delay"]

    interference_trend = trends.get(
        "interference",
        "unknown",
    )

    energy_trend = trends.get(
        "energy",
        "unknown",
    )

    delay_trend = trends.get(
        "delay",
        "unknown",
    )

    max_interference = intent.get(
        "max_interference",
        float("inf"),
    )

    max_energy = intent.get(
        "max_energy",
        float("inf"),
    )

    max_delay = intent.get(
        "max_delay",
        float("inf"),
    )

    priority = intent.get(
        "priority",
        "balanced_qos",
    )

    # Safety-first rule:
    # If interference or energy exceeds the operator limit,
    # choose the original energy-aware policy.
    if (
        interference > max_interference
        or energy > max_energy
        or interference_trend == "rising"
        and interference >= 0.9 * max_interference
        or energy_trend == "rising"
        and energy >= 0.9 * max_energy
    ):
        decision = {
            "diagnosis": (
                "Energy or interference is at or above "
                "the acceptable operating limit."
            ),
            "selected_policy": "original",
            "reason": (
                "The original policy places the strongest "
                "emphasis on reducing interference and energy."
            ),
            "confidence": 0.92,
            "review_after_steps": 10,
            "used_fallback": False,
        }

    # Severe delay:
    # Use strong delay awareness only when sufficient energy
    # and interference headroom remain.
    elif (
        delay > max_delay
        and delay_trend == "rising"
        and interference < 0.75 * max_interference
        and energy < 0.75 * max_energy
    ):
        decision = {
            "diagnosis": (
                "Delay exceeds the operator target and "
                "continues to rise, while resource headroom "
                "is still available."
            ),
            "selected_policy": (
                "strong_delay_aware"
            ),
            "reason": (
                "Stronger delay weighting can retain higher "
                "power actions and increase the service rate."
            ),
            "confidence": 0.88,
            "review_after_steps": 10,
            "used_fallback": False,
        }

    # Moderate delay pressure:
    elif (
        delay_trend == "rising"
        or delay > 0.8 * max_delay
        or priority in {
            "latency",
            "delay",
            "low_latency",
        }
    ):
        decision = {
            "diagnosis": (
                "Delay is elevated or trending upward, "
                "but the network is not in a severe "
                "constraint violation."
            ),
            "selected_policy": (
                "moderate_delay_aware"
            ),
            "reason": (
                "The moderate policy improves delay while "
                "limiting the additional energy and "
                "interference cost."
            ),
            "confidence": 0.84,
            "review_after_steps": 20,
            "used_fallback": False,
        }

    # Stable network:
    # Avoid unnecessary switching.
    else:
        decision = {
            "diagnosis": (
                "Network KPIs are stable and no urgent "
                "constraint violation is present."
            ),
            "selected_policy": current_policy,
            "reason": (
                "The current policy is retained to avoid "
                "unnecessary policy switching."
            ),
            "confidence": 0.78,
            "review_after_steps": 20,
            "used_fallback": False,
        }

    if not validate_supervisor_decision(
        decision,
        available,
    ):
        return create_fallback_decision(
            reason=(
                "The selected policy was unavailable or "
                "the supervisor decision failed validation."
            ),
            available_policies=available,
        )

    return decision


def apply_policy_to_coordination(
    policy_name,
    coordination_module,
):
    """
    Apply the selected policy to the existing coordination
    module.

    Passing the module as an argument avoids importing
    coordination.py here and reduces circular-import risk.
    """

    if policy_name not in AVAILABLE_POLICIES:
        raise ValueError(
            f"Unknown policy: {policy_name}"
        )

    settings = AVAILABLE_POLICIES[
        policy_name
    ]

    coordination_module.THROUGHPUT_WEIGHT = (
        settings["throughput_weight"]
    )

    coordination_module.INTERFERENCE_WEIGHT = (
        settings["interference_weight"]
    )

    coordination_module.ENERGY_WEIGHT = (
        settings["energy_weight"]
    )

    coordination_module.DELAY_WEIGHT = (
        settings["delay_weight"]
    )

    coordination_module.FAIRNESS_WEIGHT = (
        settings["fairness_weight"]
    )

    return deepcopy(settings)


def create_decision_record(
    step,
    context,
    decision,
):
    """
    Create an auditable record of one supervisory decision.
    """

    return {
        "step": step,
        "current_policy": context[
            "current_policy"
        ],
        "selected_policy": decision[
            "selected_policy"
        ],
        "policy_changed": (
            context["current_policy"]
            != decision["selected_policy"]
        ),
        "diagnosis": decision["diagnosis"],
        "reason": decision["reason"],
        "confidence": decision["confidence"],
        "review_after_steps": decision[
            "review_after_steps"
        ],
        "used_fallback": decision.get(
            "used_fallback",
            False,
        ),
        "recent_kpis": deepcopy(
            context["recent_kpis"]
        ),
        "trends": deepcopy(
            context["trends"]
        ),
        "operator_intent": deepcopy(
            context["operator_intent"]
        ),
    }
def validate_decision_against_context(
    decision,
    context,
):
    """
    Check whether a structurally valid supervisor decision
    is semantically safe for the current network context.

    Returns:
        (is_safe, reason)
    """

    selected_policy = decision[
        "selected_policy"
    ]

    kpis = context[
        "recent_kpis"
    ]

    intent = context[
        "operator_intent"
    ]

    max_interference = intent.get(
        "max_interference"
    )

    max_energy = intent.get(
        "max_energy"
    )

    interference = kpis[
        "interference"
    ]

    energy = kpis[
        "energy"
    ]

    # Strong delay-aware control may accept additional
    # interference/energy and should therefore be blocked
    # when safety headroom is already exhausted.
    if selected_policy == "strong_delay_aware":

        if (
            max_interference is not None
            and interference >= max_interference
        ):
            return (
                False,
                (
                    "strong_delay_aware rejected because "
                    "interference is already at or above "
                    "the operator safety limit."
                ),
            )

        if (
            max_energy is not None
            and energy >= max_energy
        ):
            return (
                False,
                (
                    "strong_delay_aware rejected because "
                    "energy is already at or above "
                    "the operator safety limit."
                ),
            )

    return (
        True,
        "Decision is semantically safe.",
    )