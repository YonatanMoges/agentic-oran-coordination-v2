# agentic_supervisor.py
#
# V2 Non-RT supervisory policy layer.
#
# The supervisor does NOT directly control:
#   - BS transmit power
#   - RBG allocation
#   - UE assignment
#
# It selects one validated coordination policy.
#
# The selected policy supplies throughput/power preference
# weights to the Near-RT V2 coordination engine.
#
# Conflict detection and throughput feasibility remain
# inside coordination.py and cannot be bypassed by the
# supervisor.


from copy import deepcopy


# ============================================================
# VALIDATED V2 POLICIES
# ============================================================

AVAILABLE_POLICIES = {

    "energy_aware": {
        "throughput_weight": 0.60,
        "energy_weight": 0.40,
        "description": (
            "Favors lower transmit-power cost while preserving "
            "the coordinator's throughput-feasibility constraint."
        ),
    },

    "balanced": {
        "throughput_weight": 0.70,
        "energy_weight": 0.30,
        "description": (
            "Default balanced V2 trade-off between throughput "
            "and transmit-power cost."
        ),
    },

    "throughput_focused": {
        "throughput_weight": 0.90,
        "energy_weight": 0.10,
        "description": (
            "Places stronger preference on throughput and may "
            "accept a higher-power feasible candidate."
        ),
    },
}


DEFAULT_POLICY = "balanced"


VALID_TRENDS = {
    "rising",
    "falling",
    "stable",
    "unknown",
}


class SupervisorValidationError(ValueError):
    """
    Raised when the supervisor receives invalid context.
    """


# ============================================================
# CONTEXT
# ============================================================

def build_supervisor_context(
    operator_intent,
    recent_kpis,
    trends,
    current_policy=DEFAULT_POLICY,
    available_policies=None,
):
    """
    Build the bounded context supplied to either the
    deterministic supervisor or Gemini.
    """

    context = {
        "operator_intent": deepcopy(
            operator_intent
        ),

        "recent_kpis": deepcopy(
            recent_kpis
        ),

        "trends": deepcopy(
            trends
        ),

        "current_policy": (
            current_policy
        ),

        "available_policies": (
            list(available_policies)
            if available_policies is not None
            else list(
                AVAILABLE_POLICIES.keys()
            )
        ),
    }

    validate_context(
        context
    )

    return context


def validate_context(context):
    """
    Validate supervisory input before a policy decision.
    """

    required_sections = {
        "operator_intent",
        "recent_kpis",
        "trends",
        "current_policy",
        "available_policies",
    }

    missing_sections = (
        required_sections
        - set(context)
    )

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
        - set(
            context["recent_kpis"]
        )
    )

    if missing_kpis:
        raise SupervisorValidationError(
            "Supervisor context is missing KPIs: "
            f"{sorted(missing_kpis)}"
        )


    for name in required_kpis:

        value = (
            context["recent_kpis"][name]
        )

        if not isinstance(
            value,
            (int, float),
        ):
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


    if not context[
        "available_policies"
    ]:
        raise SupervisorValidationError(
            "'available_policies' cannot be empty."
        )


    unknown_policies = (
        set(
            context[
                "available_policies"
            ]
        )
        - set(
            AVAILABLE_POLICIES
        )
    )

    if unknown_policies:
        raise SupervisorValidationError(
            "Unknown available policies: "
            f"{sorted(unknown_policies)}"
        )


    if (
        context["current_policy"]
        not in context[
            "available_policies"
        ]
    ):
        raise SupervisorValidationError(
            "Current policy must be included in "
            "'available_policies'."
        )


    for metric, trend in (
        context["trends"].items()
    ):

        if trend not in VALID_TRENDS:
            raise SupervisorValidationError(
                f"Invalid trend '{trend}' "
                f"for '{metric}'."
            )


    intent = (
        context["operator_intent"]
    )

    for optional_limit in (
        "max_interference",
        "max_energy",
        "max_delay",
    ):

        if optional_limit in intent:

            value = intent[
                optional_limit
            ]

            if not isinstance(
                value,
                (int, float),
            ):
                raise SupervisorValidationError(
                    f"Intent value "
                    f"'{optional_limit}' "
                    "must be numeric."
                )


# ============================================================
# DECISION VALIDATION
# ============================================================

def validate_supervisor_decision(
    decision,
    available_policies,
):
    """
    Validate a deterministic or Gemini supervisor response.
    """

    required_fields = {
        "diagnosis",
        "selected_policy",
        "reason",
        "confidence",
        "review_after_steps",
    }

    if not isinstance(
        decision,
        dict,
    ):
        return False


    if not required_fields.issubset(
        decision
    ):
        return False


    if (
        decision["selected_policy"]
        not in available_policies
    ):
        return False


    confidence = (
        decision["confidence"]
    )

    if (
        not isinstance(
            confidence,
            (int, float),
        )
        or confidence < 0.0
        or confidence > 1.0
    ):
        return False


    review_after_steps = (
        decision[
            "review_after_steps"
        ]
    )

    if (
        not isinstance(
            review_after_steps,
            int,
        )
        or review_after_steps <= 0
    ):
        return False


    if not isinstance(
        decision["diagnosis"],
        str,
    ):
        return False


    if not isinstance(
        decision["reason"],
        str,
    ):
        return False


    return True


# ============================================================
# SAFE FALLBACK
# ============================================================

def create_fallback_decision(
    reason,
    available_policies,
):
    """
    Return a deterministic bounded fallback.

    The balanced V2 policy is the default fallback.
    """

    fallback_policy = (
        DEFAULT_POLICY
    )

    if (
        fallback_policy
        not in available_policies
    ):
        fallback_policy = (
            available_policies[0]
        )


    return {
        "diagnosis": (
            "Supervisor output was invalid "
            "or unavailable."
        ),

        "selected_policy": (
            fallback_policy
        ),

        "reason": reason,

        "confidence": 0.50,

        "review_after_steps": 10,

        "used_fallback": True,
    }


# ============================================================
# DETERMINISTIC REFERENCE SUPERVISOR
# ============================================================

def select_policy(context):
    """
    Deterministic reference supervisor.

    This is NOT the proposed Gemini supervisor.

    It provides a transparent fallback/reference policy
    selector using the same bounded policy set.

    General behavior:

      1. Energy/interference pressure
            -> energy_aware

      2. Explicit throughput priority or worsening service
         with available power/interference headroom
            -> throughput_focused

      3. Otherwise
            -> balanced / retain suitable current policy
    """

    validate_context(
        context
    )


    kpis = (
        context["recent_kpis"]
    )

    trends = (
        context["trends"]
    )

    intent = (
        context["operator_intent"]
    )

    current_policy = (
        context["current_policy"]
    )

    available = (
        context["available_policies"]
    )


    throughput = (
        kpis["throughput"]
    )

    interference = (
        kpis["interference"]
    )

    energy = (
        kpis["energy"]
    )


    throughput_trend = (
        trends.get(
            "throughput",
            "unknown",
        )
    )

    interference_trend = (
        trends.get(
            "interference",
            "unknown",
        )
    )

    energy_trend = (
        trends.get(
            "energy",
            "unknown",
        )
    )


    max_interference = (
        intent.get(
            "max_interference"
        )
    )

    max_energy = (
        intent.get(
            "max_energy"
        )
    )

    priority = (
        intent.get(
            "priority",
            "balanced",
        )
    )


    interference_pressure = (
        max_interference is not None
        and (
            interference
            >= max_interference
            or (
                interference_trend
                == "rising"
                and interference
                >= 0.90
                * max_interference
            )
        )
    )


    energy_pressure = (
        max_energy is not None
        and (
            energy
            >= max_energy
            or (
                energy_trend
                == "rising"
                and energy
                >= 0.90
                * max_energy
            )
        )
    )


    has_interference_headroom = (
        max_interference is None
        or interference
        < 0.80
        * max_interference
    )


    has_energy_headroom = (
        max_energy is None
        or energy
        < 0.80
        * max_energy
    )


    throughput_priority = (
        priority in {
            "throughput",
            "throughput_focused",
            "performance",
            "high_throughput",
        }
    )


    # --------------------------------------------------------
    # 1. Protect energy/interference headroom.
    # --------------------------------------------------------

    if (
        energy_pressure
        or interference_pressure
    ):

        selected_policy = (
            "energy_aware"
        )

        diagnosis = (
            "Energy or interference is at or near "
            "the configured operating limit."
        )

        reason = (
            "The energy-aware policy places more "
            "weight on transmit-power cost while the "
            "Near-RT coordinator continues enforcing "
            "throughput feasibility."
        )

        confidence = 0.92

        review_after_steps = 10


    # --------------------------------------------------------
    # 2. Favor throughput when requested or deteriorating,
    #    but only when operating headroom remains.
    # --------------------------------------------------------

    elif (
        (
            throughput_priority
            or throughput_trend
            == "falling"
        )
        and has_interference_headroom
        and has_energy_headroom
    ):

        selected_policy = (
            "throughput_focused"
        )

        diagnosis = (
            "Throughput is prioritized or showing "
            "deterioration while energy and "
            "interference headroom remain."
        )

        reason = (
            "The throughput-focused policy gives "
            "greater preference to higher-throughput "
            "feasible candidates."
        )

        confidence = 0.87

        review_after_steps = 10


    # --------------------------------------------------------
    # 3. Stable/balanced operation.
    # --------------------------------------------------------

    else:

        if (
            current_policy
            in available
            and current_policy
            == "balanced"
        ):
            selected_policy = (
                current_policy
            )
        else:
            selected_policy = (
                "balanced"
            )

        diagnosis = (
            "No strong energy, interference, or "
            "throughput pressure requires a more "
            "specialized policy."
        )

        reason = (
            "The balanced V2 policy provides the "
            "default throughput-power trade-off."
        )

        confidence = 0.80

        review_after_steps = 20


    decision = {
        "diagnosis": diagnosis,

        "selected_policy": (
            selected_policy
        ),

        "reason": reason,

        "confidence": confidence,

        "review_after_steps": (
            review_after_steps
        ),

        "used_fallback": False,
    }


    if not validate_supervisor_decision(
        decision,
        available,
    ):
        return create_fallback_decision(
            reason=(
                "The deterministic supervisor "
                "decision failed validation."
            ),
            available_policies=available,
        )


    return decision


# ============================================================
# POLICY SETTINGS
# ============================================================

def get_policy_settings(
    policy_name,
):
    """
    Return a copy of the selected V2 policy settings.

    IMPORTANT:
    This function does NOT modify coordination.py globals.
    """

    if (
        policy_name
        not in AVAILABLE_POLICIES
    ):
        raise ValueError(
            f"Unknown policy: "
            f"{policy_name}"
        )


    return deepcopy(
        AVAILABLE_POLICIES[
            policy_name
        ]
    )


def apply_policy_to_coordination(
    policy_name,
    coordination_module=None,
):
    """
    Backward-compatible policy application interface.

    V2 no longer mutates coordination-module globals.

    Instead, return the validated policy settings so the
    caller can explicitly pass:

        throughput_weight
        energy_weight

    into proposed_coordination().

    coordination_module is accepted only for compatibility
    with older experiment code.
    """

    return get_policy_settings(
        policy_name
    )


# ============================================================
# SEMANTIC SAFETY VALIDATION
# ============================================================

def validate_decision_against_context(
    decision,
    context,
):
    """
    Check whether a structurally valid supervisory decision
    is semantically appropriate for the current context.

    The supervisor cannot bypass the Near-RT throughput
    feasibility constraint.

    This layer additionally prevents a throughput-focused
    preference from being activated when energy or
    interference headroom is already exhausted.
    """

    selected_policy = (
        decision[
            "selected_policy"
        ]
    )

    kpis = (
        context[
            "recent_kpis"
        ]
    )

    intent = (
        context[
            "operator_intent"
        ]
    )


    max_interference = (
        intent.get(
            "max_interference"
        )
    )

    max_energy = (
        intent.get(
            "max_energy"
        )
    )


    interference = (
        kpis["interference"]
    )

    energy = (
        kpis["energy"]
    )


    if (
        selected_policy
        == "throughput_focused"
    ):

        if (
            max_interference
            is not None
            and interference
            >= max_interference
        ):
            return (
                False,
                (
                    "throughput_focused rejected "
                    "because interference is already "
                    "at or above the operator limit."
                ),
            )


        if (
            max_energy
            is not None
            and energy
            >= max_energy
        ):
            return (
                False,
                (
                    "throughput_focused rejected "
                    "because transmit-power cost is "
                    "already at or above the "
                    "operator limit."
                ),
            )


    return (
        True,
        "Decision is semantically safe.",
    )


# ============================================================
# AUDIT RECORD
# ============================================================

def create_decision_record(
    step,
    context,
    decision,
):
    """
    Create an auditable record of one supervisory decision.
    """

    selected_policy = (
        decision[
            "selected_policy"
        ]
    )

    settings = (
        get_policy_settings(
            selected_policy
        )
    )


    return {
        "step": step,

        "current_policy": (
            context[
                "current_policy"
            ]
        ),

        "selected_policy": (
            selected_policy
        ),

        "policy_changed": (
            context[
                "current_policy"
            ]
            != selected_policy
        ),

        "throughput_weight": (
            settings[
                "throughput_weight"
            ]
        ),

        "energy_weight": (
            settings[
                "energy_weight"
            ]
        ),

        "diagnosis": (
            decision["diagnosis"]
        ),

        "reason": (
            decision["reason"]
        ),

        "confidence": (
            decision["confidence"]
        ),

        "review_after_steps": (
            decision[
                "review_after_steps"
            ]
        ),

        "used_fallback": (
            decision.get(
                "used_fallback",
                False,
            )
        ),

        "recent_kpis": deepcopy(
            context[
                "recent_kpis"
            ]
        ),

        "trends": deepcopy(
            context[
                "trends"
            ]
        ),

        "operator_intent": deepcopy(
            context[
                "operator_intent"
            ]
        ),
    }