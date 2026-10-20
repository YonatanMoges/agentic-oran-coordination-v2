# mitigation_strategies.py
#
# Bounded mitigation-strategy interface for the
# negotiation-augmented agentic O-RAN coordinator.
#
# Gemini is allowed to choose ONLY one of the strategies
# defined here.
#
# Gemini does NOT directly output:
#   - BS power values
#   - RBG assignments
#   - UE assignments
#   - throughput thresholds
#
# Deterministic code will later translate the selected
# strategy into radio-level candidate actions.
#
# The unchanged throughput feasibility rule remains:
#
#       T(candidate) >= T0
#
# Therefore the LLM may influence WHAT the system tries,
# but not WHAT the system considers safe.


from copy import deepcopy


# ============================================================
# VALIDATED MITIGATION STRATEGIES
# ============================================================

MITIGATION_STRATEGIES = {

    "retain_original": {
        "description": (
            "Reject both first-round proposals and retain "
            "the currently active configuration."
        ),

        "purpose": (
            "Use when neither proposal should be preferred "
            "or when a conservative fallback is appropriate."
        ),
    },


    "prefer_power": {
        "description": (
            "Prefer the Power Agent's first-round proposal "
            "while keeping the current Resource allocation."
        ),

        "purpose": (
            "Preserve the Power Agent's requested action "
            "when it provides the more appropriate safe "
            "resolution."
        ),
    },


    "prefer_resource": {
        "description": (
            "Prefer the Resource Agent's first-round proposal "
            "while keeping the current Power configuration."
        ),

        "purpose": (
            "Preserve the Resource Agent's requested action "
            "when it provides the more appropriate safe "
            "resolution."
        ),
    },


    "moderate_power": {
        "description": (
            "Request bounded second-round moderation of "
            "changed Power controls while preserving the "
            "Resource Agent's proposal."
        ),

        "purpose": (
            "Search for a safe intermediate Power action "
            "when the full Power proposal contributes to "
            "a harmful interaction."
        ),
    },


    "moderate_resource": {
        "description": (
            "Request bounded second-round moderation of "
            "the Resource Agent's changed RBG assignments "
            "while preserving the Power Agent's proposal."
        ),

        "purpose": (
            "Search for a safe partial Resource concession "
            "when the full Resource proposal contributes "
            "to a harmful interaction."
        ),
    },


    "revise_both": {
        "description": (
            "Request bounded second-round revisions from "
            "both Power and Resource control dimensions."
        ),

        "purpose": (
            "Explore coordinated concessions when neither "
            "single-agent revision appears sufficient."
        ),
    },
}


# ============================================================
# DEFAULT FALLBACK
# ============================================================

DEFAULT_MITIGATION_STRATEGY = (
    "retain_original"
)


# ============================================================
# HELPERS
# ============================================================

def get_available_strategies():
    """
    Return a copy of the complete validated strategy set.
    """

    return deepcopy(
        MITIGATION_STRATEGIES
    )


def get_strategy_names():
    """
    Return only the allowed strategy names.
    """

    return list(
        MITIGATION_STRATEGIES.keys()
    )


def validate_strategy_name(
    strategy_name,
):
    """
    Return True only if the requested strategy is one of
    the explicitly validated mitigation strategies.
    """

    return (
        strategy_name
        in MITIGATION_STRATEGIES
    )


def get_strategy_definition(
    strategy_name,
):
    """
    Return one validated strategy definition.

    Raise ValueError for unsupported strategies.
    """

    if not validate_strategy_name(
        strategy_name
    ):
        raise ValueError(
            "Unsupported mitigation strategy: "
            f"{strategy_name}. "
            "Allowed strategies: "
            f"{get_strategy_names()}"
        )

    return deepcopy(
        MITIGATION_STRATEGIES[
            strategy_name
        ]
    )


def create_fallback_strategy(
    reason,
):
    """
    Create a deterministic fallback decision.

    This will be used later when:
      - Gemini is unavailable,
      - Gemini returns invalid output,
      - Gemini invents an unsupported strategy,
      - validation rejects the response.

    The fallback itself does not execute anything.
    """

    return {
        "selected_strategy": (
            DEFAULT_MITIGATION_STRATEGY
        ),

        "reason": (
            reason
        ),

        "used_fallback": True,
    }


# ============================================================
# STRATEGY DECISION VALIDATION
# ============================================================

def validate_strategy_decision(
    decision,
):
    """
    Validate the basic structure of a future Gemini
    mitigation decision.

    Expected format:

        {
            "diagnosis": "...",
            "selected_strategy": "moderate_power",
            "reason": "...",
            "confidence": 0.85
        }

    This function performs structural validation only.

    Radio-level safety is handled later by the deterministic
    coordinator.
    """

    if not isinstance(
        decision,
        dict,
    ):
        return False


    required_fields = [
        "diagnosis",
        "selected_strategy",
        "reason",
        "confidence",
    ]


    for field in required_fields:

        if field not in decision:
            return False


    if not isinstance(
        decision[
            "diagnosis"
        ],
        str,
    ):
        return False


    if not isinstance(
        decision[
            "reason"
        ],
        str,
    ):
        return False


    if not validate_strategy_name(
        decision[
            "selected_strategy"
        ]
    ):
        return False


    confidence = (
        decision[
            "confidence"
        ]
    )


    if not isinstance(
        confidence,
        (int, float),
    ):
        return False


    if not (
        0.0
        <= confidence
        <= 1.0
    ):
        return False


    return True