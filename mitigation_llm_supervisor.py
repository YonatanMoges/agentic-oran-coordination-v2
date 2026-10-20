# mitigation_llm_supervisor.py
#
# Gemini-based bounded mitigation supervisor.
#
# Gemini makes TWO supervisory decisions:
#
#   1. Which validated coordination policy should be used?
#
#      energy_aware
#      balanced
#      throughput_focused
#
#   2. Which validated mitigation strategy should be tried?
#
#      retain_original
#      prefer_power
#      prefer_resource
#      moderate_power
#      moderate_resource
#      revise_both
#
# Gemini does NOT directly control:
#
#   - BS transmit-power values
#   - RBG allocations
#   - UE assignments
#   - throughput safety thresholds
#
# Deterministic code remains responsible for:
#
#   - radio-level candidate generation
#   - candidate evaluation
#   - throughput feasibility
#   - final action selection
#
# Core principle:
#
#   Gemini can change what the system tries,
#   but it cannot change what the system considers safe.


import json
import os
import random
import time

from google import genai
from google.genai import types

from agentic_supervisor import (
    AVAILABLE_POLICIES,
)

from mitigation_context import (
    validate_mitigation_context,
)

from mitigation_strategies import (
    DEFAULT_MITIGATION_STRATEGY,
    get_strategy_names,
    validate_strategy_name,
)


# ============================================================
# GEMINI CONFIGURATION
# ============================================================

DEFAULT_MODEL = (
    "gemini-3.8-flash"
)

MAX_API_ATTEMPTS = 2

RETRY_BASE_SECONDS = 6.0


# ============================================================
# DEFAULT FALLBACK
# ============================================================

DEFAULT_POLICY = (
    "balanced"
)


def create_fallback_decision(
    reason,
):
    """
    Safe deterministic fallback if Gemini is unavailable
    or its output fails validation.

    The fallback does not directly execute anything.

    It simply returns:

        balanced
        +
        retain_original

    The deterministic coordination layer still performs
    final action evaluation.
    """

    return {
        "diagnosis": (
            "Gemini mitigation supervision was "
            "unavailable or invalid."
        ),

        "selected_policy": (
            DEFAULT_POLICY
        ),

        "selected_strategy": (
            DEFAULT_MITIGATION_STRATEGY
        ),

        "reason": (
            reason
        ),

        "confidence": 0.50,

        "used_fallback": True,
    }


# ============================================================
# SYSTEM PROMPT
# ============================================================

MITIGATION_SYSTEM_PROMPT = """
You are a bounded supervisory agent for an experimental
multi-agent O-RAN coordination system.

Two independently operating agents have already proposed:

- a Power control action;
- a Resource allocation action.

A deterministic coordination engine evaluates four
counterfactual outcomes:

T0:
    throughput under the current configuration.

TP:
    throughput when only the Power proposal is applied.

TR:
    throughput when only the Resource proposal is applied.

TJ:
    throughput when both proposals are applied together.

You are invoked for mitigation reasoning when their
interaction requires coordination.

Your role is supervisory.

You must make TWO bounded decisions:

1. Select ONE validated coordination policy.

2. Select ONE validated mitigation strategy.

You MUST NOT directly output:

- base-station transmit-power values;
- RBG allocations;
- UE assignments;
- new radio-level actions;
- new throughput thresholds.

The deterministic coordination engine generates and evaluates
the actual radio actions after your decision.

------------------------------------------------------------
VALIDATED POLICIES
------------------------------------------------------------

energy_aware

    Gives relatively greater preference to lower transmit-power
    cost among candidates that satisfy deterministic throughput
    feasibility.

balanced

    Uses the default trade-off between throughput and
    transmit-power cost.

throughput_focused

    Gives stronger preference to throughput among candidates
    that satisfy deterministic throughput feasibility.

------------------------------------------------------------
VALIDATED MITIGATION STRATEGIES
------------------------------------------------------------

retain_original

    Prefer retaining the currently active configuration.

prefer_power

    Preserve the Power Agent proposal while retaining the
    current Resource allocation.

prefer_resource

    Preserve the Resource Agent proposal while retaining the
    current Power configuration.

moderate_power

    Request bounded deterministic moderation of changed Power
    controls while preserving the Resource proposal.

moderate_resource

    Request bounded deterministic moderation of changed
    Resource assignments while preserving the Power proposal.

revise_both

    Request bounded deterministic revisions of both control
    dimensions.

------------------------------------------------------------
REASONING GUIDANCE
------------------------------------------------------------

Throughput is the primary conflict and feasibility KPI.

Energy is a secondary supervisory signal used when selecting
the coordination policy and judging trade-offs.

Use:

- T0, TP, TR, TJ;
- relative gains of the individual proposals;
- joint degradation;
- conflict severity;
- Power-change scale;
- Resource-change scale;
- energy effects;
- operator priority;
- throughput trend.

Do not assume that a numerical midpoint is automatically a
good compromise.

Do not assume that negotiation must always be used.

A full preference for one agent may be more appropriate than
a partial compromise.

If a bounded revision may preserve useful parts of both
agents' intentions, a moderation strategy may be appropriate.

The deterministic coordination engine will independently
enforce:

    T(candidate) >= T0

Your decision cannot override that rule.

Return only the structured response requested by the schema.
""".strip()


# ============================================================
# STRUCTURED OUTPUT SCHEMA
# ============================================================

DECISION_SCHEMA = {
    "type": "object",

    "properties": {

        "diagnosis": {
            "type": "string",
        },

        "selected_policy": {
            "type": "string",

            "enum": [
                "energy_aware",
                "balanced",
                "throughput_focused",
            ],
        },

        "selected_strategy": {
            "type": "string",

            "enum": [
                "retain_original",
                "prefer_power",
                "prefer_resource",
                "moderate_power",
                "moderate_resource",
                "revise_both",
            ],
        },

        "reason": {
            "type": "string",
        },

        "confidence": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
        },
    },

    "required": [
        "diagnosis",
        "selected_policy",
        "selected_strategy",
        "reason",
        "confidence",
    ],
}


# ============================================================
# PROMPT CONSTRUCTION
# ============================================================
def build_mitigation_prompt(
    context,
):
    """
    Convert validated mitigation context into the prompt
    supplied to Gemini.

    If a deterministic strategy preview is available,
    Gemini receives compact evidence describing what each
    bounded strategy can actually achieve.

    Gemini still does not receive authority to generate
    radio-level actions.
    """

    validate_mitigation_context(
        context
    )


    strategy_preview = (
        context.get(
            "strategy_preview"
        )
    )


    if (
        strategy_preview
        is None
    ):

        preview_section = (
            "No deterministic strategy preview "
            "was supplied."
        )

    else:

        preview_section = (
            json.dumps(
                strategy_preview[
                    "strategies"
                ],
                indent=2,
            )
        )


    return f"""
Evaluate the following confirmed multi-agent coordination
context.

THROUGHPUT AND ENERGY INTERACTION
{json.dumps(
    context["interaction"],
    indent=2,
)}

POWER PROPOSAL CHANGE SUMMARY
{json.dumps(
    context["power_change"],
    indent=2,
)}

RESOURCE PROPOSAL CHANGE SUMMARY
{json.dumps(
    context["resource_change"],
    indent=2,
)}

OPERATOR INTENT
{json.dumps(
    context["operator_intent"],
    indent=2,
)}

RECENT THROUGHPUT TREND
{context["throughput_trend"]}

AVAILABLE COORDINATION POLICIES
{json.dumps(
    context["policy_definitions"],
    indent=2,
)}

AVAILABLE MITIGATION STRATEGIES
{json.dumps(
    context["strategy_definitions"],
    indent=2,
)}

DETERMINISTIC STRATEGY PREVIEW
{preview_section}

The deterministic strategy preview reports what each
strategy's NATIVE candidate family can actually achieve.

Important interpretation:

- candidate_count:
    number of native deterministic candidates generated
    by that strategy.

- feasible_candidate_count:
    number satisfying the hard throughput condition:

        T(candidate) >= T0

- has_feasible_candidate:
    whether the strategy itself produces at least one
    throughput-feasible radio action.

- best_feasible_throughput:
    highest-throughput safe native action in the family.

- lowest_feasible_energy:
    lowest-energy safe native action in the family.

- best_by_policy:
    best safe native action when evaluated using each
    validated throughput-energy policy.

A strategy with no feasible native candidate should not
normally be selected.

When choosing both policy and strategy:

1. Interpret the operator's intent and throughput trend.
2. Select the validated policy that best represents that
   supervisory objective.
3. Examine the deterministic preview for that policy.
4. Select the mitigation strategy whose safe native outcome
   best supports the selected policy and current context.

Do not choose a more complicated mitigation strategy merely
because it exists.

If a simple strategy provides the best safe outcome under
the selected policy, prefer the simple strategy.

If moderation or joint revision provides a meaningfully
better safe trade-off, it may be selected.

Remember:

- Throughput is the hard feasibility KPI.
- Energy is a secondary optimization signal.
- The preview is deterministic evidence.
- Do not invent radio outcomes.
- Do not output radio-level values.
- Do not invent policies or strategies.
- The final deterministic coordinator independently
  re-evaluates safety and selects the final radio action.
""".strip()

# ============================================================
# GEMINI CLIENT
# ============================================================

def get_gemini_client():
    """
    Create Gemini client using GEMINI_API_KEY.
    """

    if not os.getenv(
        "GEMINI_API_KEY"
    ):

        raise RuntimeError(
            "GEMINI_API_KEY is not set "
            "in the environment."
        )


    return genai.Client()


# ============================================================
# API ERROR HANDLING
# ============================================================

def is_transient_503(
    error,
):
    """
    Detect temporary Gemini 503 / UNAVAILABLE errors.
    """

    error_code = getattr(
        error,
        "code",
        None,
    )


    error_text = (
        str(
            error
        ).upper()
    )


    return (
        error_code == 503
        or (
            "503" in error_text
            and "UNAVAILABLE"
            in error_text
        )
    )


# ============================================================
# STRUCTURAL DECISION VALIDATION
# ============================================================

def validate_mitigation_decision(
    decision,
    context,
):
    """
    Validate Gemini's bounded supervisory output.

    This does NOT evaluate radio-level safety.

    Radio safety remains the responsibility of the
    deterministic coordination engine.
    """

    if not isinstance(
        decision,
        dict,
    ):

        return False


    required_fields = {
        "diagnosis",
        "selected_policy",
        "selected_strategy",
        "reason",
        "confidence",
    }


    if not required_fields.issubset(
        decision
    ):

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


    selected_policy = (
        decision[
            "selected_policy"
        ]
    )


    if (
        selected_policy
        not in context[
            "available_policies"
        ]
    ):

        return False


    if (
        selected_policy
        not in AVAILABLE_POLICIES
    ):

        return False


    selected_strategy = (
        decision[
            "selected_strategy"
        ]
    )


    if not validate_strategy_name(
        selected_strategy
    ):

        return False


    if (
        selected_strategy
        not in context[
            "available_strategies"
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


# ============================================================
# SEMANTIC VALIDATION
# ============================================================

def validate_decision_against_context(
    decision,
    context,
):
    """
    Perform lightweight semantic validation.

    At this stage the Gemini mitigation supervisor should
    only be invoked for a confirmed indirect conflict.

    We intentionally avoid hard-coding detailed mitigation
    rules here because Gemini is supposed to provide the
    supervisory reasoning.

    Final radio-level safety is checked later.
    """

    interaction = (
        context[
            "interaction"
        ]
    )


    if not interaction[
        "indirect_conflict"
    ]:

        return (
            False,
            (
                "Mitigation supervisor was invoked "
                "without a confirmed indirect conflict."
            ),
        )


    selected_strategy = (
        decision[
            "selected_strategy"
        ]
    )


    # If Power did not change any BS, Power moderation would
    # have no meaningful control action to revise.
    if (
        selected_strategy
        == "moderate_power"
        and context[
            "power_change"
        ][
            "changed_bs_count"
        ] == 0
    ):

        return (
            False,
            (
                "moderate_power was selected but "
                "the Power proposal contains no "
                "changed BS controls."
            ),
        )


    # Likewise for Resource moderation.
    if (
        selected_strategy
        == "moderate_resource"
        and context[
            "resource_change"
        ][
            "changed_rbg_count"
        ] == 0
    ):

        return (
            False,
            (
                "moderate_resource was selected but "
                "the Resource proposal contains no "
                "changed RBG assignments."
            ),
        )


    return (
        True,
        "Decision passed semantic validation.",
    )


# ============================================================
# GEMINI MITIGATION SUPERVISOR
# ============================================================

def select_mitigation_with_llm(
    context,
    model=DEFAULT_MODEL,
):
    """
    Ask Gemini to select:

        - one validated policy;
        - one validated mitigation strategy.

    Safety pipeline:

        validated context
              |
              v
        Gemini structured output
              |
              v
        structural validation
              |
              v
        semantic validation
              |
              v
        accepted bounded decision

    Any failure produces deterministic fallback:

        balanced
        +
        retain_original
    """

    validate_mitigation_context(
        context
    )


    start_time = (
        time.perf_counter()
    )


    api_attempts = 0

    transient_retry_count = 0

    final_api_status = (
        "not_called"
    )


    try:

        client = (
            get_gemini_client()
        )


        prompt = (
            build_mitigation_prompt(
                context
            )
        )


        # ====================================================
        # BOUNDED API RETRY LOOP
        # ====================================================

        while True:

            api_attempts += 1


            try:

                response = (
                    client.models.generate_content(

                        model=model,

                        contents=prompt,

                        config=(
                            types.GenerateContentConfig(

                                system_instruction=(
                                    MITIGATION_SYSTEM_PROMPT
                                ),

                                response_mime_type=(
                                    "application/json"
                                ),

                                response_json_schema=(
                                    DECISION_SCHEMA
                                ),

                                temperature=0.2,
                            )
                        ),
                    )
                )


                final_api_status = (
                    "success"
                )


                break


            except Exception as api_error:

                if (
                    is_transient_503(
                        api_error
                    )
                    and api_attempts
                    < MAX_API_ATTEMPTS
                ):

                    transient_retry_count += 1


                    retry_delay = (
                        RETRY_BASE_SECONDS
                        + random.uniform(
                            0.0,
                            1.0,
                        )
                    )


                    time.sleep(
                        retry_delay
                    )


                    continue


                if is_transient_503(
                    api_error
                ):

                    final_api_status = (
                        "503_unavailable"
                    )

                else:

                    final_api_status = (
                        "error"
                    )


                raise


        # ====================================================
        # RESPONSE PROCESSING
        # ====================================================

        if not response.text:

            raise ValueError(
                "Gemini returned an empty response."
            )


        decision = json.loads(
            response.text
        )


        decision[
            "used_fallback"
        ] = False


        # ----------------------------------------------------
        # STRUCTURAL VALIDATION
        # ----------------------------------------------------

        if not validate_mitigation_decision(
            decision,
            context,
        ):

            raise ValueError(
                "Gemini mitigation decision "
                "failed structural validation."
            )


        # ----------------------------------------------------
        # SEMANTIC VALIDATION
        # ----------------------------------------------------

        (
            is_valid,
            validation_reason,

        ) = validate_decision_against_context(
            decision,
            context,
        )


        if not is_valid:

            fallback = (
                create_fallback_decision(
                    reason=(
                        "Gemini decision rejected by "
                        "semantic validation: "
                        f"{validation_reason}"
                    )
                )
            )


            latency_seconds = (
                time.perf_counter()
                - start_time
            )


            metadata = {

                "provider": "gemini",

                "model": model,

                "latency_seconds": (
                    latency_seconds
                ),

                "valid_response": True,

                "used_fallback": True,

                "semantic_rejected": True,

                "semantic_reason": (
                    validation_reason
                ),

                "api_attempts": (
                    api_attempts
                ),

                "transient_retry_count": (
                    transient_retry_count
                ),

                "final_api_status": (
                    final_api_status
                ),

                "error": None,
            }


            return (
                fallback,
                metadata,
            )


        # ====================================================
        # VALID GEMINI DECISION
        # ====================================================

        latency_seconds = (
            time.perf_counter()
            - start_time
        )


        metadata = {

            "provider": "gemini",

            "model": model,

            "latency_seconds": (
                latency_seconds
            ),

            "valid_response": True,

            "used_fallback": False,

            "semantic_rejected": False,

            "semantic_reason": None,

            "api_attempts": (
                api_attempts
            ),

            "transient_retry_count": (
                transient_retry_count
            ),

            "final_api_status": (
                final_api_status
            ),

            "error": None,
        }


        return (
            decision,
            metadata,
        )


    # ========================================================
    # ANY FAILURE -> DETERMINISTIC FALLBACK
    # ========================================================

    except Exception as exc:

        latency_seconds = (
            time.perf_counter()
            - start_time
        )


        fallback = (
            create_fallback_decision(
                reason=(
                    "Gemini mitigation supervisor failed "
                    "validation or execution: "
                    f"{exc}"
                )
            )
        )


        metadata = {

            "provider": "gemini",

            "model": model,

            "latency_seconds": (
                latency_seconds
            ),

            "valid_response": False,

            "used_fallback": True,

            "semantic_rejected": False,

            "semantic_reason": None,

            "api_attempts": (
                api_attempts
            ),

            "transient_retry_count": (
                transient_retry_count
            ),

            "final_api_status": (
                final_api_status
            ),

            "error": str(
                exc
            ),
        }


        return (
            fallback,
            metadata,
        )