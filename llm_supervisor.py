# llm_supervisor.py
#
# Gemini-based Non-RT RIC supervisor for the V2
# multi-agent O-RAN coordination system.
#
# Gemini does NOT directly choose:
#   - BS transmit powers
#   - RBG allocations
#   - UE assignments
#
# Gemini only selects one validated coordination policy.
#
# The Near-RT coordination engine remains responsible for:
#   - candidate evaluation
#   - conflict detection
#   - throughput feasibility
#   - final action selection


import json
import os
import random
import time

from google import genai
from google.genai import types

from agentic_supervisor import (
    AVAILABLE_POLICIES,
    create_fallback_decision,
    validate_supervisor_decision,
    validate_decision_against_context,
)


# ============================================================
# GEMINI CONFIGURATION
# ============================================================

DEFAULT_MODEL = "gemini-3.5-flash"

# One original request + one retry.
MAX_API_ATTEMPTS = 2

# Base delay before retrying a transient 503.
RETRY_BASE_SECONDS = 2.0


# ============================================================
# SYSTEM PROMPT
# ============================================================

SUPERVISOR_SYSTEM_PROMPT = """
You are a bounded Non-RT RIC supervisory agent for an experimental
multi-agent O-RAN coordination system.

Your role is supervisory.

You do NOT directly control radio resources.

You must NOT output:
- base-station transmit-power values,
- RBG allocations,
- UE assignments,
- new radio actions.

The Near-RT coordination engine handles those decisions.

Your only control action is to select ONE validated coordination
policy from the policies provided in the input context.

The three possible policy types are:

1. energy_aware

   Places relatively greater emphasis on reducing transmit-power
   cost while the Near-RT coordinator continues enforcing its
   throughput-feasibility constraint.

2. balanced

   Uses the default balanced trade-off between throughput and
   transmit-power cost.

3. throughput_focused

   Places stronger preference on throughput and may therefore
   retain a higher-power candidate when that candidate is feasible.

You receive:
- operator intent and KPI limits,
- recent KPI averages,
- KPI trends,
- the currently active policy,
- the available validated policies.

Reason about the network at a supervisory timescale.

Important constraints:

- Select ONLY a policy listed in available_policies.
- Never invent a new policy.
- Never directly select radio actions.
- Treat interference and transmit-power limits as safety concerns.
- Prefer energy_aware when energy or interference pressure is high.
- Prefer throughput_focused only when throughput requires greater
  emphasis and sufficient energy/interference headroom remains.
- Prefer balanced when no strong condition justifies a specialized
  policy.
- Avoid unnecessary policy switching.
- Delay is a queue-based delay proxy, not true packet latency.
- The Near-RT coordinator independently enforces throughput
  feasibility and conflict handling.

Return only the structured decision requested by the response schema.
"""


# ============================================================
# STRUCTURED OUTPUT SCHEMA
# ============================================================

DECISION_SCHEMA = {
    "type": "object",

    "properties": {

        "diagnosis": {
            "type": "string"
        },

        "selected_policy": {
            "type": "string",

            "enum": [
                "energy_aware",
                "balanced",
                "throughput_focused",
            ],
        },

        "reason": {
            "type": "string"
        },

        "confidence": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
        },

        "review_after_steps": {
            "type": "integer",
            "minimum": 1,
        },
    },

    "required": [
        "diagnosis",
        "selected_policy",
        "reason",
        "confidence",
        "review_after_steps",
    ],
}


# ============================================================
# PROMPT CONSTRUCTION
# ============================================================

def build_llm_prompt(context):
    """
    Convert validated supervisor context into a compact
    structured prompt for Gemini.
    """

    available_policy_details = {}

    for policy_name in (
        context["available_policies"]
    ):

        available_policy_details[
            policy_name
        ] = AVAILABLE_POLICIES[
            policy_name
        ]


    return f"""
Evaluate the following O-RAN supervisory context.

Operator intent:
{json.dumps(
    context["operator_intent"],
    indent=2
)}

Recent KPI averages:
{json.dumps(
    context["recent_kpis"],
    indent=2
)}

KPI trends:
{json.dumps(
    context["trends"],
    indent=2
)}

Current policy:
{context["current_policy"]}

Available validated policies:
{json.dumps(
    available_policy_details,
    indent=2
)}

Select the most appropriate validated coordination policy.

Interpretation guidance:

- energy_aware:
  prefer lower transmit-power cost when energy or interference
  pressure is important.

- balanced:
  use the default throughput-power trade-off when the network
  does not require a specialized policy.

- throughput_focused:
  increase preference for throughput when performance needs
  stronger emphasis and sufficient operating headroom remains.

Remember:

- interference and energy limits are safety concerns;
- delay is a queue-based delay proxy;
- avoid unnecessary policy switching;
- select only from available_policies;
- do not produce radio-level actions;
- the Near-RT coordinator performs final conflict detection,
  feasibility checking, and action selection.
""".strip()


# ============================================================
# GEMINI CLIENT
# ============================================================

def get_gemini_client():
    """
    Create the Gemini client using GEMINI_API_KEY from the
    environment.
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

def is_transient_503(error):
    """
    Return True only for temporary Gemini
    503 / UNAVAILABLE errors.
    """

    error_code = getattr(
        error,
        "code",
        None,
    )

    error_text = (
        str(error).upper()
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
# GEMINI SUPERVISOR
# ============================================================

def select_policy_with_llm(
    context,
    model=DEFAULT_MODEL,
):
    """
    Ask Gemini to select one validated V2 coordination policy.

    Returns:

        decision:
            validated supervisory decision

        metadata:
            information about the Gemini call

    Safety structure:

        Gemini
          |
          v
        JSON schema
          |
          v
        structural validation
          |
          v
        semantic safety validation
          |
          v
        accepted policy OR deterministic fallback

    A transient Gemini 503 receives one bounded retry.

    Any other execution or validation failure triggers
    the deterministic fallback.
    """

    available_policies = (
        context[
            "available_policies"
        ]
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
            build_llm_prompt(
                context
            )
        )


        # ----------------------------------------------------
        # BOUNDED GEMINI API RETRY LOOP
        # ----------------------------------------------------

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
                                    SUPERVISOR_SYSTEM_PROMPT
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


        # ----------------------------------------------------
        # RESPONSE PROCESSING
        # ----------------------------------------------------

        latency_seconds = (
            time.perf_counter()
            - start_time
        )


        if not response.text:

            raise ValueError(
                "Gemini returned an "
                "empty response."
            )


        decision = json.loads(
            response.text
        )


        decision[
            "used_fallback"
        ] = False


        # ----------------------------------------------------
        # STAGE 1:
        # STRUCTURAL VALIDATION
        # ----------------------------------------------------

        validation_result = (
            validate_supervisor_decision(

                decision,

                available_policies,
            )
        )


        if validation_result is False:

            raise ValueError(
                "LLM supervisor decision "
                "failed structural validation."
            )


        # ----------------------------------------------------
        # STAGE 2:
        # SEMANTIC SAFETY VALIDATION
        # ----------------------------------------------------

        (
            is_safe,
            safety_reason,

        ) = validate_decision_against_context(

            decision,

            context,
        )


        if not is_safe:

            fallback = (
                create_fallback_decision(

                    reason=(
                        "LLM decision rejected by "
                        "semantic safety validation: "
                        f"{safety_reason}"
                    ),

                    available_policies=(
                        available_policies
                    ),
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

                "safety_rejected": True,

                "safety_reason": (
                    safety_reason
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


        # ----------------------------------------------------
        # VALID + SAFE GEMINI DECISION
        # ----------------------------------------------------

        metadata = {

            "provider": "gemini",

            "model": model,

            "latency_seconds": (
                latency_seconds
            ),

            "valid_response": True,

            "used_fallback": False,

            "safety_rejected": False,

            "safety_reason": None,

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
    # FAILURE -> DETERMINISTIC FALLBACK
    # ========================================================

    except Exception as exc:

        latency_seconds = (
            time.perf_counter()
            - start_time
        )


        fallback = (
            create_fallback_decision(

                reason=(
                    "LLM supervisor failed "
                    "validation or execution: "
                    f"{exc}"
                ),

                available_policies=(
                    available_policies
                ),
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

            "safety_rejected": False,

            "safety_reason": None,

            "api_attempts": (
                api_attempts
            ),

            "transient_retry_count": (
                transient_retry_count
            ),

            "final_api_status": (
                final_api_status
            ),

            "error": str(exc),
        }


        return (
            fallback,
            metadata,
        )