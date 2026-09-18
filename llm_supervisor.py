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


DEFAULT_MODEL = "gemini-3.5-flash"

# One original request + one retry.
MAX_API_ATTEMPTS = 2

# Base delay before retrying a transient 503.
RETRY_BASE_SECONDS = 2.0


SUPERVISOR_SYSTEM_PROMPT = """
You are a bounded Non-RT RIC supervisory agent for an experimental
multi-agent O-RAN coordination system.

Your role is NOT to directly control radio resources.

You may only select one of the coordination policies provided in the
input context.

You receive:
- operator intent and KPI limits,
- recent KPI averages,
- KPI trends,
- the currently active coordination policy,
- the list of available validated policies.

Available policy meanings:

1. original
   Prioritizes throughput, interference reduction, and energy efficiency.
   It has no explicit delay penalty.

2. moderate_delay_aware
   Adds moderate queue-delay awareness while preserving a balanced
   trade-off among throughput, interference, energy, and delay.

3. strong_delay_aware
   Places stronger emphasis on reducing the queue-based delay proxy,
   potentially accepting additional energy and interference.

Reason about the current network condition and operator intent.

Important constraints:
- Select ONLY a policy listed in available_policies.
- Do not invent a new policy.
- Do not output radio power levels, RBG allocations, or UE assignments.
- Prefer the least aggressive policy change that addresses the observed
  condition.
- Avoid unnecessary switching when the current policy remains suitable.
- Treat interference and energy limits as safety constraints.
- Treat delay as a queue-based delay proxy rather than true packet latency.

Return only the structured decision requested by the response schema.
"""


DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "diagnosis": {
            "type": "string"
        },
        "selected_policy": {
            "type": "string",
            "enum": [
                "original",
                "moderate_delay_aware",
                "strong_delay_aware",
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


def build_llm_prompt(context):
    """
    Convert the validated supervisor context into a compact
    structured prompt for Gemini.
    """

    return f"""
Evaluate the following O-RAN supervisory context.

Operator intent:
{json.dumps(context["operator_intent"], indent=2)}

Recent KPI averages:
{json.dumps(context["recent_kpis"], indent=2)}

KPI trends:
{json.dumps(context["trends"], indent=2)}

Current policy:
{context["current_policy"]}

Available policies:
{json.dumps(context["available_policies"], indent=2)}

Select the most appropriate validated coordination policy.

Remember:
- interference and energy limits are safety constraints;
- delay refers to the queue-based delay proxy;
- avoid unnecessary policy switching;
- only select from available_policies.
""".strip()


def get_gemini_client():
    """
    Create the Gemini client using GEMINI_API_KEY from the
    environment.
    """

    if not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError(
            "GEMINI_API_KEY is not set in the environment."
        )

    return genai.Client()


def is_transient_503(error):
    """
    Return True only for temporary Gemini 503 / UNAVAILABLE errors.
    """

    error_code = getattr(
        error,
        "code",
        None,
    )

    error_text = str(error).upper()

    return (
        error_code == 503
        or (
            "503" in error_text
            and "UNAVAILABLE" in error_text
        )
    )


def select_policy_with_llm(
    context,
    model=DEFAULT_MODEL,
):
    """
    Ask Gemini to select a validated coordination policy.

    Returns:
        decision: validated supervisor decision
        metadata: information about the LLM call

    Transient Gemini 503 errors receive one bounded retry.
    Other failures immediately trigger the deterministic fallback.
    """

    available_policies = context[
        "available_policies"
    ]

    start_time = time.perf_counter()

    # Initialize metadata fields before entering the try block
    # so they always exist if any failure occurs.
    api_attempts = 0
    transient_retry_count = 0
    final_api_status = "not_called"

    try:
        client = get_gemini_client()

        prompt = build_llm_prompt(
            context
        )

        #
        # Bounded API retry loop.
        #
        while True:
            api_attempts += 1

            try:
                response = (
                    client.models.generate_content(
                        model=model,
                        contents=prompt,
                        config=types.GenerateContentConfig(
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
                        ),
                    )
                )

                final_api_status = "success"

                break

            except Exception as api_error:

                if (
                    is_transient_503(api_error)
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

        latency_seconds = (
            time.perf_counter()
            - start_time
        )

        if not response.text:
            raise ValueError(
                "Gemini returned an empty response."
            )

        decision = json.loads(
            response.text
        )

        decision["used_fallback"] = (
            False
        )

        #
        # Stage 1:
        # structural decision validation.
        #
        validation_result = (
            validate_supervisor_decision(
                decision,
                available_policies,
            )
        )

        # Support validators that explicitly return False
        # rather than raising an exception.
        if validation_result is False:
            raise ValueError(
                "LLM supervisor decision "
                "failed validation."
            )

        #
        # Stage 2:
        # semantic safety validation.
        #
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

        #
        # Valid and semantically safe LLM decision.
        #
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