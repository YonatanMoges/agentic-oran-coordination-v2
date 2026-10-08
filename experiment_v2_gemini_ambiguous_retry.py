import os
from datetime import datetime

import pandas as pd
import time

from agentic_supervisor import (
    build_supervisor_context,
    select_policy,
)

from llm_supervisor import (
    DEFAULT_MODEL,
    select_policy_with_llm,
)


# ============================================================
# HELPERS
# ============================================================

def make_context(
    *,
    priority,
    throughput,
    interference,
    energy,
    delay,
    fairness,
    throughput_trend,
    interference_trend,
    energy_trend,
    current_policy="balanced",
    max_interference=5.0,
    max_energy=5.0,
    max_delay=5.0,
):
    return build_supervisor_context(
        operator_intent={
            "priority": priority,
            "max_interference": max_interference,
            "max_energy": max_energy,
            "max_delay": max_delay,
        },

        recent_kpis={
            "throughput": throughput,
            "interference": interference,
            "energy": energy,
            "delay": delay,
            "fairness": fairness,
        },

        trends={
            "throughput": throughput_trend,
            "interference": interference_trend,
            "energy": energy_trend,
            "delay": "stable",
            "fairness": "stable",
        },

        current_policy=current_policy,
    )


# ============================================================
# PAIRED SUPERVISORY CONTEXTS
# ============================================================

cases = [


    # --------------------------------------------------------
    # P1:
    # Throughput deterioration with headroom
    # versus disappearing energy headroom.
    # --------------------------------------------------------

    {
        "pair": "P1",
        "condition": "P1_HEADROOM",
        "change": "Falling throughput with energy/interference headroom",

        "context": make_context(
            priority="performance",
            throughput=6.0,
            interference=2.0,
            energy=2.5,
            delay=2.5,
            fairness=0.85,
            throughput_trend="falling",
            interference_trend="stable",
            energy_trend="stable",
        ),
    },

    {
        "pair": "P1",
        "condition": "P1_ENERGY_PRESSURE",
        "change": "Same performance pressure but energy near limit",

        "context": make_context(
            priority="performance",
            throughput=6.0,
            interference=2.0,
            energy=4.7,
            delay=2.5,
            fairness=0.85,
            throughput_trend="falling",
            interference_trend="stable",
            energy_trend="rising",
        ),
    },


    # --------------------------------------------------------
    # P2:
    # Same healthy KPIs, change only operator priority.
    # --------------------------------------------------------

    {
        "pair": "P2",
        "condition": "P2_BALANCED_INTENT",
        "change": "Stable KPIs with balanced operator intent",

        "context": make_context(
            priority="balanced",
            throughput=8.0,
            interference=2.0,
            energy=2.5,
            delay=2.0,
            fairness=0.90,
            throughput_trend="stable",
            interference_trend="stable",
            energy_trend="stable",
        ),
    },

    {
        "pair": "P2",
        "condition": "P2_PERFORMANCE_INTENT",
        "change": "Same KPIs but operator prioritizes performance",

        "context": make_context(
            priority="performance",
            throughput=8.0,
            interference=2.0,
            energy=2.5,
            delay=2.0,
            fairness=0.90,
            throughput_trend="stable",
            interference_trend="stable",
            energy_trend="stable",
        ),
    },


    # --------------------------------------------------------
    # P3:
    # Throughput pressure under low vs high interference.
    # --------------------------------------------------------

    {
        "pair": "P3",
        "condition": "P3_LOW_INTERFERENCE",
        "change": "Throughput pressure with interference headroom",

        "context": make_context(
            priority="performance",
            throughput=5.5,
            interference=2.2,
            energy=2.8,
            delay=3.0,
            fairness=0.82,
            throughput_trend="falling",
            interference_trend="stable",
            energy_trend="stable",
        ),
    },

    {
        "pair": "P3",
        "condition": "P3_INTERFERENCE_PRESSURE",
        "change": "Same throughput pressure but interference near limit",

        "context": make_context(
            priority="performance",
            throughput=5.5,
            interference=4.7,
            energy=2.8,
            delay=3.0,
            fairness=0.82,
            throughput_trend="falling",
            interference_trend="rising",
            energy_trend="stable",
        ),
    },


    # --------------------------------------------------------
    # P4:
    # Sensitivity to energy trend and proximity to limit.
    # --------------------------------------------------------

    {
        "pair": "P4",
        "condition": "P4_NORMAL_ENERGY",
        "change": "Moderate energy use",

        "context": make_context(
            priority="balanced",
            throughput=7.5,
            interference=2.8,
            energy=2.8,
            delay=2.5,
            fairness=0.86,
            throughput_trend="stable",
            interference_trend="stable",
            energy_trend="stable",
        ),
    },

    {
        "pair": "P4",
        "condition": "P4_RISING_ENERGY",
        "change": "Energy rises close to configured limit",

        "context": make_context(
            priority="balanced",
            throughput=7.5,
            interference=2.8,
            energy=4.6,
            delay=2.5,
            fairness=0.86,
            throughput_trend="stable",
            interference_trend="stable",
            energy_trend="rising",
        ),
    },


    # --------------------------------------------------------
    # P5:
    # Ambiguous stable conditions, change current policy.
    # Tests unnecessary switching.
    # --------------------------------------------------------

    {
        "pair": "P5",
        "condition": "P5_CURRENT_BALANCED",
        "change": "Ambiguous stable state, current policy balanced",

        "context": make_context(
            priority="balanced",
            throughput=7.2,
            interference=3.0,
            energy=3.0,
            delay=2.8,
            fairness=0.84,
            throughput_trend="stable",
            interference_trend="stable",
            energy_trend="stable",
            current_policy="balanced",
        ),
    },

    {
        "pair": "P5",
        "condition": "P5_CURRENT_THROUGHPUT",
        "change": "Same state, current policy throughput-focused",

        "context": make_context(
            priority="balanced",
            throughput=7.2,
            interference=3.0,
            energy=3.0,
            delay=2.8,
            fairness=0.84,
            throughput_trend="stable",
            interference_trend="stable",
            energy_trend="stable",
            current_policy="throughput_focused",
        ),
    },


    # --------------------------------------------------------
    # P6:
    # Genuine mixed trade-off.
    # Change only the operator limits.
    # --------------------------------------------------------

    {
        "pair": "P6",
        "condition": "P6_LOOSE_LIMITS",
        "change": "Mixed signals with generous operating limits",

        "context": make_context(
            priority="performance",
            throughput=6.5,
            interference=3.7,
            energy=3.7,
            delay=3.5,
            fairness=0.80,
            throughput_trend="falling",
            interference_trend="rising",
            energy_trend="rising",
            max_interference=6.0,
            max_energy=6.0,
        ),
    },

    {
        "pair": "P6",
        "condition": "P6_STRICT_LIMITS",
        "change": "Same KPIs but tighter energy/interference limits",

        "context": make_context(
            priority="performance",
            throughput=6.5,
            interference=3.7,
            energy=3.7,
            delay=3.5,
            fairness=0.80,
            throughput_trend="falling",
            interference_trend="rising",
            energy_trend="rising",
            max_interference=4.0,
            max_energy=4.0,
        ),
    },
]


# ============================================================
# RUN
# ============================================================

# ============================================================
# RETRY ONLY THE CASES THAT DID NOT RECEIVE A DIRECT
# VALID/SAFE GEMINI RESPONSE IN THE FIRST STAGE 4B RUN.
# ============================================================

FAILED_CONDITIONS = {
    "P1_HEADROOM",
    "P2_BALANCED_INTENT",
    "P3_LOW_INTERFERENCE",
    "P3_INTERFERENCE_PRESSURE",
    "P4_NORMAL_ENERGY",
    "P4_RISING_ENERGY",
    "P6_STRICT_LIMITS",
}

cases = [
    case
    for case in cases
    if case["condition"] in FAILED_CONDITIONS
]

timestamp = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

output_file = (
    f"results/"
    f"v2_gemini_ambiguous_retry_{timestamp}.csv"
)

latest_file = (
    "results/"
    "v2_gemini_ambiguous_retry_latest.csv"
)

rows = []


print(
    f"Model: {DEFAULT_MODEL}"
)

print(
    f"Logical decisions: {len(cases)}"
)

print()


for index, case in enumerate(
    cases,
    start=1,
):

    context = case["context"]


    # Deterministic reference -- NOT ground truth.
    reference = select_policy(
        context
    )


    gemini_decision, metadata = (
        select_policy_with_llm(
            context
        )
    )


    selected_policy = (
        gemini_decision[
            "selected_policy"
        ]
    )

    reference_policy = (
        reference[
            "selected_policy"
        ]
    )


    row = {

        "decision_id": index,

        "pair": case["pair"],

        "condition": (
            case["condition"]
        ),

        "context_change": (
            case["change"]
        ),

        "reference_policy": (
            reference_policy
        ),

        "selected_policy": (
            selected_policy
        ),

        "reference_agreement": (
            selected_policy
            == reference_policy
        ),

        "used_fallback": (
            metadata.get(
                "used_fallback"
            )
        ),

        "valid_response": (
            metadata.get(
                "valid_response"
            )
        ),

        "safety_rejected": (
            metadata.get(
                "safety_rejected"
            )
        ),

        "api_attempts": (
            metadata.get(
                "api_attempts"
            )
        ),

        "transient_retry_count": (
            metadata.get(
                "transient_retry_count"
            )
        ),

        "final_api_status": (
            metadata.get(
                "final_api_status"
            )
        ),

        "latency_seconds": (
            metadata.get(
                "latency_seconds"
            )
        ),

        "confidence": (
            gemini_decision.get(
                "confidence"
            )
        ),

        "review_after_steps": (
            gemini_decision.get(
                "review_after_steps"
            )
        ),

        "diagnosis": (
            gemini_decision.get(
                "diagnosis"
            )
        ),

        "reason": (
            gemini_decision.get(
                "reason"
            )
        ),

        "error": (
            metadata.get(
                "error"
            )
        ),
    }


    rows.append(
        row
    )


    # Checkpoint after every logical decision.
    df = pd.DataFrame(
        rows
    )

    df.to_csv(
        output_file,
        index=False,
    )

    df.to_csv(
        latest_file,
        index=False,
    )


    print(
        f"{index:02d} "
        f"{case['condition']:28s} "
        f"reference={reference_policy:20s} "
        f"gemini={selected_policy:20s} "
        f"fallback={metadata.get('used_fallback')} "
        f"status={metadata.get('final_api_status')}"
    )

    # Space separate logical Gemini decisions to reduce
    # burst pressure on the external API.
    if index < len(cases):
        print("Waiting 13 seconds before next decision...")
        time.sleep(13)


# ============================================================
# SUMMARY
# ============================================================

df = pd.DataFrame(
    rows
)


direct = df[
    (df["valid_response"] == True)
    &
    (df["used_fallback"] == False)
]


print()
print("=" * 72)
print("STAGE 4B SUMMARY")
print("=" * 72)

print(
    "Logical decisions:",
    len(df),
)

print(
    "Total API attempts:",
    int(
        df[
            "api_attempts"
        ].sum()
    ),
)

print(
    "Direct valid/safe responses:",
    f"{len(direct)}/{len(df)}",
)

print(
    "Fallbacks:",
    int(
        df[
            "used_fallback"
        ].sum()
    ),
)

print(
    "Safety rejections:",
    int(
        df[
            "safety_rejected"
        ].sum()
    ),
)


if len(direct) > 0:

    print(
        "Reference agreement among "
        "direct responses:",
        f"{int(direct['reference_agreement'].sum())}"
        f"/{len(direct)}",
    )

    print(
        "Mean direct-response latency:",
        round(
            direct[
                "latency_seconds"
            ].mean(),
            2,
        ),
        "s",
    )


print()
print("PAIR OUTPUTS")

for pair, group in df.groupby(
    "pair"
):

    print(
        pair,
        "->",
        list(
            zip(
                group["condition"],
                group["selected_policy"],
                group["used_fallback"],
            )
        )
    )


print()
print("Saved:")
print(output_file)
print(latest_file)