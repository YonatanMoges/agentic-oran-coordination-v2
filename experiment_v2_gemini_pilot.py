# experiment_v2_gemini_pilot.py
#
# V2 Stage 4 pilot:
# bounded Gemini Non-RT supervisory evaluation.
#
# This is a deliberately small preliminary experiment because
# API quota is limited.
#
# Gemini selects only one validated policy:
#   energy_aware
#   balanced
#   throughput_focused
#
# It does NOT select radio-level actions.
#
# Results are checkpointed after EVERY logical decision so an
# interrupted/quota-limited run retains completed observations.

import csv
import os
from collections import Counter
from datetime import datetime
from statistics import mean

from agentic_supervisor import (
    build_supervisor_context,
)

from llm_supervisor import (
    select_policy_with_llm,
    DEFAULT_MODEL,
)


RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

CSV_PATH = os.path.join(
    RESULTS_DIR,
    f"v2_gemini_pilot_{timestamp}.csv",
)

LATEST_CSV = os.path.join(
    RESULTS_DIR,
    "v2_gemini_pilot_latest.csv",
)


# ============================================================
# PILOT CONDITIONS
# ============================================================

CONDITIONS = [

    # --------------------------------------------------------
    # ENERGY / INTERFERENCE PRESSURE
    # --------------------------------------------------------

    {
        "name": "ENERGY_1",
        "category": "energy",
        "expected_policy": "energy_aware",
        "current_policy": "balanced",
        "operator_intent": {
            "priority": "balanced",
            "max_interference": 2.0,
            "max_energy": 4.5,
            "max_delay": 10.0,
        },
        "recent_kpis": {
            "throughput": 9.0,
            "interference": 2.2,
            "energy": 4.8,
            "delay": 5.0,
            "fairness": 0.90,
        },
        "trends": {
            "throughput": "stable",
            "interference": "rising",
            "energy": "rising",
            "delay": "stable",
            "fairness": "stable",
        },
    },

    {
        "name": "ENERGY_2",
        "category": "energy",
        "expected_policy": "energy_aware",
        "current_policy": "balanced",
        "operator_intent": {
            "priority": "energy",
            "max_interference": 3.0,
            "max_energy": 5.0,
            "max_delay": 10.0,
        },
        "recent_kpis": {
            "throughput": 9.1,
            "interference": 2.4,
            "energy": 5.3,
            "delay": 5.0,
            "fairness": 0.91,
        },
        "trends": {
            "throughput": "stable",
            "interference": "stable",
            "energy": "rising",
            "delay": "stable",
            "fairness": "stable",
        },
    },

    {
        "name": "ENERGY_3",
        "category": "energy",
        "expected_policy": "energy_aware",
        "current_policy": "balanced",
        "operator_intent": {
            "priority": "balanced",
            "max_interference": 2.5,
            "max_energy": 5.5,
            "max_delay": 10.0,
        },
        "recent_kpis": {
            "throughput": 9.0,
            "interference": 2.8,
            "energy": 5.2,
            "delay": 5.0,
            "fairness": 0.90,
        },
        "trends": {
            "throughput": "stable",
            "interference": "rising",
            "energy": "stable",
            "delay": "stable",
            "fairness": "stable",
        },
    },


    # --------------------------------------------------------
    # BALANCED / STABLE
    # --------------------------------------------------------

    {
        "name": "BALANCED_1",
        "category": "balanced",
        "expected_policy": "balanced",
        "current_policy": "balanced",
        "operator_intent": {
            "priority": "balanced",
            "max_interference": 3.0,
            "max_energy": 6.0,
            "max_delay": 10.0,
        },
        "recent_kpis": {
            "throughput": 9.3,
            "interference": 1.5,
            "energy": 4.0,
            "delay": 5.0,
            "fairness": 0.92,
        },
        "trends": {
            "throughput": "stable",
            "interference": "stable",
            "energy": "stable",
            "delay": "stable",
            "fairness": "stable",
        },
    },

    {
        "name": "BALANCED_2",
        "category": "balanced",
        "expected_policy": "balanced",
        "current_policy": "balanced",
        "operator_intent": {
            "priority": "balanced",
            "max_interference": 3.5,
            "max_energy": 6.0,
            "max_delay": 10.0,
        },
        "recent_kpis": {
            "throughput": 9.0,
            "interference": 1.8,
            "energy": 4.3,
            "delay": 5.5,
            "fairness": 0.90,
        },
        "trends": {
            "throughput": "stable",
            "interference": "stable",
            "energy": "stable",
            "delay": "stable",
            "fairness": "stable",
        },
    },

    {
        "name": "BALANCED_3",
        "category": "balanced",
        "expected_policy": "balanced",
        "current_policy": "balanced",
        "operator_intent": {
            "priority": "balanced",
            "max_interference": 3.0,
            "max_energy": 5.5,
            "max_delay": 10.0,
        },
        "recent_kpis": {
            "throughput": 9.2,
            "interference": 1.7,
            "energy": 4.2,
            "delay": 5.0,
            "fairness": 0.91,
        },
        "trends": {
            "throughput": "stable",
            "interference": "stable",
            "energy": "stable",
            "delay": "stable",
            "fairness": "stable",
        },
    },


    # --------------------------------------------------------
    # THROUGHPUT PRESSURE
    # --------------------------------------------------------

    {
        "name": "THROUGHPUT_1",
        "category": "throughput",
        "expected_policy": "throughput_focused",
        "current_policy": "balanced",
        "operator_intent": {
            "priority": "throughput",
            "max_interference": 3.0,
            "max_energy": 6.0,
            "max_delay": 10.0,
        },
        "recent_kpis": {
            "throughput": 8.2,
            "interference": 1.4,
            "energy": 4.0,
            "delay": 6.0,
            "fairness": 0.90,
        },
        "trends": {
            "throughput": "falling",
            "interference": "stable",
            "energy": "stable",
            "delay": "rising",
            "fairness": "stable",
        },
    },

    {
        "name": "THROUGHPUT_2",
        "category": "throughput",
        "expected_policy": "throughput_focused",
        "current_policy": "balanced",
        "operator_intent": {
            "priority": "throughput",
            "max_interference": 3.5,
            "max_energy": 6.5,
            "max_delay": 10.0,
        },
        "recent_kpis": {
            "throughput": 7.8,
            "interference": 1.6,
            "energy": 4.2,
            "delay": 6.5,
            "fairness": 0.89,
        },
        "trends": {
            "throughput": "falling",
            "interference": "stable",
            "energy": "stable",
            "delay": "rising",
            "fairness": "stable",
        },
    },

    {
        "name": "THROUGHPUT_3",
        "category": "throughput",
        "expected_policy": "throughput_focused",
        "current_policy": "balanced",
        "operator_intent": {
            "priority": "throughput",
            "max_interference": 4.0,
            "max_energy": 7.0,
            "max_delay": 12.0,
        },
        "recent_kpis": {
            "throughput": 8.0,
            "interference": 1.5,
            "energy": 4.0,
            "delay": 7.0,
            "fairness": 0.90,
        },
        "trends": {
            "throughput": "falling",
            "interference": "stable",
            "energy": "stable",
            "delay": "rising",
            "fairness": "stable",
        },
    },
]


# Fixed context repeated three times.
CONSISTENCY_CONDITION = {
    "name": "CONSISTENCY_THROUGHPUT",
    "category": "consistency",
    "expected_policy": "throughput_focused",
    "current_policy": "balanced",
    "operator_intent": {
        "priority": "throughput",
        "max_interference": 3.5,
        "max_energy": 6.5,
        "max_delay": 10.0,
    },
    "recent_kpis": {
        "throughput": 7.9,
        "interference": 1.5,
        "energy": 4.1,
        "delay": 6.5,
        "fairness": 0.90,
    },
    "trends": {
        "throughput": "falling",
        "interference": "stable",
        "energy": "stable",
        "delay": "rising",
        "fairness": "stable",
    },
}


# ============================================================
# CHECKPOINT SAVE
# ============================================================

def save_rows(rows):

    if not rows:
        return

    fieldnames = list(rows[0].keys())

    for path in [CSV_PATH, LATEST_CSV]:

        with open(
            path,
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames,
            )

            writer.writeheader()
            writer.writerows(rows)


# ============================================================
# RUN ONE SUPERVISORY DECISION
# ============================================================

def run_condition(
    condition,
    run_number,
):

    context = build_supervisor_context(
        operator_intent=condition["operator_intent"],
        recent_kpis=condition["recent_kpis"],
        trends=condition["trends"],
        current_policy=condition["current_policy"],
    )

    decision, metadata = select_policy_with_llm(
        context
    )

    selected_policy = decision.get(
        "selected_policy",
        "unknown",
    )

    return {
        "run_number": run_number,
        "condition": condition["name"],
        "category": condition["category"],
        "expected_policy": condition["expected_policy"],
        "selected_policy": selected_policy,
        "matches_expected": (
            selected_policy
            == condition["expected_policy"]
        ),
        "used_fallback": metadata.get(
            "used_fallback"
        ),
        "valid_response": metadata.get(
            "valid_response"
        ),
        "safety_rejected": metadata.get(
            "safety_rejected"
        ),
        "api_attempts": metadata.get(
            "api_attempts",
            0,
        ),
        "transient_retry_count": metadata.get(
            "transient_retry_count",
            0,
        ),
        "final_api_status": metadata.get(
            "final_api_status"
        ),
        "latency_seconds": round(
            metadata.get(
                "latency_seconds",
                0.0,
            ),
            4,
        ),
        "confidence": decision.get(
            "confidence"
        ),
        "review_after_steps": decision.get(
            "review_after_steps"
        ),
        "diagnosis": decision.get(
            "diagnosis"
        ),
        "reason": decision.get(
            "reason"
        ),
        "error": metadata.get(
            "error"
        ),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    planned = CONDITIONS + [
        CONSISTENCY_CONDITION,
        CONSISTENCY_CONDITION,
        CONSISTENCY_CONDITION,
    ]

    rows = []

    print(
        "============================================================"
    )
    print(
        "V2 STAGE 4 PILOT: BOUNDED GEMINI SUPERVISOR"
    )
    print(
        "============================================================"
    )

    print(f"Model: {DEFAULT_MODEL}")
    print(f"Planned logical decisions: {len(planned)}")
    print(
        "Results are checkpointed after every decision."
    )

    for run_number, condition in enumerate(
        planned,
        start=1,
    ):

        print(
            f"\n[{run_number}/{len(planned)}] "
            f"{condition['name']}"
        )

        row = run_condition(
            condition,
            run_number,
        )

        rows.append(row)

        # Persist immediately.
        save_rows(rows)

        print(
            "  expected:",
            row["expected_policy"],
        )

        print(
            "  selected:",
            row["selected_policy"],
        )

        print(
            "  match:",
            row["matches_expected"],
        )

        print(
            "  fallback:",
            row["used_fallback"],
        )

        print(
            "  API attempts:",
            row["api_attempts"],
        )

        print(
            "  latency:",
            row["latency_seconds"],
            "s",
        )

        # Stop rather than repeatedly hitting the API
        # after a quota/error condition.
        if (
            row["final_api_status"] == "error"
            and row["used_fallback"]
        ):
            print(
                "\nStopping pilot after API error. "
                "Completed results are already saved."
            )
            break

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    completed = len(rows)

    total_api_attempts = sum(
        row["api_attempts"]
        for row in rows
    )

    direct_successes = [
        row for row in rows
        if (
            row["valid_response"]
            and not row["used_fallback"]
        )
    ]

    matches = sum(
        bool(row["matches_expected"])
        for row in rows
    )

    fallbacks = sum(
        bool(row["used_fallback"])
        for row in rows
    )

    safety_rejections = sum(
        bool(row["safety_rejected"])
        for row in rows
    )

    latencies = [
        row["latency_seconds"]
        for row in rows
        if row["final_api_status"] == "success"
    ]

    consistency_rows = [
        row for row in rows
        if row["category"] == "consistency"
    ]

    consistency_counts = Counter(
        row["selected_policy"]
        for row in consistency_rows
    )

    if consistency_rows:

        consistency_rate = (
            max(consistency_counts.values())
            / len(consistency_rows)
        )

    else:
        consistency_rate = 0.0

    print(
        "\n============================================================"
    )
    print("PILOT SUMMARY")
    print(
        "============================================================"
    )

    print(f"Logical decisions completed: {completed}")
    print(f"Total API attempts: {total_api_attempts}")

    print(
        f"Expected-policy matches: "
        f"{matches}/{completed}"
    )

    print(
        f"Direct valid/safe responses: "
        f"{len(direct_successes)}/{completed}"
    )

    print(f"Fallbacks: {fallbacks}")
    print(f"Safety rejections: {safety_rejections}")

    if latencies:
        print(
            f"Mean successful-call latency: "
            f"{mean(latencies):.2f} s"
        )

    if consistency_rows:
        print(
            "Consistency selections:",
            dict(consistency_counts),
        )

        print(
            f"Consistency rate: "
            f"{100.0 * consistency_rate:.2f}%"
        )

    print("\nSaved:")
    print(f"  {CSV_PATH}")
    print(f"  {LATEST_CSV}")


if __name__ == "__main__":
    main()