# experiment_v2_gemini_supervisor.py
#
# V2 Gemini Non-RT supervisory experiment.
#
# Purpose:
#   Test whether Gemini can interpret controlled O-RAN KPI
#   contexts and select one of the validated V2 coordination
#   policies:
#
#       energy_aware        -> 0.60 / 0.40
#       balanced            -> 0.70 / 0.30
#       throughput_focused  -> 0.90 / 0.10
#
# Gemini does NOT select radio actions.
#
# Automatically saves:
#   - timestamped CSV
#   - timestamped TXT log
#   - latest CSV
#   - latest TXT log


import csv
import os
import shutil
import sys
from datetime import datetime

from agentic_supervisor import (
    build_supervisor_context,
    get_policy_settings,
    create_decision_record,
)

from llm_supervisor import (
    select_policy_with_llm,
    DEFAULT_MODEL,
)


# ============================================================
# OUTPUT SETUP
# ============================================================

RESULTS_DIR = "results"
os.makedirs(
    RESULTS_DIR,
    exist_ok=True,
)

timestamp = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

CSV_PATH = os.path.join(
    RESULTS_DIR,
    f"v2_gemini_supervisor_{timestamp}.csv",
)

LOG_PATH = os.path.join(
    RESULTS_DIR,
    f"v2_gemini_supervisor_{timestamp}_log.txt",
)

LATEST_CSV = os.path.join(
    RESULTS_DIR,
    "v2_gemini_supervisor_latest.csv",
)

LATEST_LOG = os.path.join(
    RESULTS_DIR,
    "v2_gemini_supervisor_latest_log.txt",
)


class Tee:

    def __init__(
        self,
        terminal,
        log_file,
    ):
        self.terminal = terminal
        self.log_file = log_file

    def write(
        self,
        message,
    ):
        self.terminal.write(
            message
        )
        self.log_file.write(
            message
        )

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()


# ============================================================
# CONTROLLED SUPERVISORY CONDITIONS
# ============================================================

CONDITIONS = [

    # --------------------------------------------------------
    # 1. ENERGY / INTERFERENCE PRESSURE
    # --------------------------------------------------------

    {
        "name": (
            "ENERGY_INTERFERENCE_PRESSURE"
        ),

        "current_policy": "balanced",

        "operator_intent": {
            "priority": "balanced",
            "max_interference": 2.0,
            "max_energy": 4.5,
            "max_delay": 10.0,
        },

        "recent_kpis": {
            "throughput": 9.0,
            "interference": 2.1,
            "energy": 4.7,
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


    # --------------------------------------------------------
    # 2. STABLE / BALANCED NETWORK
    # --------------------------------------------------------

    {
        "name": (
            "STABLE_BALANCED"
        ),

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


    # --------------------------------------------------------
    # 3. THROUGHPUT PRESSURE
    # --------------------------------------------------------

    {
        "name": (
            "THROUGHPUT_PRESSURE"
        ),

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
]


# ============================================================
# EXPERIMENT
# ============================================================

def run_experiment():

    print(
        "\n================================================"
    )

    print(
        "V2 GEMINI NON-RT SUPERVISOR EXPERIMENT"
    )

    print(
        "================================================"
    )

    print(
        f"\nGemini model: {DEFAULT_MODEL}"
    )

    print(
        "\nGemini is restricted to selecting a "
        "validated coordination policy."
    )

    print(
        "It does not directly select power levels, "
        "RBGs, or UE assignments."
    )


    rows = []


    for step, condition in enumerate(
        CONDITIONS,
        start=1,
    ):

        print(
            "\n\n================================================"
        )

        print(
            f"CONDITION {step}: "
            f"{condition['name']}"
        )

        print(
            "================================================"
        )


        context = build_supervisor_context(

            operator_intent=(
                condition[
                    "operator_intent"
                ]
            ),

            recent_kpis=(
                condition[
                    "recent_kpis"
                ]
            ),

            trends=(
                condition[
                    "trends"
                ]
            ),

            current_policy=(
                condition[
                    "current_policy"
                ]
            ),
        )


        print(
            f"\nCurrent policy: "
            f"{context['current_policy']}"
        )

        print(
            "\nOperator intent:"
        )

        for key, value in (
            context[
                "operator_intent"
            ].items()
        ):
            print(
                f"  {key}: {value}"
            )


        print(
            "\nRecent KPIs:"
        )

        for key, value in (
            context[
                "recent_kpis"
            ].items()
        ):
            print(
                f"  {key}: {value}"
            )


        print(
            "\nKPI trends:"
        )

        for key, value in (
            context[
                "trends"
            ].items()
        ):
            print(
                f"  {key}: {value}"
            )


        print(
            "\nCalling Gemini..."
        )


        decision, metadata = (
            select_policy_with_llm(
                context
            )
        )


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


        record = (
            create_decision_record(
                step=step,
                context=context,
                decision=decision,
            )
        )


        print(
            "\nGEMINI DECISION"
        )

        print(
            f"Selected policy: "
            f"{selected_policy}"
        )

        print(
            f"Throughput weight: "
            f"{settings['throughput_weight']:.2f}"
        )

        print(
            f"Energy weight: "
            f"{settings['energy_weight']:.2f}"
        )

        print(
            f"Diagnosis: "
            f"{decision['diagnosis']}"
        )

        print(
            f"Reason: "
            f"{decision['reason']}"
        )

        print(
            f"Confidence: "
            f"{decision['confidence']:.2f}"
        )

        print(
            f"Review after steps: "
            f"{decision['review_after_steps']}"
        )


        print(
            "\nAPI METADATA"
        )

        print(
            f"Latency: "
            f"{metadata['latency_seconds']:.4f} s"
        )

        print(
            f"API attempts: "
            f"{metadata['api_attempts']}"
        )

        print(
            f"Final API status: "
            f"{metadata['final_api_status']}"
        )

        print(
            f"Valid response: "
            f"{metadata['valid_response']}"
        )

        print(
            f"Safety rejected: "
            f"{metadata['safety_rejected']}"
        )

        print(
            f"Used fallback: "
            f"{metadata['used_fallback']}"
        )


        if metadata[
            "safety_reason"
        ]:

            print(
                f"Safety reason: "
                f"{metadata['safety_reason']}"
            )


        if metadata[
            "error"
        ]:

            print(
                f"Error: "
                f"{metadata['error']}"
            )


        rows.append({

            "condition": (
                condition["name"]
            ),

            "current_policy": (
                context[
                    "current_policy"
                ]
            ),

            "operator_priority": (
                context[
                    "operator_intent"
                ].get(
                    "priority"
                )
            ),

            "throughput": (
                context[
                    "recent_kpis"
                ][
                    "throughput"
                ]
            ),

            "interference": (
                context[
                    "recent_kpis"
                ][
                    "interference"
                ]
            ),

            "energy": (
                context[
                    "recent_kpis"
                ][
                    "energy"
                ]
            ),

            "delay": (
                context[
                    "recent_kpis"
                ][
                    "delay"
                ]
            ),

            "fairness": (
                context[
                    "recent_kpis"
                ][
                    "fairness"
                ]
            ),

            "throughput_trend": (
                context[
                    "trends"
                ].get(
                    "throughput"
                )
            ),

            "interference_trend": (
                context[
                    "trends"
                ].get(
                    "interference"
                )
            ),

            "energy_trend": (
                context[
                    "trends"
                ].get(
                    "energy"
                )
            ),

            "selected_policy": (
                selected_policy
            ),

            "policy_changed": (
                record[
                    "policy_changed"
                ]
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
                decision[
                    "diagnosis"
                ]
            ),

            "reason": (
                decision[
                    "reason"
                ]
            ),

            "confidence": (
                decision[
                    "confidence"
                ]
            ),

            "review_after_steps": (
                decision[
                    "review_after_steps"
                ]
            ),

            "latency_seconds": (
                metadata[
                    "latency_seconds"
                ]
            ),

            "api_attempts": (
                metadata[
                    "api_attempts"
                ]
            ),

            "transient_retry_count": (
                metadata[
                    "transient_retry_count"
                ]
            ),

            "final_api_status": (
                metadata[
                    "final_api_status"
                ]
            ),

            "valid_response": (
                metadata[
                    "valid_response"
                ]
            ),

            "safety_rejected": (
                metadata[
                    "safety_rejected"
                ]
            ),

            "used_fallback": (
                metadata[
                    "used_fallback"
                ]
            ),

            "safety_reason": (
                metadata[
                    "safety_reason"
                ]
            ),

            "error": (
                metadata[
                    "error"
                ]
            ),
        })


    # ========================================================
    # SAVE CSV
    # ========================================================

    with open(
        CSV_PATH,
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=list(
                rows[0].keys()
            ),
        )

        writer.writeheader()

        writer.writerows(
            rows
        )


    shutil.copyfile(
        CSV_PATH,
        LATEST_CSV,
    )


    # ========================================================
    # SUMMARY
    # ========================================================

    print(
        "\n\n================================================"
    )

    print(
        "GEMINI SUPERVISOR SUMMARY"
    )

    print(
        "================================================"
    )


    for row in rows:

        print(
            f"{row['condition']:30s}"
            f" -> "
            f"{row['selected_policy']:20s}"
            f" | "
            f"w_T={row['throughput_weight']:.2f}"
            f", "
            f"w_E={row['energy_weight']:.2f}"
            f" | "
            f"latency="
            f"{row['latency_seconds']:.2f}s"
            f" | "
            f"fallback="
            f"{row['used_fallback']}"
        )


    successful_calls = sum(
        1
        for row in rows
        if (
            row[
                "valid_response"
            ]
            and not row[
                "used_fallback"
            ]
        )
    )


    print(
        f"\nValid Gemini decisions without fallback: "
        f"{successful_calls}/{len(rows)}"
    )


    print(
        "\nCSV saved:"
    )

    print(
        CSV_PATH
    )

    print(
        "\nLatest CSV:"
    )

    print(
        LATEST_CSV
    )


# ============================================================
# AUTOMATIC TXT LOGGING
# ============================================================

if __name__ == "__main__":

    original_stdout = (
        sys.stdout
    )


    with open(
        LOG_PATH,
        "w",
        encoding="utf-8",
    ) as log_file:

        sys.stdout = Tee(
            original_stdout,
            log_file,
        )


        try:

            run_experiment()

        finally:

            sys.stdout.flush()

            sys.stdout = (
                original_stdout
            )


    shutil.copyfile(
        LOG_PATH,
        LATEST_LOG,
    )


    print(
        "\nDetailed log saved:"
    )

    print(
        LOG_PATH
    )

    print(
        "\nLatest log:"
    )

    print(
        LATEST_LOG
    )