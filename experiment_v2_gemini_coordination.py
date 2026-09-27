# experiment_v2_gemini_coordination.py
#
# End-to-end V2 Gemini + Coordination experiment.
#
# Purpose:
#
# Demonstrate the complete hierarchical control path:
#
#   Network context / operator intent
#               |
#               v
#      Gemini Non-RT Supervisor
#               |
#        selects V2 policy
#               |
#        policy -> w_T, w_E
#               |
#               v
#      Near-RT Coordination Engine
#               |
#    evaluates T0, TP, TR, TJ
#               |
#    detects indirect conflict
#               |
#    enforces throughput feasibility
#               |
#       selects final action
#
# IMPORTANT:
#
# Gemini never directly selects:
#   - BS power
#   - RBG allocation
#   - UE assignment
#
# The same controlled indirect-conflict radio state is used
# for every supervisory condition.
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

from environment import ORANEnvironment

from coordination import (
    proposed_coordination,
)

from agentic_supervisor import (
    build_supervisor_context,
    get_policy_settings,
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
    f"v2_gemini_coordination_{timestamp}.csv",
)

LOG_PATH = os.path.join(
    RESULTS_DIR,
    f"v2_gemini_coordination_{timestamp}_log.txt",
)

LATEST_CSV = os.path.join(
    RESULTS_DIR,
    "v2_gemini_coordination_latest.csv",
)

LATEST_LOG = os.path.join(
    RESULTS_DIR,
    "v2_gemini_coordination_latest_log.txt",
)


# ============================================================
# TERMINAL + FILE LOGGER
# ============================================================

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
# FROZEN CONTROLLED INDIRECT-CONFLICT STATE
# ============================================================

CURRENT_POWER = {
    "BS1": 2.0,
    "BS2": 2.0,
}


CURRENT_ALLOCATION = {
    "RBG1": "UE1",
    "RBG2": "UE1",
    "RBG3": "UE3",
    "RBG4": "UE3",
}


POWER_PROPOSAL = {
    "BS1": 2.0,
    "BS2": 3.0,
}


RESOURCE_PROPOSAL = {
    "RBG1": "UE1",
    "RBG2": "UE1",
    "RBG3": "UE1",
    "RBG4": "UE3",
}


POWER_MESSAGE = {
    "agent": "PowerAgent",
    "proposal": POWER_PROPOSAL,
    "reason": (
        "Controlled indirect-conflict proposal"
    ),
    "priority": 0.8,
}


RESOURCE_MESSAGE = {
    "agent": "ResourceAgent",
    "proposal": RESOURCE_PROPOSAL,
    "reason": (
        "Controlled indirect-conflict proposal"
    ),
    "priority": 0.8,
}


# ============================================================
# SUPERVISORY CONDITIONS
#
# These are the same three contexts used in the successful
# Gemini supervisory experiment.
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
    # 2. STABLE / BALANCED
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
# HELPER:
# IDENTIFY WHICH CANDIDATE WAS SELECTED
# ============================================================

def identify_selected_candidate(
    final_power,
    final_allocation,
):

    if (
        final_power == CURRENT_POWER
        and final_allocation
        == CURRENT_ALLOCATION
    ):
        return "original"


    if (
        final_power == POWER_PROPOSAL
        and final_allocation
        == CURRENT_ALLOCATION
    ):
        return "power_only"


    if (
        final_power == CURRENT_POWER
        and final_allocation
        == RESOURCE_PROPOSAL
    ):
        return "resource_only"


    if (
        final_power == POWER_PROPOSAL
        and final_allocation
        == RESOURCE_PROPOSAL
    ):
        return "joint"


    return "unknown"


# ============================================================
# EXPERIMENT
# ============================================================

def run_experiment():

    print(
        "\n======================================================"
    )

    print(
        "V2 GEMINI + COORDINATION END-TO-END EXPERIMENT"
    )

    print(
        "======================================================"
    )


    print(
        f"\nGemini model: {DEFAULT_MODEL}"
    )


    print(
        "\nFrozen controlled radio case:"
    )

    print(
        "  Interaction type: indirect conflict"
    )

    print(
        f"  Current power: "
        f"{CURRENT_POWER}"
    )

    print(
        f"  Power proposal: "
        f"{POWER_PROPOSAL}"
    )

    print(
        f"  Current allocation: "
        f"{CURRENT_ALLOCATION}"
    )

    print(
        f"  Resource proposal: "
        f"{RESOURCE_PROPOSAL}"
    )


    # ========================================================
    # VERIFY THE RADIO COUNTERFACTUALS ONCE
    # ========================================================

    reference_env = ORANEnvironment(
        scenario="normal"
    )


    original_result = (
        reference_env.evaluate_action(
            CURRENT_POWER,
            CURRENT_ALLOCATION,
        )
    )


    power_only_result = (
        reference_env.evaluate_action(
            POWER_PROPOSAL,
            CURRENT_ALLOCATION,
        )
    )


    resource_only_result = (
        reference_env.evaluate_action(
            CURRENT_POWER,
            RESOURCE_PROPOSAL,
        )
    )


    joint_result = (
        reference_env.evaluate_action(
            POWER_PROPOSAL,
            RESOURCE_PROPOSAL,
        )
    )


    t0 = original_result[
        "throughput"
    ]

    tp = power_only_result[
        "throughput"
    ]

    tr = resource_only_result[
        "throughput"
    ]

    tj = joint_result[
        "throughput"
    ]


    print(
        "\nCONTROLLED COUNTERFACTUALS"
    )

    print(
        f"T0  original:      {t0:.4f}"
    )

    print(
        f"TP  power only:    {tp:.4f}"
    )

    print(
        f"TR  resource only: {tr:.4f}"
    )

    print(
        f"TJ  joint:         {tj:.4f}"
    )


    harmful_joint = (
        tp >= t0
        and tr >= t0
        and tj < min(
            tp,
            tr,
        )
    )


    print(
        f"\nIndirect conflict condition: "
        f"{harmful_joint}"
    )


    rows = []


    # ========================================================
    # RUN EACH NON-RT CONDITION
    # ========================================================

    for step, condition in enumerate(
        CONDITIONS,
        start=1,
    ):

        print(
            "\n\n======================================================"
        )

        print(
            f"CONDITION {step}: "
            f"{condition['name']}"
        )

        print(
            "======================================================"
        )


        # ----------------------------------------------------
        # BUILD NON-RT SUPERVISORY CONTEXT
        # ----------------------------------------------------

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
            "\nNON-RT CONTEXT"
        )

        print(
            f"Current policy: "
            f"{context['current_policy']}"
        )

        print(
            f"Operator priority: "
            f"{context['operator_intent']['priority']}"
        )

        print(
            f"Throughput KPI: "
            f"{context['recent_kpis']['throughput']}"
        )

        print(
            f"Interference KPI: "
            f"{context['recent_kpis']['interference']}"
        )

        print(
            f"Energy KPI: "
            f"{context['recent_kpis']['energy']}"
        )

        print(
            f"Throughput trend: "
            f"{context['trends']['throughput']}"
        )


        # ----------------------------------------------------
        # GEMINI NON-RT SUPERVISOR
        # ----------------------------------------------------

        print(
            "\nCalling Gemini Non-RT supervisor..."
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


        throughput_weight = (
            settings[
                "throughput_weight"
            ]
        )

        energy_weight = (
            settings[
                "energy_weight"
            ]
        )


        print(
            "\nGEMINI SUPERVISORY DECISION"
        )

        print(
            f"Selected policy: "
            f"{selected_policy}"
        )

        print(
            f"Throughput weight: "
            f"{throughput_weight:.2f}"
        )

        print(
            f"Energy weight: "
            f"{energy_weight:.2f}"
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
            f"Gemini latency: "
            f"{metadata['latency_seconds']:.4f} s"
        )

        print(
            f"API attempts: "
            f"{metadata['api_attempts']}"
        )

        print(
            f"Used fallback: "
            f"{metadata['used_fallback']}"
        )


        # ----------------------------------------------------
        # NEAR-RT COORDINATION
        #
        # IMPORTANT:
        # Gemini's only output entering the coordinator is the
        # validated policy preference represented by w_T / w_E.
        # ----------------------------------------------------

        coordination_env = (
            ORANEnvironment(
                scenario="normal"
            )
        )


        print(
            "\nPassing selected policy weights "
            "to Near-RT coordinator..."
        )


        (
            final_power,
            final_allocation,
            coordination_log,

        ) = proposed_coordination(

            power_message=(
                POWER_MESSAGE
            ),

            resource_message=(
                RESOURCE_MESSAGE
            ),

            env=(
                coordination_env
            ),

            current_power=(
                CURRENT_POWER
            ),

            current_allocation=(
                CURRENT_ALLOCATION
            ),

            throughput_weight=(
                throughput_weight
            ),

            energy_weight=(
                energy_weight
            ),
        )


        # ----------------------------------------------------
        # FINAL RADIO RESULT
        # ----------------------------------------------------

        final_result = (
            coordination_env.evaluate_action(
                final_power,
                final_allocation,
            )
        )


        selected_candidate = (
            identify_selected_candidate(
                final_power,
                final_allocation,
            )
        )


        final_throughput = (
            final_result[
                "throughput"
            ]
        )

        final_power_cost = (
            final_result[
                "energy"
            ]
        )


        joint_blocked = (
            selected_candidate
            != "joint"
        )


        throughput_preserved = (
            final_throughput
            + 1e-9
            >= t0
        )


        print(
            "\nFINAL NEAR-RT RESULT"
        )

        print(
            "Interaction classification:",
            coordination_log[
                "interaction_classification"
            ],
        )

        print(
            f"Selected candidate: "
            f"{selected_candidate}"
        )

        print(
            f"Final power: "
            f"{final_power}"
        )

        print(
            f"Final allocation: "
            f"{final_allocation}"
        )

        print(
            f"Final throughput: "
            f"{final_throughput:.4f}"
        )

        print(
            f"Final power cost: "
            f"{final_power_cost:.4f}"
        )

        print(
            f"Harmful joint action blocked: "
            f"{joint_blocked}"
        )

        print(
            f"Throughput feasibility preserved: "
            f"{throughput_preserved}"
        )


        # ----------------------------------------------------
        # SAVE ROW
        # ----------------------------------------------------

        rows.append({

            "condition": (
                condition[
                    "name"
                ]
            ),

            "operator_priority": (
                context[
                    "operator_intent"
                ][
                    "priority"
                ]
            ),

            "context_throughput": (
                context[
                    "recent_kpis"
                ][
                    "throughput"
                ]
            ),

            "context_interference": (
                context[
                    "recent_kpis"
                ][
                    "interference"
                ]
            ),

            "context_energy": (
                context[
                    "recent_kpis"
                ][
                    "energy"
                ]
            ),

            "context_delay": (
                context[
                    "recent_kpis"
                ][
                    "delay"
                ]
            ),

            "throughput_trend": (
                context[
                    "trends"
                ][
                    "throughput"
                ]
            ),

            "interference_trend": (
                context[
                    "trends"
                ][
                    "interference"
                ]
            ),

            "energy_trend": (
                context[
                    "trends"
                ][
                    "energy"
                ]
            ),

            "gemini_policy": (
                selected_policy
            ),

            "throughput_weight": (
                throughput_weight
            ),

            "energy_weight": (
                energy_weight
            ),

            "gemini_diagnosis": (
                decision[
                    "diagnosis"
                ]
            ),

            "gemini_reason": (
                decision[
                    "reason"
                ]
            ),

            "gemini_confidence": (
                decision[
                    "confidence"
                ]
            ),

            "gemini_latency_seconds": (
                metadata[
                    "latency_seconds"
                ]
            ),

            "api_attempts": (
                metadata[
                    "api_attempts"
                ]
            ),

            "api_status": (
                metadata[
                    "final_api_status"
                ]
            ),

            "valid_response": (
                metadata[
                    "valid_response"
                ]
            ),

            "used_fallback": (
                metadata[
                    "used_fallback"
                ]
            ),

            "safety_rejected": (
                metadata[
                    "safety_rejected"
                ]
            ),

            "T0_original": t0,

            "TP_power_only": tp,

            "TR_resource_only": tr,

            "TJ_joint": tj,

            "interaction_classification": (
                coordination_log[
                    "interaction_classification"
                ]
            ),

            "selected_candidate": (
                selected_candidate
            ),

            "final_throughput": (
                final_throughput
            ),

            "final_power_cost": (
                final_power_cost
            ),

            "harmful_joint_blocked": (
                joint_blocked
            ),

            "throughput_feasibility_preserved": (
                throughput_preserved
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
    # END-TO-END SUMMARY
    # ========================================================

    print(
        "\n\n======================================================"
    )

    print(
        "END-TO-END SUMMARY"
    )

    print(
        "======================================================"
    )


    for row in rows:

        print(
            f"{row['condition']:30s}"
            f" -> "
            f"{row['gemini_policy']:20s}"
            f" -> "
            f"{row['selected_candidate']:13s}"
            f" | "
            f"wT={row['throughput_weight']:.2f}"
            f", "
            f"wE={row['energy_weight']:.2f}"
            f" | "
            f"T={row['final_throughput']:.4f}"
            f" | "
            f"E={row['final_power_cost']:.1f}"
        )


    blocked_count = sum(
        1
        for row in rows
        if row[
            "harmful_joint_blocked"
        ]
    )


    feasible_count = sum(
        1
        for row in rows
        if row[
            "throughput_feasibility_preserved"
        ]
    )


    valid_gemini_count = sum(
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
        f"{valid_gemini_count}/{len(rows)}"
    )

    print(
        f"Harmful joint actions blocked: "
        f"{blocked_count}/{len(rows)}"
    )

    print(
        f"Throughput-feasible final actions: "
        f"{feasible_count}/{len(rows)}"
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