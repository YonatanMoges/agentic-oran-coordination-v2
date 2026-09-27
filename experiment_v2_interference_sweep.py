# experiment_v2_interference_sweep.py
#
# V2 controlled interference-strength experiment.
#
# Purpose:
#   Evaluate Baseline vs Proposed coordination as cross-cell
#   interference becomes weaker or stronger.
#
# Automatically saves:
#
#   results/v2_interference_sweep_TIMESTAMP.csv
#   results/v2_interference_sweep_TIMESTAMP_log.txt
#
# It also creates convenient latest copies:
#
#   results/v2_interference_sweep_latest.csv
#   results/v2_interference_sweep_latest_log.txt
#
# Baseline:
#   Executes both independently generated proposals jointly.
#
# Proposed:
#   Evaluates original, power-only, resource-only, and joint
#   actions before execution and resolves harmful interactions.

import csv
import os
import sys
import shutil
from datetime import datetime

from environment import ORANEnvironment
from coordination import proposed_coordination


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
    f"v2_interference_sweep_{timestamp}.csv",
)

LOG_PATH = os.path.join(
    RESULTS_DIR,
    f"v2_interference_sweep_{timestamp}_log.txt",
)

LATEST_CSV_PATH = os.path.join(
    RESULTS_DIR,
    "v2_interference_sweep_latest.csv",
)

LATEST_LOG_PATH = os.path.join(
    RESULTS_DIR,
    "v2_interference_sweep_latest_log.txt",
)


# ============================================================
# SAVE TERMINAL OUTPUT AUTOMATICALLY
# ============================================================

class Tee:
    """
    Print simultaneously to the terminal and a log file.
    """

    def __init__(self, terminal, log_file):
        self.terminal = terminal
        self.log_file = log_file

    def write(self, message):
        self.terminal.write(message)
        self.log_file.write(message)

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()


# ============================================================
# EXPERIMENT CONFIGURATION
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


# Same three controlled interaction cases already validated.
CASES = {
    "safe_joint": {
        "power": {
            "BS1": 3.0,
            "BS2": 2.0,
        },
        "allocation": {
            "RBG1": "UE1",
            "RBG2": "UE1",
            "RBG3": "UE1",
            "RBG4": "UE3",
        },
    },

    "individual_proposal_issue": {
        "power": {
            "BS1": 1.0,
            "BS2": 2.0,
        },
        "allocation": {
            "RBG1": "UE1",
            "RBG2": "UE1",
            "RBG3": "UE1",
            "RBG4": "UE3",
        },
    },

    "indirect_conflict": {
        "power": {
            "BS1": 2.0,
            "BS2": 3.0,
        },
        "allocation": {
            "RBG1": "UE1",
            "RBG2": "UE1",
            "RBG3": "UE1",
            "RBG4": "UE3",
        },
    },
}


# Cross-cell interference multipliers.
#
# 1.0 = original V2 environment.
#
# Values below 1.0 weaken inter-cell interference.
# Values above 1.0 strengthen it.
INTERFERENCE_FACTORS = [
    0.50,
    0.75,
    1.00,
    1.25,
    1.50,
]


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def apply_interference_factor(env, factor):
    """
    Scale ONLY cross-cell channel gains.

    Serving-link gains remain unchanged.

    Example:
        UE1 is served by BS1.

        UE1 -> BS1 gain remains unchanged.
        UE1 -> BS2 interference gain is multiplied by factor.

    This isolates the effect of inter-cell interference.
    """

    for ue in env.users:

        serving_bs = env.serving_bs[ue]

        for bs in env.base_stations:

            if bs != serving_bs:
                env.channel_gains[ue][bs] *= factor


def evaluate_four_actions(
    env,
    proposed_power,
    proposed_allocation,
):
    """
    Calculate:

        T0 = original
        TP = power proposal only
        TR = resource proposal only
        TJ = both proposals jointly
    """

    original = env.evaluate_action(
        CURRENT_POWER,
        CURRENT_ALLOCATION,
    )

    power_only = env.evaluate_action(
        proposed_power,
        CURRENT_ALLOCATION,
    )

    resource_only = env.evaluate_action(
        CURRENT_POWER,
        proposed_allocation,
    )

    joint = env.evaluate_action(
        proposed_power,
        proposed_allocation,
    )

    return {
        "original": original,
        "power_only": power_only,
        "resource_only": resource_only,
        "joint": joint,
    }


def calculate_conflict_severity(
    interaction_results,
):
    """
    Conflict severity used in V2:

        severity =
            (min(TP, TR) - TJ)
            ------------------
                min(TP, TR)

    Severity is reported only when the joint action is worse
    than both individually evaluated proposals.
    """

    tp = interaction_results[
        "power_only"
    ]["throughput"]

    tr = interaction_results[
        "resource_only"
    ]["throughput"]

    tj = interaction_results[
        "joint"
    ]["throughput"]

    reference = min(
        tp,
        tr,
    )

    if reference <= 0:
        return 0.0

    if tj >= reference:
        return 0.0

    return (
        reference - tj
    ) / reference


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def run_experiment():

    rows = []

    print(
        "\n===================================================="
    )
    print(
        "V2 INTERFERENCE-STRENGTH SWEEP"
    )
    print(
        "===================================================="
    )

    print(
        "\nCross-cell interference factors:",
        INTERFERENCE_FACTORS,
    )

    print(
        "\n1.00 represents the original V2 channel model."
    )

    # --------------------------------------------------------
    # Sweep interference strength.
    # --------------------------------------------------------

    for factor in INTERFERENCE_FACTORS:

        print(
            "\n\n####################################################"
        )

        print(
            f"INTERFERENCE FACTOR: {factor:.2f}"
        )

        print(
            "####################################################"
        )

        for case_name, case in CASES.items():

            print(
                f"\n--- CASE: {case_name.upper()} ---"
            )

            # ------------------------------------------------
            # Create identical controlled environment.
            # ------------------------------------------------

            env = ORANEnvironment(
                scenario="normal"
            )

            apply_interference_factor(
                env,
                factor,
            )

            # ------------------------------------------------
            # Evaluate four counterfactual actions.
            # ------------------------------------------------

            interaction = evaluate_four_actions(
                env,
                case["power"],
                case["allocation"],
            )

            t0 = interaction[
                "original"
            ]["throughput"]

            tp = interaction[
                "power_only"
            ]["throughput"]

            tr = interaction[
                "resource_only"
            ]["throughput"]

            tj = interaction[
                "joint"
            ]["throughput"]

            # ------------------------------------------------
            # BASELINE:
            # blindly execute both proposals.
            # ------------------------------------------------

            baseline_result = interaction[
                "joint"
            ]

            # ------------------------------------------------
            # PROPOSED:
            # coordination before execution.
            # ------------------------------------------------

            power_message = {
                "agent": "PowerAgent",
                "proposal": case["power"],
                "reason": (
                    "Controlled interference-sweep proposal"
                ),
                "priority": 0.8,
            }

            resource_message = {
                "agent": "ResourceAgent",
                "proposal": case["allocation"],
                "reason": (
                    "Controlled interference-sweep proposal"
                ),
                "priority": 0.8,
            }

            (
                final_power,
                final_allocation,
                coordination_log,
            ) = proposed_coordination(
                power_message=power_message,
                resource_message=resource_message,
                env=env,
                current_power=CURRENT_POWER,
                current_allocation=CURRENT_ALLOCATION,
            )

            proposed_result = env.evaluate_action(
                final_power,
                final_allocation,
            )

            classification = coordination_log[
                "interaction_classification"
            ]

            # ------------------------------------------------
            # Metrics.
            # ------------------------------------------------

            baseline_throughput = baseline_result[
                "throughput"
            ]

            proposed_throughput = proposed_result[
                "throughput"
            ]

            baseline_power = baseline_result[
                "energy"
            ]

            proposed_power_cost = proposed_result[
                "energy"
            ]

            throughput_difference = (
                proposed_throughput
                - baseline_throughput
            )

            if baseline_throughput > 0:

                throughput_improvement_percent = (
                    throughput_difference
                    / baseline_throughput
                    * 100.0
                )

            else:
                throughput_improvement_percent = 0.0

            power_difference = (
                proposed_power_cost
                - baseline_power
            )

            severity = (
                calculate_conflict_severity(
                    interaction
                )
                if classification
                == "indirect_conflict"
                else 0.0
            )

            action_changed = (
                final_power != case["power"]
                or
                final_allocation
                != case["allocation"]
            )

            # ------------------------------------------------
            # Print result.
            # ------------------------------------------------

            print(
                f"T0={t0:.4f}"
                f" | TP={tp:.4f}"
                f" | TR={tr:.4f}"
                f" | TJ={tj:.4f}"
            )

            print(
                f"Classification: {classification}"
            )

            print(
                f"Baseline throughput: "
                f"{baseline_throughput:.4f}"
            )

            print(
                f"Proposed throughput: "
                f"{proposed_throughput:.4f}"
            )

            print(
                f"Throughput difference: "
                f"{throughput_difference:+.4f}"
                f" "
                f"({throughput_improvement_percent:+.2f}%)"
            )

            print(
                f"Baseline power: "
                f"{baseline_power:.4f}"
            )

            print(
                f"Proposed power: "
                f"{proposed_power_cost:.4f}"
            )

            print(
                f"Conflict severity: "
                f"{severity * 100:.2f}%"
            )

            print(
                f"Coordinator changed action: "
                f"{action_changed}"
            )

            # ------------------------------------------------
            # Save row.
            # ------------------------------------------------

            rows.append({
                "interference_factor":
                    factor,

                "case":
                    case_name,

                "classification":
                    classification,

                "T0_original":
                    round(t0, 6),

                "TP_power_only":
                    round(tp, 6),

                "TR_resource_only":
                    round(tr, 6),

                "TJ_joint":
                    round(tj, 6),

                "baseline_throughput":
                    round(
                        baseline_throughput,
                        6,
                    ),

                "proposed_throughput":
                    round(
                        proposed_throughput,
                        6,
                    ),

                "throughput_difference":
                    round(
                        throughput_difference,
                        6,
                    ),

                "throughput_improvement_percent":
                    round(
                        throughput_improvement_percent,
                        4,
                    ),

                "baseline_power":
                    round(
                        baseline_power,
                        6,
                    ),

                "proposed_power":
                    round(
                        proposed_power_cost,
                        6,
                    ),

                "power_difference":
                    round(
                        power_difference,
                        6,
                    ),

                "conflict_severity_percent":
                    round(
                        severity * 100.0,
                        4,
                    ),

                "coordinator_changed_action":
                    action_changed,

                "selected_power":
                    str(final_power),

                "selected_allocation":
                    str(final_allocation),
            })

    # ========================================================
    # SAVE CSV
    # ========================================================

    fieldnames = list(
        rows[0].keys()
    )

    with open(
        CSV_PATH,
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)

    # Also maintain a convenient latest copy.

    shutil.copyfile(
        CSV_PATH,
        LATEST_CSV_PATH,
    )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    indirect_conflicts = sum(
        1
        for row in rows
        if row["classification"]
        == "indirect_conflict"
    )

    individual_issues = sum(
        1
        for row in rows
        if row["classification"]
        == "individual_proposal_issue"
    )

    safe_joint = sum(
        1
        for row in rows
        if row["classification"]
        == "safe_joint"
    )

    interventions = sum(
        1
        for row in rows
        if row[
            "coordinator_changed_action"
        ]
    )

    print(
        "\n\n===================================================="
    )

    print(
        "EXPERIMENT SUMMARY"
    )

    print(
        "===================================================="
    )

    print(
        f"Total controlled conditions: "
        f"{len(rows)}"
    )

    print(
        f"Safe joint: "
        f"{safe_joint}"
    )

    print(
        f"Individual proposal issues: "
        f"{individual_issues}"
    )

    print(
        f"Indirect conflicts: "
        f"{indirect_conflicts}"
    )

    print(
        f"Coordinator interventions: "
        f"{interventions}"
    )

    print(
        "\nCSV saved to:"
    )

    print(
        CSV_PATH
    )

    print(
        "\nLatest CSV:"
    )

    print(
        LATEST_CSV_PATH
    )


# ============================================================
# RUN WITH AUTOMATIC LOGGING
# ============================================================

if __name__ == "__main__":

    original_stdout = sys.stdout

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
            sys.stdout = original_stdout

    # Archive + convenient latest log.
    shutil.copyfile(
        LOG_PATH,
        LATEST_LOG_PATH,
    )

    print(
        "\nDetailed terminal log saved to:"
    )

    print(
        LOG_PATH
    )

    print(
        "\nLatest log:"
    )

    print(
        LATEST_LOG_PATH
    )