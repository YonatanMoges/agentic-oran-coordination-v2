# experiment_v2_strict_conflict_sweep.py

import csv
import os
import sys
import shutil
from datetime import datetime

from environment import ORANEnvironment
from coordination import proposed_coordination


RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

CSV_PATH = os.path.join(
    RESULTS_DIR,
    f"v2_strict_conflict_sweep_{timestamp}.csv",
)

LOG_PATH = os.path.join(
    RESULTS_DIR,
    f"v2_strict_conflict_sweep_{timestamp}_log.txt",
)

LATEST_CSV = os.path.join(
    RESULTS_DIR,
    "v2_strict_conflict_sweep_latest.csv",
)

LATEST_LOG = os.path.join(
    RESULTS_DIR,
    "v2_strict_conflict_sweep_latest_log.txt",
)


class Tee:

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
# CONTROLLED STATE
# ============================================================

CURRENT_POWER = {
    "BS1": 2.0,
    "BS2": 2.0,
}

# Neutral starting allocation:
# one RBG per UE.

CURRENT_ALLOCATION = {
    "RBG1": "UE1",
    "RBG2": "UE2",
    "RBG3": "UE3",
    "RBG4": "UE4",
}


# ============================================================
# INDEPENDENT AGENT PROPOSALS
# ============================================================

# Power Agent:
# increase BS2 transmit power.

POWER_PROPOSAL = {
    "BS1": 2.0,
    "BS2": 3.0,
}


# Resource Agent:
# traffic demand is concentrated on BS1 users.

RESOURCE_PROPOSAL = {
    "RBG1": "UE1",
    "RBG2": "UE1",
    "RBG3": "UE1",
    "RBG4": "UE2",
}


INTERFERENCE_FACTORS = [
    0.50,
    0.75,
    1.00,
    1.25,
    1.50,
]


def apply_interference_factor(env, factor):

    for ue in env.users:

        serving_bs = env.serving_bs[ue]

        for bs in env.base_stations:

            if bs != serving_bs:
                env.channel_gains[ue][bs] *= factor


def run_experiment():

    rows = []

    print("\n================================================")
    print("V2 STRICT INDIRECT-CONFLICT SWEEP")
    print("================================================")

    print(
        "\nRequired condition:"
        "\nTP > T0"
        "\nTR > T0"
        "\nTJ < min(TP, TR)"
    )

    for factor in INTERFERENCE_FACTORS:

        print("\n\n-----------------------------------------------")
        print(f"INTERFERENCE FACTOR: {factor:.2f}")
        print("-----------------------------------------------")

        env = ORANEnvironment(
            scenario="normal"
        )

        apply_interference_factor(
            env,
            factor,
        )

        # ----------------------------------------------------
        # FOUR COUNTERFACTUALS
        # ----------------------------------------------------

        original = env.evaluate_action(
            CURRENT_POWER,
            CURRENT_ALLOCATION,
        )

        power_only = env.evaluate_action(
            POWER_PROPOSAL,
            CURRENT_ALLOCATION,
        )

        resource_only = env.evaluate_action(
            CURRENT_POWER,
            RESOURCE_PROPOSAL,
        )

        joint = env.evaluate_action(
            POWER_PROPOSAL,
            RESOURCE_PROPOSAL,
        )

        t0 = original["throughput"]
        tp = power_only["throughput"]
        tr = resource_only["throughput"]
        tj = joint["throughput"]

        # Strict form of indirect conflict.

        power_improves = tp > t0
        resource_improves = tr > t0
        joint_harmful = tj < min(tp, tr)

        strict_conflict = (
            power_improves
            and resource_improves
            and joint_harmful
        )

        # ----------------------------------------------------
        # BASELINE
        # ----------------------------------------------------

        baseline_result = joint

        # ----------------------------------------------------
        # PROPOSED COORDINATOR
        # ----------------------------------------------------

        power_message = {
            "agent": "PowerAgent",
            "proposal": POWER_PROPOSAL,
            "reason": (
                "BS2 requests increased power to improve "
                "its radio-service performance."
            ),
            "priority": 0.8,
        }

        resource_message = {
            "agent": "ResourceAgent",
            "proposal": RESOURCE_PROPOSAL,
            "reason": (
                "Traffic demand is concentrated on users "
                "served by BS1."
            ),
            "priority": 0.8,
        }

        (
            selected_power,
            selected_allocation,
            coordination_log,
        ) = proposed_coordination(
            power_message=power_message,
            resource_message=resource_message,
            env=env,
            current_power=CURRENT_POWER,
            current_allocation=CURRENT_ALLOCATION,
        )

        proposed_result = env.evaluate_action(
            selected_power,
            selected_allocation,
        )

        proposed_t = proposed_result[
            "throughput"
        ]

        baseline_t = baseline_result[
            "throughput"
        ]

        throughput_gain = (
            proposed_t - baseline_t
        )

        gain_percent = (
            throughput_gain
            / baseline_t
            * 100.0
        )

        reference = min(
            tp,
            tr,
        )

        severity = (
            (reference - tj)
            / reference
            * 100.0
        )

        # ----------------------------------------------------
        # OUTPUT
        # ----------------------------------------------------

        print(f"T0 = {t0:.4f}")
        print(f"TP = {tp:.4f}")
        print(f"TR = {tr:.4f}")
        print(f"TJ = {tj:.4f}")

        print(
            "\nPower individually improves:",
            power_improves,
        )

        print(
            "Resource individually improves:",
            resource_improves,
        )

        print(
            "Joint action harmful:",
            joint_harmful,
        )

        print(
            "Strict indirect conflict:",
            strict_conflict,
        )

        print(
            "Coordinator classification:",
            coordination_log[
                "interaction_classification"
            ],
        )

        print(
            f"Conflict severity: "
            f"{severity:.2f}%"
        )

        print(
            f"Baseline throughput: "
            f"{baseline_t:.4f}"
        )

        print(
            f"Proposed throughput: "
            f"{proposed_t:.4f}"
        )

        print(
            f"Proposed improvement: "
            f"{gain_percent:+.2f}%"
        )

        print(
            f"Baseline power: "
            f"{baseline_result['energy']:.4f}"
        )

        print(
            f"Proposed power: "
            f"{proposed_result['energy']:.4f}"
        )

        print(
            "Selected power:",
            selected_power,
        )

        print(
            "Selected allocation:",
            selected_allocation,
        )

        rows.append({
            "interference_factor":
                factor,

            "T0_original":
                round(t0, 6),

            "TP_power_only":
                round(tp, 6),

            "TR_resource_only":
                round(tr, 6),

            "TJ_joint":
                round(tj, 6),

            "power_individually_improves":
                power_improves,

            "resource_individually_improves":
                resource_improves,

            "joint_harmful":
                joint_harmful,

            "strict_indirect_conflict":
                strict_conflict,

            "coordinator_classification":
                coordination_log[
                    "interaction_classification"
                ],

            "conflict_severity_percent":
                round(severity, 4),

            "baseline_throughput":
                round(baseline_t, 6),

            "proposed_throughput":
                round(proposed_t, 6),

            "throughput_gain":
                round(
                    throughput_gain,
                    6,
                ),

            "throughput_gain_percent":
                round(
                    gain_percent,
                    4,
                ),

            "baseline_power":
                round(
                    baseline_result["energy"],
                    6,
                ),

            "proposed_power":
                round(
                    proposed_result["energy"],
                    6,
                ),

            "selected_power":
                str(selected_power),

            "selected_allocation":
                str(selected_allocation),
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
        writer.writerows(rows)

    shutil.copyfile(
        CSV_PATH,
        LATEST_CSV,
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    strict_count = sum(
        row["strict_indirect_conflict"]
        for row in rows
    )

    avg_gain = (
        sum(
            row["throughput_gain_percent"]
            for row in rows
        )
        / len(rows)
    )

    avg_severity = (
        sum(
            row["conflict_severity_percent"]
            for row in rows
        )
        / len(rows)
    )

    print("\n\n================================================")
    print("STRICT-CONFLICT SWEEP SUMMARY")
    print("================================================")

    print(
        f"Conditions tested: {len(rows)}"
    )

    print(
        f"Strict indirect conflicts: "
        f"{strict_count}/{len(rows)}"
    )

    print(
        f"Average conflict severity: "
        f"{avg_severity:.2f}%"
    )

    print(
        f"Average proposed throughput improvement "
        f"over uncoordinated baseline: "
        f"{avg_gain:.2f}%"
    )

    print("\nCSV saved:")
    print(CSV_PATH)

    print("\nLatest CSV:")
    print(LATEST_CSV)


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

    shutil.copyfile(
        LOG_PATH,
        LATEST_LOG,
    )

    print("\nDetailed log saved:")
    print(LOG_PATH)

    print("\nLatest log:")
    print(LATEST_LOG)