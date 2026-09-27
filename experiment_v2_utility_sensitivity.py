# experiment_v2_utility_sensitivity.py
#
# Utility-weight sensitivity analysis for the V2 coordinator.
#
# Purpose:
#   Test whether candidate selection is overly dependent on
#   the default utility weights:
#
#       w_T = 0.70
#       w_E = 0.30
#
# The coordination mechanism itself is NOT modified.
#
# Outputs:
#   results/v2_utility_sensitivity_TIMESTAMP.csv
#   results/v2_utility_sensitivity_TIMESTAMP_log.txt
#   results/v2_utility_sensitivity_latest.csv
#   results/v2_utility_sensitivity_latest_log.txt


import csv
import os
import sys
import shutil
from datetime import datetime

from environment import ORANEnvironment


# ============================================================
# OUTPUT SETUP
# ============================================================

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

timestamp = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

CSV_PATH = os.path.join(
    RESULTS_DIR,
    f"v2_utility_sensitivity_{timestamp}.csv",
)

LOG_PATH = os.path.join(
    RESULTS_DIR,
    f"v2_utility_sensitivity_{timestamp}_log.txt",
)

LATEST_CSV = os.path.join(
    RESULTS_DIR,
    "v2_utility_sensitivity_latest.csv",
)

LATEST_LOG = os.path.join(
    RESULTS_DIR,
    "v2_utility_sensitivity_latest_log.txt",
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
# CONTROLLED INDIRECT-CONFLICT STATE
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


# ============================================================
# WEIGHT SETTINGS
# ============================================================

WEIGHT_SETTINGS = [
    (0.50, 0.50),
    (0.60, 0.40),
    (0.70, 0.30),
    (0.80, 0.20),
    (0.90, 0.10),
    (1.00, 0.00),
]


EPSILON = 1e-9


# ============================================================
# EXPERIMENT
# ============================================================

def run_experiment():

    env = ORANEnvironment(
        scenario="normal"
    )

    # --------------------------------------------------------
    # Evaluate the same four candidates used by the coordinator.
    # --------------------------------------------------------

    candidates = {
        "original": env.evaluate_action(
            CURRENT_POWER,
            CURRENT_ALLOCATION,
        ),

        "power_only": env.evaluate_action(
            POWER_PROPOSAL,
            CURRENT_ALLOCATION,
        ),

        "resource_only": env.evaluate_action(
            CURRENT_POWER,
            RESOURCE_PROPOSAL,
        ),

        "joint": env.evaluate_action(
            POWER_PROPOSAL,
            RESOURCE_PROPOSAL,
        ),
    }


    candidate_actions = {
        "original": (
            CURRENT_POWER,
            CURRENT_ALLOCATION,
        ),

        "power_only": (
            POWER_PROPOSAL,
            CURRENT_ALLOCATION,
        ),

        "resource_only": (
            CURRENT_POWER,
            RESOURCE_PROPOSAL,
        ),

        "joint": (
            POWER_PROPOSAL,
            RESOURCE_PROPOSAL,
        ),
    }


    # --------------------------------------------------------
    # Reference values
    # --------------------------------------------------------

    t0 = candidates[
        "original"
    ]["throughput"]

    t_max = max(
        result["throughput"]
        for result in candidates.values()
    )

    e_max = max(
        result["energy"]
        for result in candidates.values()
    )


    print(
        "\n================================================"
    )

    print(
        "V2 UTILITY-WEIGHT SENSITIVITY ANALYSIS"
    )

    print(
        "================================================"
    )


    print(
        "\nCandidate counterfactuals:"
    )

    for name, result in candidates.items():

        print(
            f"{name:15s}"
            f" | T={result['throughput']:.4f}"
            f" | E={result['energy']:.4f}"
        )


    print(
        f"\nOriginal throughput constraint: "
        f"T >= {t0:.4f}"
    )

    print(
        f"Throughput normalization maximum: "
        f"{t_max:.4f}"
    )

    print(
        f"Power normalization maximum: "
        f"{e_max:.4f}"
    )


    rows = []


    # ========================================================
    # WEIGHT SWEEP
    # ========================================================

    for w_t, w_e in WEIGHT_SETTINGS:

        print(
            "\n\n-----------------------------------------------"
        )

        print(
            f"WEIGHTS: "
            f"w_T={w_t:.2f}, "
            f"w_E={w_e:.2f}"
        )

        print(
            "-----------------------------------------------"
        )


        utilities = {}
        feasible = {}


        for name, result in candidates.items():

            throughput = result[
                "throughput"
            ]

            energy = result[
                "energy"
            ]


            # Same feasibility principle used by V2:
            # do not accept a candidate that degrades
            # throughput below the original state.

            is_feasible = (
                throughput + EPSILON
                >= t0
            )

            feasible[name] = (
                is_feasible
            )


            normalized_t = (
                throughput / t_max
                if t_max > 0
                else 0.0
            )

            normalized_e = (
                energy / e_max
                if e_max > 0
                else 0.0
            )


            utility = (
                w_t * normalized_t
                -
                w_e * normalized_e
            )

            utilities[name] = utility


            print(
                f"{name:15s}"
                f" | T={throughput:.4f}"
                f" | E={energy:.4f}"
                f" | U={utility:.4f}"
                f" | Feasible={is_feasible}"
            )


        # ----------------------------------------------------
        # Select highest-utility feasible candidate.
        # ----------------------------------------------------

        feasible_candidates = [
            name
            for name in candidates
            if feasible[name]
        ]


        selected_name = max(
            feasible_candidates,
            key=lambda name:
                utilities[name],
        )


        selected_result = candidates[
            selected_name
        ]

        selected_power, selected_allocation = (
            candidate_actions[
                selected_name
            ]
        )


        print(
            f"\nSelected candidate: "
            f"{selected_name}"
        )

        print(
            f"Selected throughput: "
            f"{selected_result['throughput']:.4f}"
        )

        print(
            f"Selected power cost: "
            f"{selected_result['energy']:.4f}"
        )


        # ----------------------------------------------------
        # SAVE ONE ROW PER WEIGHT SETTING
        # ----------------------------------------------------

        rows.append({
            "throughput_weight":
                w_t,

            "power_weight":
                w_e,

            "T0_original":
                round(
                    candidates[
                        "original"
                    ]["throughput"],
                    6,
                ),

            "TP_power_only":
                round(
                    candidates[
                        "power_only"
                    ]["throughput"],
                    6,
                ),

            "TR_resource_only":
                round(
                    candidates[
                        "resource_only"
                    ]["throughput"],
                    6,
                ),

            "TJ_joint":
                round(
                    candidates[
                        "joint"
                    ]["throughput"],
                    6,
                ),

            "utility_original":
                round(
                    utilities[
                        "original"
                    ],
                    6,
                ),

            "utility_power_only":
                round(
                    utilities[
                        "power_only"
                    ],
                    6,
                ),

            "utility_resource_only":
                round(
                    utilities[
                        "resource_only"
                    ],
                    6,
                ),

            "utility_joint":
                round(
                    utilities[
                        "joint"
                    ],
                    6,
                ),

            "joint_feasible":
                feasible[
                    "joint"
                ],

            "selected_candidate":
                selected_name,

            "selected_throughput":
                round(
                    selected_result[
                        "throughput"
                    ],
                    6,
                ),

            "selected_power_cost":
                round(
                    selected_result[
                        "energy"
                    ],
                    6,
                ),

            "selected_power":
                str(
                    selected_power
                ),

            "selected_allocation":
                str(
                    selected_allocation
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
        writer.writerows(rows)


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
        "UTILITY SENSITIVITY SUMMARY"
    )

    print(
        "================================================"
    )


    print(
        "\nSelected candidate by weight setting:"
    )

    for row in rows:

        print(
            f"w_T={row['throughput_weight']:.2f}, "
            f"w_E={row['power_weight']:.2f}"
            f" -> "
            f"{row['selected_candidate']}"
        )


    default_row = next(
        row
        for row in rows
        if abs(
            row["throughput_weight"]
            - 0.70
        ) < EPSILON
    )


    print(
        "\nDefault V2 setting:"
    )

    print(
        f"w_T=0.70, w_E=0.30"
    )

    print(
        f"Selected candidate: "
        f"{default_row['selected_candidate']}"
    )

    print(
        f"Throughput: "
        f"{default_row['selected_throughput']:.4f}"
    )

    print(
        f"Power cost: "
        f"{default_row['selected_power_cost']:.4f}"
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
# AUTOMATIC LOGGING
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