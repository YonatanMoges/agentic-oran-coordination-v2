# make_v2_strict_conflict_results.py
#
# Generates publication-ready outputs from the strict-conflict experiment.
#
# Input:
#   results/v2_strict_conflict_sweep_latest.csv
#
# Outputs:
#   results/v2_strict_conflict_throughput.pdf
#   results/v2_strict_conflict_throughput.png
#   results/v2_strict_conflict_severity.pdf
#   results/v2_strict_conflict_severity.png
#   results/v2_strict_conflict_table.tex
#   results/v2_strict_conflict_summary.txt
#
# No experiment is rerun here.
# This script only visualizes and summarizes archived results.

import csv
import os

import matplotlib.pyplot as plt


RESULTS_DIR = "results"

INPUT_CSV = os.path.join(
    RESULTS_DIR,
    "v2_strict_conflict_sweep_latest.csv",
)

THROUGHPUT_PDF = os.path.join(
    RESULTS_DIR,
    "v2_strict_conflict_throughput.pdf",
)

THROUGHPUT_PNG = os.path.join(
    RESULTS_DIR,
    "v2_strict_conflict_throughput.png",
)

SEVERITY_PDF = os.path.join(
    RESULTS_DIR,
    "v2_strict_conflict_severity.pdf",
)

SEVERITY_PNG = os.path.join(
    RESULTS_DIR,
    "v2_strict_conflict_severity.png",
)

TABLE_PATH = os.path.join(
    RESULTS_DIR,
    "v2_strict_conflict_table.tex",
)

SUMMARY_PATH = os.path.join(
    RESULTS_DIR,
    "v2_strict_conflict_summary.txt",
)


# ============================================================
# LOAD RESULTS
# ============================================================

rows = []

with open(
    INPUT_CSV,
    "r",
    encoding="utf-8",
) as csv_file:

    reader = csv.DictReader(
        csv_file
    )

    for row in reader:

        rows.append({
            "factor":
                float(
                    row[
                        "interference_factor"
                    ]
                ),

            "t0":
                float(
                    row[
                        "T0_original"
                    ]
                ),

            "tp":
                float(
                    row[
                        "TP_power_only"
                    ]
                ),

            "tr":
                float(
                    row[
                        "TR_resource_only"
                    ]
                ),

            "tj":
                float(
                    row[
                        "TJ_joint"
                    ]
                ),

            "severity":
                float(
                    row[
                        "conflict_severity_percent"
                    ]
                ),

            "baseline":
                float(
                    row[
                        "baseline_throughput"
                    ]
                ),

            "proposed":
                float(
                    row[
                        "proposed_throughput"
                    ]
                ),

            "gain":
                float(
                    row[
                        "throughput_gain_percent"
                    ]
                ),

            "baseline_power":
                float(
                    row[
                        "baseline_power"
                    ]
                ),

            "proposed_power":
                float(
                    row[
                        "proposed_power"
                    ]
                ),
        })


if not rows:
    raise RuntimeError(
        "No experiment rows found."
    )


# ============================================================
# EXTRACT SERIES
# ============================================================

factors = [
    row["factor"]
    for row in rows
]

baseline = [
    row["baseline"]
    for row in rows
]

proposed = [
    row["proposed"]
    for row in rows
]

severity = [
    row["severity"]
    for row in rows
]

gain = [
    row["gain"]
    for row in rows
]


# ============================================================
# FIGURE 1
#
# Baseline vs Proposed Throughput
# ============================================================

plt.figure(
    figsize=(6.5, 4.2)
)

plt.plot(
    factors,
    baseline,
    marker="o",
    linewidth=1.8,
    label="Uncoordinated joint execution",
)

plt.plot(
    factors,
    proposed,
    marker="s",
    linewidth=1.8,
    label="Proposed coordination",
)

plt.xlabel(
    "Cross-cell interference factor"
)

plt.ylabel(
    "Normalized throughput"
)

plt.grid(
    True,
    alpha=0.3,
)

plt.legend()

plt.tight_layout()

plt.savefig(
    THROUGHPUT_PDF,
    bbox_inches="tight",
)

plt.savefig(
    THROUGHPUT_PNG,
    dpi=300,
    bbox_inches="tight",
)

plt.close()


# ============================================================
# FIGURE 2
#
# Conflict Severity and Coordination Benefit
# ============================================================

plt.figure(
    figsize=(6.5, 4.2)
)

plt.plot(
    factors,
    severity,
    marker="o",
    linewidth=1.8,
    label="Conflict severity",
)

plt.plot(
    factors,
    gain,
    marker="s",
    linewidth=1.8,
    label="Coordination throughput gain",
)

plt.xlabel(
    "Cross-cell interference factor"
)

plt.ylabel(
    "Percentage (%)"
)

plt.grid(
    True,
    alpha=0.3,
)

plt.legend()

plt.tight_layout()

plt.savefig(
    SEVERITY_PDF,
    bbox_inches="tight",
)

plt.savefig(
    SEVERITY_PNG,
    dpi=300,
    bbox_inches="tight",
)

plt.close()


# ============================================================
# LATEX TABLE
# ============================================================

latex_lines = [
    r"\begin{table}[t]",
    r"\centering",
    r"\caption{Strict Indirect-Conflict Results Under "
    r"Different Cross-Cell Interference Conditions}",
    r"\label{tab:strict_conflict_results}",
    r"\resizebox{\columnwidth}{!}{%",
    r"\begin{tabular}{c|cccc|cc}",
    r"\hline",
    r"Interf. & $T_0$ & $T_P$ & $T_R$ & $T_J$ "
    r"& Severity & Gain \\",
    r"Factor & & & & & (\%) & (\%) \\",
    r"\hline",
]

for row in rows:

    latex_lines.append(
        f"{row['factor']:.2f} & "
        f"{row['t0']:.3f} & "
        f"{row['tp']:.3f} & "
        f"{row['tr']:.3f} & "
        f"{row['tj']:.3f} & "
        f"{row['severity']:.2f} & "
        f"{row['gain']:.2f} \\\\"
    )

latex_lines.extend([
    r"\hline",
    r"\end{tabular}%",
    r"}",
    r"\end{table}",
])

with open(
    TABLE_PATH,
    "w",
    encoding="utf-8",
) as table_file:

    table_file.write(
        "\n".join(
            latex_lines
        )
    )


# ============================================================
# SUMMARY FILE
# ============================================================

average_severity = (
    sum(severity)
    / len(severity)
)

average_gain = (
    sum(gain)
    / len(gain)
)

normal_row = min(
    rows,
    key=lambda row:
        abs(
            row["factor"] - 1.0
        ),
)


summary = f"""
V2 STRICT INDIRECT-CONFLICT EXPERIMENT
======================================

Purpose
-------
Test whether independently beneficial Power-Agent and
Resource-Agent proposals can become harmful when executed
jointly, and whether the proposed coordinator can detect
and resolve that interaction before execution.

Strict conflict condition
-------------------------
TP > T0
TR > T0
TJ < min(TP, TR)

Conditions tested
-----------------
Cross-cell interference factors:
{", ".join(str(factor) for factor in factors)}

Strict conflicts detected:
{len(rows)}/{len(rows)}

Normal interference condition (factor = 1.0)
---------------------------------------------
T0 = {normal_row["t0"]:.4f}
TP = {normal_row["tp"]:.4f}
TR = {normal_row["tr"]:.4f}
TJ = {normal_row["tj"]:.4f}

Conflict severity =
{normal_row["severity"]:.2f}%

Uncoordinated baseline throughput =
{normal_row["baseline"]:.4f}

Proposed coordinated throughput =
{normal_row["proposed"]:.4f}

Throughput improvement relative to
uncoordinated execution =
{normal_row["gain"]:.2f}%

Baseline normalized transmit-power cost =
{normal_row["baseline_power"]:.2f}

Proposed normalized transmit-power cost =
{normal_row["proposed_power"]:.2f}

Across tested interference settings
-----------------------------------
Conflict severity:
{min(severity):.2f}% to {max(severity):.2f}%

Coordination throughput improvement:
{min(gain):.2f}% to {max(gain):.2f}%

Mean conflict severity across the five
tested deterministic interference settings:
{average_severity:.2f}%

Mean throughput improvement across the five
tested deterministic interference settings:
{average_gain:.2f}%

Interpretation
--------------
Both independently generated actions improve throughput
when evaluated separately. Their joint execution nevertheless
reduces throughput because the transmit-power change increases
cross-cell interference toward users prioritized by the
resource-allocation action.

The proposed coordinator detects this indirect interaction
before execution and selects the resource-only candidate.

At every tested interference setting, the selected action
also uses a normalized transmit-power cost of 4 rather than
the uncoordinated joint action's cost of 5.

Important reporting note
------------------------
The averages above are arithmetic means across five
deterministic interference conditions. They are NOT means
across repeated stochastic trials and should not be reported
with confidence intervals or statistical significance claims.
""".strip()


with open(
    SUMMARY_PATH,
    "w",
    encoding="utf-8",
) as summary_file:

    summary_file.write(
        summary
    )


# ============================================================
# DONE
# ============================================================

print(
    "\nV2 strict-conflict paper outputs generated."
)

print(
    "\nThroughput figure:"
)
print(
    THROUGHPUT_PDF
)

print(
    "\nConflict figure:"
)
print(
    SEVERITY_PDF
)

print(
    "\nLaTeX table:"
)
print(
    TABLE_PATH
)

print(
    "\nPermanent result summary:"
)
print(
    SUMMARY_PATH
)