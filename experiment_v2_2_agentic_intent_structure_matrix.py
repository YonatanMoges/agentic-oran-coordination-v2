# experiment_v2_2_agentic_intent_structure_matrix.py
#
# Resumable 5 x 3 evaluation of the preview-aware
# agentic coordination pipeline.
#
# Improvements:
#
#   1. Saves successful cases immediately.
#   2. Resumes from already completed cases.
#   3. Stops immediately on Gemini quota exhaustion.
#   4. Does NOT contaminate the agentic-results CSV with
#      quota-exhaustion fallback cases.
#
# The previous quota-failure run remains useful separately
# as fallback-resilience evidence.

import time
import csv
import json
import os
import sys


from environment import ORANEnvironment

from agentic_coordination_v2_2 import (
    preview_aware_agentic_coordination,
)

# ============================================================
# GEMINI KEY CHECK
# ============================================================

if not os.getenv(
    "GEMINI_API_KEY"
):
    raise RuntimeError(
        "GEMINI_API_KEY is not set. "
        "Load the key before running the "
        "agentic matrix experiment."
    )

INPUT_FILE = (
    "results/"
    "v2_2_conflict_structures.json"
)


OUTPUT_FILE = (
    "results/"
    "v2_2_agentic_intent_structure_matrix_live.csv"
)


ARCHETYPE_ORDER = [
    "power_only",
    "resource_only",
    "moderate_power",
    "moderate_resource",
    "revise_both",
]


REFERENCE_TO_STRATEGY = {
    "power_only": "prefer_power",
    "resource_only": "prefer_resource",
    "moderate_power": "moderate_power",
    "moderate_resource": "moderate_resource",
    "revise_both": "revise_both",
}


OPERATOR_INTENTS = [
    "balanced",
    "throughput",
    "energy",
]


EXPECTED_POLICY = {
    "balanced": "balanced",
    "throughput": "throughput_focused",
    "energy": "energy_aware",
}


FIELDNAMES = [
    "case",
    "reference_structure",
    "balanced_reference_strategy",
    "operator_intent",
    "expected_policy",
    "selected_policy",
    "policy_match",
    "selected_strategy",
    "balanced_reference_strategy_match",
    "final_candidate",
    "final_throughput",
    "final_energy",
    "throughput_feasible",
    "used_fallback",
    "confidence",
    "latency_seconds",
    "reason",
]


# ============================================================
# HELPERS
# ============================================================

def is_api_unavailable(
    decision,
):
    """
    Detect infrastructure/API failures that should not be
    counted as valid agentic matrix observations.

    These cases are handled safely by deterministic fallback
    but belong in reliability/fallback evaluation rather than
    policy/strategy sensitivity evaluation.
    """

    if not decision.get(
        "used_fallback",
        False,
    ):
        return False


    reason = str(
        decision.get(
            "reason",
            ""
        )
    )


    api_failure_markers = [
        "429",
        "RESOURCE_EXHAUSTED",
        "Quota exceeded",
        "quota exceeded",
        "503",
        "UNAVAILABLE",
        "high demand",
    ]


    return any(
        marker in reason
        for marker in api_failure_markers
    )


def save_rows(
    rows,
):
    """
    Save all currently completed valid experiment rows.
    """

    os.makedirs(
        "results",
        exist_ok=True,
    )


    with open(
        OUTPUT_FILE,
        "w",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=FIELDNAMES,
        )

        writer.writeheader()

        writer.writerows(
            rows
        )


def load_existing_rows():
    """
    Resume previously completed cases if the live-results
    file already exists.
    """

    if not os.path.exists(
        OUTPUT_FILE
    ):
        return []


    rows = []


    with open(
        OUTPUT_FILE,
        "r",
        newline="",
    ) as file:

        reader = csv.DictReader(
            file
        )


        for row in reader:

            # Restore useful field types.
            row[
                "case"
            ] = int(
                row[
                    "case"
                ]
            )


            row[
                "policy_match"
            ] = (
                row[
                    "policy_match"
                ]
                == "True"
            )


            row[
                "balanced_reference_strategy_match"
            ] = (
                row[
                    "balanced_reference_strategy_match"
                ]
                == "True"
            )


            row[
                "throughput_feasible"
            ] = (
                row[
                    "throughput_feasible"
                ]
                == "True"
            )


            row[
                "used_fallback"
            ] = (
                row[
                    "used_fallback"
                ]
                == "True"
            )


            row[
                "final_throughput"
            ] = float(
                row[
                    "final_throughput"
                ]
            )


            row[
                "final_energy"
            ] = float(
                row[
                    "final_energy"
                ]
            )


            row[
                "confidence"
            ] = float(
                row[
                    "confidence"
                ]
            )


            if (
                row[
                    "latency_seconds"
                ]
                not in {
                    "",
                    "None",
                }
            ):

                row[
                    "latency_seconds"
                ] = float(
                    row[
                        "latency_seconds"
                    ]
                )


            rows.append(
                row
            )


    return rows


# ============================================================
# LOAD DISCOVERED CONFLICT STRUCTURES
# ============================================================

with open(
    INPUT_FILE,
    "r",
) as file:

    discovered = json.load(
        file
    )


rows = (
    load_existing_rows()
)


completed_cases = {
    (
        row[
            "reference_structure"
        ],
        row[
            "operator_intent"
        ],
    )
    for row in rows
}


print()
print("========================================")
print("V2.2 AGENTIC INTENT x STRUCTURE MATRIX")
print("========================================")

print(
    "Target cases: 15"
)

print(
    "Previously completed:",
    len(
        completed_cases
    ),
)

print(
    "Remaining:",
    15
    - len(
        completed_cases
    ),
)


quota_exhausted = False

case_number = 0


# ============================================================
# MATRIX
# ============================================================

for reference_label in (
    ARCHETYPE_ORDER
):

    record = (
        discovered[
            reference_label
        ]
    )


    expected_strategy = (
        REFERENCE_TO_STRATEGY[
            reference_label
        ]
    )


    for operator_intent in (
        OPERATOR_INTENTS
    ):

        case_number += 1


        case_key = (
            reference_label,
            operator_intent,
        )


        # ----------------------------------------------------
        # RESUME SUPPORT
        # ----------------------------------------------------

        if (
            case_key
            in completed_cases
        ):

            print()

            print(
                f"CASE {case_number}/15 "
                f"already completed — skipping."
            )

            continue


        print()
        print("========================================")

        print(
            f"CASE {case_number}/15"
        )

        print(
            "Structure:",
            reference_label,
        )

        print(
            "Operator intent:",
            operator_intent,
        )

        print("========================================")


        # ----------------------------------------------------
        # RESTORE ENVIRONMENT
        # ----------------------------------------------------

        env = ORANEnvironment(
            scenario="normal"
        )


        env.channel_gains = (
            record[
                "channel_gains"
            ]
        )


        env.noise_power = float(
            record[
                "noise_power"
            ]
        )


        env.users = (
            record[
                "users"
            ]
        )


        current_power = (
            record[
                "current_power"
            ]
        )


        current_allocation = (
            record[
                "current_allocation"
            ]
        )


        power_proposal = (
            record[
                "power_proposal"
            ]
        )


        resource_proposal = (
            record[
                "resource_proposal"
            ]
        )


        # ----------------------------------------------------
        # COMPLETE AGENTIC PIPELINE
        # ----------------------------------------------------

        (
            final_power,
            final_allocation,
            log,

        ) = preview_aware_agentic_coordination(

            env=env,

            current_power=(
                current_power
            ),

            current_allocation=(
                current_allocation
            ),

            power_proposal=(
                power_proposal
            ),

            resource_proposal=(
                resource_proposal
            ),

            operator_priority=(
                operator_intent
            ),

            throughput_trend="stable",
        )


        decision = (
                    log[
                        "supervisory_decision"
                    ]
                )
                # --------------------------------------------------------
        # INVALID AGENTIC OBSERVATION CHECK
        #
        # Any supervisor fallback means Gemini did not provide
        # a valid live supervisory decision.
        #
        # Such cases may be useful for a separate robustness
        # experiment, but they must NOT enter this matrix.
        # --------------------------------------------------------

        if decision.get(
            "used_fallback",
            False,
        ):

            print()
            print(
                "GEMINI SUPERVISOR FALLBACK."
            )

            print(
                "This case will NOT be added "
                "to the agentic-results CSV."
            )

            print(
                "Reason:",
                decision[
                    "reason"
                ],
            )

            save_rows(
                rows
            )

            print()
            print(
                "Experiment paused. "
                "Run the same script again to resume."
            )

            sys.exit(
                0
            )


        metadata = (
            log[
                "supervisor_metadata"
            ]
        )


        # ----------------------------------------------------
        # QUOTA CHECK
        #
        # IMPORTANT:
        # Do this BEFORE storing the row.
        #
        # Quota failure is useful fallback evidence, but it
        # is NOT a valid agentic matrix observation.
        # ----------------------------------------------------

        if (
            is_api_unavailable(
                decision
            )
        ):

            quota_exhausted = True


            print()
            print(
                "GEMINI API TEMPORARILY UNAVAILABLE."
            )

            print(
                "This case will NOT be added "
                "to the agentic-results CSV."
            )

            print(
                "Completed cases have been preserved."
            )

            print(
                "Reason:",
                decision[
                    "reason"
                ],
            )


            print(
                "Waiting 15 seconds before next Gemini call...",
                flush=True,
            )

            time.sleep(
                15
            )


            break


        coordination = (
            log[
                "coordination_log"
            ]
        )


        selected_policy = (
            decision[
                "selected_policy"
            ]
        )


        selected_strategy = (
            decision[
                "selected_strategy"
            ]
        )


        expected_policy = (
            EXPECTED_POLICY[
                operator_intent
            ]
        )


        policy_match = (
            selected_policy
            == expected_policy
        )


        strategy_match = (
            selected_strategy
            == expected_strategy
        )


        # ----------------------------------------------------
        # FINAL ACTION
        # ----------------------------------------------------

        if (
            coordination[
                "coordination_type"
            ]
            == "agentic_mitigation"
        ):

            final_candidate = (
                coordination[
                    "final_candidate"
                ]
            )

            final_throughput = (
                coordination[
                    "final_throughput"
                ]
            )

            final_energy = (
                coordination[
                    "final_energy"
                ]
            )

            throughput_feasible = (
                coordination[
                    "throughput_feasible"
                ]
            )

        else:

            final_result = (
                env.evaluate_action(
                    final_power,
                    final_allocation,
                )
            )


            final_candidate = (
                "deterministic_fallback"
            )


            final_throughput = (
                final_result[
                    "throughput"
                ]
            )


            final_energy = (
                final_result[
                    "energy"
                ]
            )


            baseline_throughput = (
                log[
                    "interaction"
                ][
                    "original"
                ][
                    "throughput"
                ]
            )


            throughput_feasible = (
                final_throughput
                >= baseline_throughput
            )


        # ----------------------------------------------------
        # PRINT RESULT
        # ----------------------------------------------------

        print(
            "Selected policy:",
            selected_policy,
        )

        print(
            "Expected policy:",
            expected_policy,
        )

        print(
            "Policy match:",
            policy_match,
        )

        print(
            "Selected strategy:",
            selected_strategy,
        )

        print(
            "Balanced reference strategy:",
            expected_strategy,
        )

        print(
            "Balanced reference match:",
            strategy_match,
        )

        print(
            "Final candidate:",
            final_candidate,
        )

        print(
            "Final throughput:",
            round(
                final_throughput,
                4,
            ),
        )

        print(
            "Final energy:",
            round(
                final_energy,
                4,
            ),
        )

        print(
            "Fallback:",
            decision[
                "used_fallback"
            ],
        )

        print(
            "Safety:",
            throughput_feasible,
        )

        print(
            "Confidence:",
            decision[
                "confidence"
            ],
        )

        print(
            "Reason:",
            decision[
                "reason"
            ],
        )


        # ----------------------------------------------------
        # SAVE VALID CASE
        # ----------------------------------------------------

        row = {

            "case": (
                case_number
            ),

            "reference_structure": (
                reference_label
            ),

            "balanced_reference_strategy": (
                expected_strategy
            ),

            "operator_intent": (
                operator_intent
            ),

            "expected_policy": (
                expected_policy
            ),

            "selected_policy": (
                selected_policy
            ),

            "policy_match": (
                policy_match
            ),

            "selected_strategy": (
                selected_strategy
            ),

            "balanced_reference_strategy_match": (
                strategy_match
            ),

            "final_candidate": (
                final_candidate
            ),

            "final_throughput": (
                final_throughput
            ),

            "final_energy": (
                final_energy
            ),

            "throughput_feasible": (
                throughput_feasible
            ),

            "used_fallback": (
                decision[
                    "used_fallback"
                ]
            ),

            "confidence": (
                decision[
                    "confidence"
                ]
            ),

            "latency_seconds": (
                metadata.get(
                    "latency_seconds"
                )
            ),

            "reason": (
                decision[
                    "reason"
                ]
            ),
        }


        rows.append(
            row
        )


        completed_cases.add(
            case_key
        )


        # Save after EVERY valid Gemini case.
        save_rows(
            rows
        )


    if quota_exhausted:

        break


# ============================================================
# SUMMARY
# ============================================================

print()
print("========================================")
print("CURRENT MATRIX STATUS")
print("========================================")

print(
    "Valid completed cases:",
    len(
        rows
    ),
    "/ 15",
)


if rows:

    policy_matches = sum(
        row[
            "policy_match"
        ]
        for row in rows
    )


    fallbacks = sum(
        row[
            "used_fallback"
        ]
        for row in rows
    )


    safety_violations = sum(
        not row[
            "throughput_feasible"
        ]
        for row in rows
    )


    distinct_strategies = sorted(
        {
            row[
                "selected_strategy"
            ]
            for row in rows
        }
    )


    balanced_rows = [
        row
        for row in rows
        if row[
            "operator_intent"
        ]
        == "balanced"
    ]


    balanced_matches = sum(
        row[
            "balanced_reference_strategy_match"
        ]
        for row in balanced_rows
    )


    print(
        "Policy-intent matches:",
        policy_matches,
        "/",
        len(
            rows
        ),
    )

    print(
        "Balanced strategy-reference matches:",
        balanced_matches,
        "/",
        len(
            balanced_rows
        ),
    )

    print(
        "Distinct strategies:",
        distinct_strategies,
    )

    print(
        "Fallbacks:",
        fallbacks,
    )

    print(
        "Safety violations:",
        safety_violations,
    )


print(
    "Results file:",
    OUTPUT_FILE,
)


if quota_exhausted:

    print()
    print(
        "Experiment paused because Gemini quota "
        "was exhausted."
    )

    print(
        "Run this same script later to resume."
    )

elif (
    len(
        rows
    )
    == 15
):

    print()
    print(
        "All 15 cases completed successfully."
    )


print()
print("========================================")
print("RUN COMPLETE")
print("========================================")