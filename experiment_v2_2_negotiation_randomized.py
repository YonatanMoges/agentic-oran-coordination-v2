# experiment_v2_2_negotiation_randomized.py
#
# V2.2 randomized negotiation study.
#
# Purpose:
#   Determine whether bounded second-round Power compromises
#   can produce feasible candidates that improve on the
#   original four-candidate V2 action set.
#
# IMPORTANT:
#   - coordination.py is NOT modified.
#   - This is an exploratory V2.2 experiment.
#   - Negotiation is triggered ONLY for indirect conflicts.
#   - Final feasibility rule remains:
#
#         T(candidate) >= T0
#
#   - Fractions are bounded deterministic compromise settings,
#     not Gemini-generated radio values.


import csv
import os
import random
import shutil
from collections import Counter
from datetime import datetime
from statistics import mean

from environment import ORANEnvironment
from negotiation import should_negotiate


SEED = 20261008
NUM_TRIALS = 5000
EPSILON = 1e-9

POWER_LEVELS = [
    1.0,
    2.0,
    3.0,
]

COMPROMISE_FRACTIONS = [
    0.10,
    0.20,
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
    0.90,
]


# ============================================================
# RANDOM STATE GENERATION
# ============================================================

def random_power(
    rng,
    env,
):
    return {
        bs: rng.choice(
            POWER_LEVELS
        )
        for bs in env.base_stations
    }


def different_power(
    rng,
    env,
    current_power,
):
    while True:

        proposal = random_power(
            rng,
            env,
        )

        if (
            proposal
            != current_power
        ):
            return proposal


def random_allocation(
    rng,
    env,
):
    """
    Generate a valid allocation while ensuring every BS
    receives at least one RBG through one of its served UEs.
    """

    users_by_bs = {
        bs: [
            ue
            for ue in env.users
            if env.serving_bs[ue] == bs
        ]
        for bs in env.base_stations
    }

    allocation = {}

    rbgs = list(
        env.rbgs
    )

    rng.shuffle(
        rbgs
    )

    # First guarantee at least one RBG per BS.
    for bs, rbg in zip(
        env.base_stations,
        rbgs,
    ):

        allocation[
            rbg
        ] = rng.choice(
            users_by_bs[
                bs
            ]
        )

    # Remaining RBGs may go anywhere.
    for rbg in rbgs[
        len(
            env.base_stations
        ):
    ]:

        ue = rng.choice(
            list(
                env.users.keys()
            )
        )

        allocation[
            rbg
        ] = ue

    # Restore deterministic dictionary ordering.
    return {
        rbg: allocation[
            rbg
        ]
        for rbg in env.rbgs
    }


def different_allocation(
    rng,
    env,
    current_allocation,
):
    while True:

        proposal = (
            random_allocation(
                rng,
                env,
            )
        )

        if (
            proposal
            != current_allocation
        ):
            return proposal


def randomize_environment(
    rng,
    env,
):
    """
    Same general stress-test ranges used in the previous
    randomized V2 validation.

    These are simulation ranges, not claimed measurements.
    """

    for ue in env.users:

        serving = (
            env.serving_bs[
                ue
            ]
        )

        direct_gain = rng.uniform(
            0.60,
            1.40,
        )

        cross_ratio = rng.uniform(
            0.05,
            0.60,
        )

        for bs in env.base_stations:

            if (
                bs
                == serving
            ):

                env.channel_gains[
                    ue
                ][
                    bs
                ] = direct_gain

            else:

                env.channel_gains[
                    ue
                ][
                    bs
                ] = (
                    direct_gain
                    * cross_ratio
                )

        env.users[
            ue
        ][
            "buffer"
        ] = rng.uniform(
            20.0,
            100.0,
        )

        env.users[
            ue
        ][
            "arrival_rate"
        ] = rng.uniform(
            2.0,
            10.0,
        )

    env.noise_power = rng.uniform(
        0.05,
        0.20,
    )


# ============================================================
# ORIGINAL V2 CANDIDATES
# ============================================================

def evaluate_original_candidates(
    env,
    current_power,
    power_proposal,
    current_allocation,
    resource_proposal,
):
    return {
        "original": env.evaluate_action(
            current_power,
            current_allocation,
        ),

        "power_only": env.evaluate_action(
            power_proposal,
            current_allocation,
        ),

        "resource_only": env.evaluate_action(
            current_power,
            resource_proposal,
        ),

        "joint": env.evaluate_action(
            power_proposal,
            resource_proposal,
        ),
    }


def best_original_feasible(
    results,
):
    """
    For this exploratory experiment we compare throughput
    only.

    The later coordinator integration will reuse the full
    normalized utility policy.
    """

    t0 = (
        results[
            "original"
        ][
            "throughput"
        ]
    )

    feasible = []

    for name, result in (
        results.items()
    ):

        if (
            result[
                "throughput"
            ]
            + EPSILON
            >= t0
        ):

            feasible.append(
                (
                    name,
                    result,
                )
            )

    return max(
        feasible,
        key=lambda item: (
            item[
                1
            ][
                "throughput"
            ]
        ),
    )


# ============================================================
# POWER NEGOTIATION
# ============================================================

def generate_power_compromise(
    current_power,
    power_proposal,
    changed_bs,
    fraction,
):
    """
    Keep all first-round Power settings, except one changed
    BS is moved to an intermediate point between current
    and proposed power.
    """

    revised = dict(
        power_proposal
    )

    current_value = float(
        current_power[
            changed_bs
        ]
    )

    proposed_value = float(
        power_proposal[
            changed_bs
        ]
    )

    revised_value = (
        current_value
        +
        fraction
        * (
            proposed_value
            - current_value
        )
    )

    revised[
        changed_bs
    ] = round(
        revised_value,
        4,
    )

    return revised


def evaluate_negotiated_power_candidates(
    env,
    current_power,
    power_proposal,
    resource_proposal,
    t0,
):
    """
    Generate a bounded set of intermediate Power
    counterproposals.

    Each revised Power candidate is evaluated jointly with
    the Resource Agent's first-round proposal.
    """

    candidates = []

    changed_bs_list = [
        bs
        for bs in env.base_stations
        if (
            power_proposal[
                bs
            ]
            != current_power[
                bs
            ]
        )
    ]

    for bs in changed_bs_list:

        for fraction in (
            COMPROMISE_FRACTIONS
        ):

            revised_power = (
                generate_power_compromise(
                    current_power=(
                        current_power
                    ),
                    power_proposal=(
                        power_proposal
                    ),
                    changed_bs=bs,
                    fraction=fraction,
                )
            )

            result = (
                env.evaluate_action(
                    revised_power,
                    resource_proposal,
                )
            )

            feasible = (
                result[
                    "throughput"
                ]
                + EPSILON
                >= t0
            )

            candidates.append({
                "changed_bs": bs,
                "fraction": fraction,
                "power": revised_power,
                "result": result,
                "feasible": feasible,
            })

    return candidates


# ============================================================
# MAIN
# ============================================================

def main():

    rng = random.Random(
        SEED
    )

    os.makedirs(
        "results",
        exist_ok=True,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    csv_path = (
        "results/"
        f"v2_2_negotiation_randomized_{timestamp}.csv"
    )

    latest_csv = (
        "results/"
        "v2_2_negotiation_randomized_latest.csv"
    )

    summary_path = (
        "results/"
        f"v2_2_negotiation_randomized_{timestamp}_summary.txt"
    )

    latest_summary = (
        "results/"
        "v2_2_negotiation_randomized_latest_summary.txt"
    )

    rows = []

    classification_counts = Counter()

    negotiation_triggered = 0

    conflicts_with_feasible_compromise = 0

    conflicts_with_improving_compromise = 0

    conflicts_where_original_remains_best = 0

    negotiated_feasibility_violations = 0

    improvements = []

    best_fraction_counts = Counter()

    best_changed_bs_counts = Counter()


    for trial in range(
        1,
        NUM_TRIALS + 1,
    ):

        env = ORANEnvironment(
            scenario="normal"
        )

        randomize_environment(
            rng,
            env,
        )

        current_power = (
            random_power(
                rng,
                env,
            )
        )

        power_proposal = (
            different_power(
                rng,
                env,
                current_power,
            )
        )

        current_allocation = (
            random_allocation(
                rng,
                env,
            )
        )

        resource_proposal = (
            different_allocation(
                rng,
                env,
                current_allocation,
            )
        )


        # ----------------------------------------------------
        # Original V2 evaluations
        # ----------------------------------------------------

        interaction_results = (
            evaluate_original_candidates(
                env=env,
                current_power=(
                    current_power
                ),
                power_proposal=(
                    power_proposal
                ),
                current_allocation=(
                    current_allocation
                ),
                resource_proposal=(
                    resource_proposal
                ),
            )
        )


        t0 = (
            interaction_results[
                "original"
            ][
                "throughput"
            ]
        )

        tp = (
            interaction_results[
                "power_only"
            ][
                "throughput"
            ]
        )

        tr = (
            interaction_results[
                "resource_only"
            ][
                "throughput"
            ]
        )

        tj = (
            interaction_results[
                "joint"
            ][
                "throughput"
            ]
        )


        # ----------------------------------------------------
        # Classification
        # ----------------------------------------------------

        if (
            tp + EPSILON
            < t0
            or tr + EPSILON
            < t0
        ):

            classification = (
                "individual_proposal_issue"
            )

        elif (
            tj + EPSILON
            < min(
                tp,
                tr,
            )
        ):

            classification = (
                "indirect_conflict"
            )

        else:

            classification = (
                "safe_joint"
            )


        classification_counts[
            classification
        ] += 1


        # ----------------------------------------------------
        # No conflict -> no V2.2 negotiation
        # ----------------------------------------------------

        if not should_negotiate(
            interaction_results
        ):

            rows.append({
                "trial": trial,
                "classification": classification,
                "negotiation_triggered": False,
                "T0": round(
                    t0,
                    6,
                ),
                "TP": round(
                    tp,
                    6,
                ),
                "TR": round(
                    tr,
                    6,
                ),
                "TJ": round(
                    tj,
                    6,
                ),
                "best_original_name": "",
                "best_original_throughput": "",
                "feasible_negotiated_candidates": 0,
                "best_negotiated_throughput": "",
                "best_changed_bs": "",
                "best_fraction": "",
                "improvement_vs_best_original": "",
                "negotiated_improved": False,
            })

            continue


        negotiation_triggered += 1


        # ----------------------------------------------------
        # Best original V2 candidate
        # ----------------------------------------------------

        (
            best_original_name,
            best_original_result,
        ) = best_original_feasible(
            interaction_results
        )


        best_original_t = (
            best_original_result[
                "throughput"
            ]
        )


        # ----------------------------------------------------
        # Generate intermediate negotiated candidates
        # ----------------------------------------------------

        negotiated = (
            evaluate_negotiated_power_candidates(
                env=env,
                current_power=(
                    current_power
                ),
                power_proposal=(
                    power_proposal
                ),
                resource_proposal=(
                    resource_proposal
                ),
                t0=t0,
            )
        )


        feasible_negotiated = [
            item
            for item in negotiated
            if item[
                "feasible"
            ]
        ]


        if feasible_negotiated:

            conflicts_with_feasible_compromise += 1


            best_negotiated = max(
                feasible_negotiated,
                key=lambda item: (
                    item[
                        "result"
                    ][
                        "throughput"
                    ]
                ),
            )


            best_negotiated_t = (
                best_negotiated[
                    "result"
                ][
                    "throughput"
                ]
            )


            improvement = (
                best_negotiated_t
                - best_original_t
            )


            improved = (
                improvement
                > EPSILON
            )


            if improved:

                conflicts_with_improving_compromise += 1

                improvements.append(
                    improvement
                )

                best_fraction_counts[
                    best_negotiated[
                        "fraction"
                    ]
                ] += 1

                best_changed_bs_counts[
                    best_negotiated[
                        "changed_bs"
                    ]
                ] += 1

            else:

                conflicts_where_original_remains_best += 1


            if (
                best_negotiated_t
                + EPSILON
                < t0
            ):

                negotiated_feasibility_violations += 1


            row_best_t = (
                round(
                    best_negotiated_t,
                    6,
                )
            )

            row_best_bs = (
                best_negotiated[
                    "changed_bs"
                ]
            )

            row_best_fraction = (
                best_negotiated[
                    "fraction"
                ]
            )

            row_improvement = (
                round(
                    improvement,
                    6,
                )
            )


        else:

            conflicts_where_original_remains_best += 1

            improved = False

            row_best_t = ""
            row_best_bs = ""
            row_best_fraction = ""
            row_improvement = ""


        rows.append({
            "trial": trial,
            "classification": classification,
            "negotiation_triggered": True,
            "T0": round(
                t0,
                6,
            ),
            "TP": round(
                tp,
                6,
            ),
            "TR": round(
                tr,
                6,
            ),
            "TJ": round(
                tj,
                6,
            ),
            "best_original_name": (
                best_original_name
            ),
            "best_original_throughput": round(
                best_original_t,
                6,
            ),
            "feasible_negotiated_candidates": len(
                feasible_negotiated
            ),
            "best_negotiated_throughput": (
                row_best_t
            ),
            "best_changed_bs": (
                row_best_bs
            ),
            "best_fraction": (
                row_best_fraction
            ),
            "improvement_vs_best_original": (
                row_improvement
            ),
            "negotiated_improved": (
                improved
            ),
        })


    # ========================================================
    # SAVE CSV
    # ========================================================

    fieldnames = list(
        rows[
            0
        ].keys()
    )


    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        writer.writerows(
            rows
        )


    shutil.copyfile(
        csv_path,
        latest_csv,
    )


    # ========================================================
    # SUMMARY
    # ========================================================

    feasible_rate = (
        100.0
        * conflicts_with_feasible_compromise
        / negotiation_triggered
        if negotiation_triggered
        else 0.0
    )


    improving_rate = (
        100.0
        * conflicts_with_improving_compromise
        / negotiation_triggered
        if negotiation_triggered
        else 0.0
    )


    mean_improvement = (
        mean(
            improvements
        )
        if improvements
        else 0.0
    )


    summary_lines = [
        "=" * 68,
        "V2.2 RANDOMIZED NEGOTIATION STUDY",
        "=" * 68,
        "",
        f"Seed: {SEED}",
        f"Trials: {NUM_TRIALS}",
        "",
        "INTERACTION CLASSIFICATIONS",
        (
            "safe_joint: "
            f"{classification_counts['safe_joint']}"
        ),
        (
            "individual_proposal_issue: "
            f"{classification_counts['individual_proposal_issue']}"
        ),
        (
            "indirect_conflict: "
            f"{classification_counts['indirect_conflict']}"
        ),
        "",
        "NEGOTIATION",
        (
            "Negotiation triggered: "
            f"{negotiation_triggered}"
        ),
        (
            "Conflicts with at least one "
            "feasible intermediate compromise: "
            f"{conflicts_with_feasible_compromise}/"
            f"{negotiation_triggered} "
            f"({feasible_rate:.2f}%)"
        ),
        (
            "Conflicts where negotiated compromise "
            "beat best original V2 candidate: "
            f"{conflicts_with_improving_compromise}/"
            f"{negotiation_triggered} "
            f"({improving_rate:.2f}%)"
        ),
        (
            "Conflicts where original V2 candidate "
            "remained at least as good: "
            f"{conflicts_where_original_remains_best}"
        ),
        "",
        "SAFETY",
        (
            "Negotiated feasibility violations: "
            f"{negotiated_feasibility_violations}"
        ),
        "",
        "IMPROVEMENT WHEN NEGOTIATION WON",
        (
            "Mean throughput improvement over "
            "best original V2 candidate: "
            f"{mean_improvement:+.6f}"
        ),
        "",
        "BEST COMPROMISE FRACTIONS",
    ]


    for fraction in (
        COMPROMISE_FRACTIONS
    ):

        summary_lines.append(
            f"{fraction:.2f}: "
            f"{best_fraction_counts[fraction]}"
        )


    summary_lines.extend([
        "",
        "BEST CHANGED BS",
    ])


    for bs in [
        "BS1",
        "BS2",
    ]:

        summary_lines.append(
            f"{bs}: "
            f"{best_changed_bs_counts[bs]}"
        )


    summary_lines.extend([
        "",
        "FILES",
        csv_path,
        latest_csv,
        summary_path,
        latest_summary,
    ])


    summary = "\n".join(
        summary_lines
    )


    print(
        summary
    )


    with open(
        summary_path,
        "w",
        encoding="utf-8",
    ) as file:

        file.write(
            summary
            + "\n"
        )


    shutil.copyfile(
        summary_path,
        latest_summary,
    )


if __name__ == "__main__":
    main()