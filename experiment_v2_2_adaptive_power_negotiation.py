# experiment_v2_2_adaptive_power_negotiation.py
#
# Deterministic adaptive Power negotiation.
#
# Purpose:
#
#   After a confirmed indirect conflict, expand the original
#   candidate set with bounded intermediate Power actions:
#
#       P_neg(alpha)
#           =
#       P_current
#           +
#       alpha * (P_proposed - P_current)
#
#   where:
#
#       alpha in {0.01, 0.02, ..., 0.99}
#
#   alpha = 0 would equal full Power concession.
#   alpha = 1 would equal the original joint proposal.
#
#   Those two endpoints already exist in the original
#   candidate set as:
#
#       resource_only   -> alpha = 0
#       joint           -> alpha = 1
#
#   Therefore only the intermediate values need to be added.
#
# IMPORTANT:
#
#   - Negotiation occurs only for indirect conflicts.
#   - Every candidate must satisfy:
#
#         T(a) >= T0
#
#   - Original and augmented decisions use the SAME
#     normalization constants.
#
#   - Gemini is NOT involved.
#
#   - coordination.py remains unchanged.


import csv
import os
import random
import shutil

from collections import Counter
from datetime import datetime
from statistics import mean, median

from environment import ORANEnvironment


# ============================================================
# EXPERIMENT SETTINGS
# ============================================================

SEED = 20261008

NUM_TRIALS = 5000

EPSILON = 1e-9


THROUGHPUT_WEIGHT = 0.70

ENERGY_WEIGHT = 0.30


POWER_LEVELS = [
    1.0,
    2.0,
    3.0,
]


# 0.01, 0.02, ..., 0.99
ALPHA_VALUES = [
    i / 100.0
    for i in range(
        1,
        100,
    )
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
    Generate a valid allocation while ensuring every
    base station receives at least one RBG.
    """

    users_by_bs = {
        bs: [
            ue
            for ue in env.users
            if (
                env.serving_bs[
                    ue
                ]
                == bs
            )
        ]
        for bs in env.base_stations
    }


    rbgs = list(
        env.rbgs
    )

    rng.shuffle(
        rbgs
    )


    allocation = {}


    # Guarantee at least one RBG per BS.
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


    # Remaining RBGs may serve any UE.
    for rbg in rbgs[
        len(
            env.base_stations
        ):
    ]:

        allocation[
            rbg
        ] = rng.choice(
            list(
                env.users.keys()
            )
        )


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

        proposal = random_allocation(
            rng,
            env,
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
    Same randomized stress-test ranges used in the
    previous negotiation experiments.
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
# ORIGINAL CANDIDATES
# ============================================================

def build_original_candidates(
    env,
    current_power,
    power_proposal,
    current_allocation,
    resource_proposal,
):

    configurations = {
        "original": {
            "power": current_power,
            "allocation": current_allocation,
        },

        "power_only": {
            "power": power_proposal,
            "allocation": current_allocation,
        },

        "resource_only": {
            "power": current_power,
            "allocation": resource_proposal,
        },

        "joint": {
            "power": power_proposal,
            "allocation": resource_proposal,
        },
    }


    candidates = {}


    for name, config in configurations.items():

        candidates[
            name
        ] = {
            "name": name,

            "source": (
                "original_candidate_set"
            ),

            "power": dict(
                config[
                    "power"
                ]
            ),

            "allocation": dict(
                config[
                    "allocation"
                ]
            ),

            "result": env.evaluate_action(
                config[
                    "power"
                ],
                config[
                    "allocation"
                ],
            ),
        }


    return candidates


# ============================================================
# INTERACTION CLASSIFICATION
# ============================================================

def classify_interaction(
    candidates,
):

    t0 = (
        candidates[
            "original"
        ][
            "result"
        ][
            "throughput"
        ]
    )


    tp = (
        candidates[
            "power_only"
        ][
            "result"
        ][
            "throughput"
        ]
    )


    tr = (
        candidates[
            "resource_only"
        ][
            "result"
        ][
            "throughput"
        ]
    )


    tj = (
        candidates[
            "joint"
        ][
            "result"
        ][
            "throughput"
        ]
    )


    if (
        tp + EPSILON
        < t0
        or tr + EPSILON
        < t0
    ):

        return (
            "individual_proposal_issue"
        )


    if (
        tj + EPSILON
        < min(
            tp,
            tr,
        )
    ):

        return (
            "indirect_conflict"
        )


    return (
        "safe_joint"
    )


# ============================================================
# ADAPTIVE POWER NEGOTIATION
# ============================================================

def interpolate_power_action(
    current_power,
    power_proposal,
    alpha,
):
    """
    Interpolate the COMPLETE Power action vector.

        P_neg =
            P_current
            +
            alpha * (
                P_proposed
                -
                P_current
            )

    Example:

        current:
            BS1 = 2
            BS2 = 2

        proposed:
            BS1 = 3
            BS2 = 1

        alpha = 0.5

        negotiated:
            BS1 = 2.5
            BS2 = 1.5
    """

    negotiated = {}


    for bs in current_power:

        current_value = float(
            current_power[
                bs
            ]
        )


        proposed_value = float(
            power_proposal[
                bs
            ]
        )


        negotiated_value = (
            current_value
            +
            alpha
            * (
                proposed_value
                - current_value
            )
        )


        negotiated[
            bs
        ] = round(
            negotiated_value,
            4,
        )


    return negotiated


def generate_negotiated_candidates(
    env,
    current_power,
    power_proposal,
    resource_proposal,
):
    """
    Generate the bounded intermediate Power action set.

    Every intermediate Power action is evaluated jointly
    with the Resource Agent's first-round proposal.
    """

    candidates = {}


    for index, alpha in enumerate(
        ALPHA_VALUES,
        start=1,
    ):

        negotiated_power = (
            interpolate_power_action(
                current_power=(
                    current_power
                ),
                power_proposal=(
                    power_proposal
                ),
                alpha=alpha,
            )
        )


        name = (
            f"negotiated_alpha_"
            f"{index:02d}"
        )


        candidates[
            name
        ] = {
            "name": name,

            "source": (
                "negotiated"
            ),

            "alpha": alpha,

            "power": (
                negotiated_power
            ),

            "allocation": dict(
                resource_proposal
            ),

            "result": (
                env.evaluate_action(
                    negotiated_power,
                    resource_proposal,
                )
            ),
        }


    return candidates


# ============================================================
# SHARED NORMALIZATION
# ============================================================

def calculate_shared_normalization(
    complete_candidate_set,
):

    max_throughput = max(
        item[
            "result"
        ][
            "throughput"
        ]
        for item in (
            complete_candidate_set.values()
        )
    )


    max_energy = max(
        item[
            "result"
        ][
            "energy"
        ]
        for item in (
            complete_candidate_set.values()
        )
    )


    return (
        max_throughput,
        max_energy,
    )


def evaluate_candidates(
    candidates,
    baseline_throughput,
    max_throughput,
    max_energy,
):

    evaluated = {}


    for name, item in candidates.items():

        throughput = (
            item[
                "result"
            ][
                "throughput"
            ]
        )


        energy = (
            item[
                "result"
            ][
                "energy"
            ]
        )


        throughput_feasible = (
            throughput
            + EPSILON
            >= baseline_throughput
        )


        normalized_throughput = (
            throughput
            / max_throughput
            if max_throughput > 0
            else 0.0
        )


        normalized_energy = (
            energy
            / max_energy
            if max_energy > 0
            else 0.0
        )


        utility = (
            THROUGHPUT_WEIGHT
            * normalized_throughput
            -
            ENERGY_WEIGHT
            * normalized_energy
        )


        evaluated[
            name
        ] = dict(
            item
        )


        evaluated[
            name
        ][
            "throughput_feasible"
        ] = (
            throughput_feasible
        )


        evaluated[
            name
        ][
            "normalized_throughput"
        ] = (
            normalized_throughput
        )


        evaluated[
            name
        ][
            "normalized_energy"
        ] = (
            normalized_energy
        )


        evaluated[
            name
        ][
            "utility"
        ] = utility


    return evaluated


def select_best_candidate(
    evaluated,
):
    """
    Select highest-utility candidate among feasible actions.
    """

    best = None


    for item in evaluated.values():

        if not item[
            "throughput_feasible"
        ]:
            continue


        if (
            best is None
            or item[
                "utility"
            ]
            > best[
                "utility"
            ]
            + EPSILON
        ):

            best = item


    return best


# ============================================================
# MAIN EXPERIMENT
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
        "v2_2_adaptive_power_negotiation_"
        f"{timestamp}.csv"
    )


    latest_csv = (
        "results/"
        "v2_2_adaptive_power_negotiation_latest.csv"
    )


    summary_path = (
        "results/"
        "v2_2_adaptive_power_negotiation_"
        f"{timestamp}_summary.txt"
    )


    latest_summary = (
        "results/"
        "v2_2_adaptive_power_negotiation_latest_summary.txt"
    )


    rows = []


    classification_counts = Counter()


    conflict_count = 0


    negotiated_selected = 0

    original_selected = 0


    alpha_counts = Counter()


    feasibility_violations = 0


    throughput_differences = []

    energy_differences = []

    utility_differences = []


    selected_alphas = []


    negotiated_t_differences = []

    negotiated_energy_differences = []

    negotiated_utility_differences = []


    # ========================================================
    # TRIAL LOOP
    # ========================================================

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
        # Original four candidates
        # ----------------------------------------------------

        original_candidates = (
            build_original_candidates(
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


        classification = (
            classify_interaction(
                original_candidates
            )
        )


        classification_counts[
            classification
        ] += 1


        # Negotiation is only for indirect conflicts.
        if (
            classification
            != "indirect_conflict"
        ):

            continue


        conflict_count += 1


        baseline_throughput = (
            original_candidates[
                "original"
            ][
                "result"
            ][
                "throughput"
            ]
        )


        # ----------------------------------------------------
        # Generate adaptive negotiation candidates
        # ----------------------------------------------------

        negotiated_candidates = (
            generate_negotiated_candidates(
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
            )
        )


        complete_candidate_set = {
            **original_candidates,
            **negotiated_candidates,
        }


        # ----------------------------------------------------
        # Shared normalization
        # ----------------------------------------------------

        (
            max_throughput,
            max_energy,
        ) = calculate_shared_normalization(
            complete_candidate_set
        )


        # ----------------------------------------------------
        # Original candidate decision
        # ----------------------------------------------------

        original_evaluated = (
            evaluate_candidates(
                candidates=(
                    original_candidates
                ),
                baseline_throughput=(
                    baseline_throughput
                ),
                max_throughput=(
                    max_throughput
                ),
                max_energy=(
                    max_energy
                ),
            )
        )


        original_choice = (
            select_best_candidate(
                original_evaluated
            )
        )


        # ----------------------------------------------------
        # Adaptive negotiation decision
        # ----------------------------------------------------

        augmented_evaluated = (
            evaluate_candidates(
                candidates=(
                    complete_candidate_set
                ),
                baseline_throughput=(
                    baseline_throughput
                ),
                max_throughput=(
                    max_throughput
                ),
                max_energy=(
                    max_energy
                ),
            )
        )


        augmented_choice = (
            select_best_candidate(
                augmented_evaluated
            )
        )


        selected_negotiated = (
            augmented_choice[
                "source"
            ]
            == "negotiated"
        )


        if selected_negotiated:

            negotiated_selected += 1


            alpha = (
                augmented_choice[
                    "alpha"
                ]
            )


            alpha_counts[
                alpha
            ] += 1


            selected_alphas.append(
                alpha
            )

        else:

            original_selected += 1


        # ----------------------------------------------------
        # Outcome differences
        # ----------------------------------------------------

        original_t = (
            original_choice[
                "result"
            ][
                "throughput"
            ]
        )


        augmented_t = (
            augmented_choice[
                "result"
            ][
                "throughput"
            ]
        )


        original_energy = (
            original_choice[
                "result"
            ][
                "energy"
            ]
        )


        augmented_energy = (
            augmented_choice[
                "result"
            ][
                "energy"
            ]
        )


        original_utility = (
            original_choice[
                "utility"
            ]
        )


        augmented_utility = (
            augmented_choice[
                "utility"
            ]
        )


        throughput_difference = (
            augmented_t
            - original_t
        )


        energy_difference = (
            augmented_energy
            - original_energy
        )


        utility_difference = (
            augmented_utility
            - original_utility
        )


        throughput_differences.append(
            throughput_difference
        )


        energy_differences.append(
            energy_difference
        )


        utility_differences.append(
            utility_difference
        )


        if selected_negotiated:

            negotiated_t_differences.append(
                throughput_difference
            )


            negotiated_energy_differences.append(
                energy_difference
            )


            negotiated_utility_differences.append(
                utility_difference
            )


        throughput_feasible = (
            augmented_t
            + EPSILON
            >= baseline_throughput
        )


        if not throughput_feasible:

            feasibility_violations += 1


        # ----------------------------------------------------
        # Save conflict row
        # ----------------------------------------------------

        rows.append({
            "trial": trial,

            "classification": (
                classification
            ),

            "T0": round(
                baseline_throughput,
                6,
            ),

            "shared_Tmax": round(
                max_throughput,
                6,
            ),

            "shared_Emax": round(
                max_energy,
                6,
            ),

            "current_power": repr(
                current_power
            ),

            "power_proposal": repr(
                power_proposal
            ),

            "original_selected": (
                original_choice[
                    "name"
                ]
            ),

            "original_throughput": round(
                original_t,
                6,
            ),

            "original_energy": round(
                original_energy,
                6,
            ),

            "original_utility": round(
                original_utility,
                6,
            ),

            "augmented_selected": (
                augmented_choice[
                    "name"
                ]
            ),

            "augmented_source": (
                augmented_choice[
                    "source"
                ]
            ),

            "selected_alpha": (
                augmented_choice.get(
                    "alpha",
                    "",
                )
            ),

            "augmented_power": repr(
                augmented_choice[
                    "power"
                ]
            ),

            "augmented_throughput": round(
                augmented_t,
                6,
            ),

            "augmented_energy": round(
                augmented_energy,
                6,
            ),

            "augmented_utility": round(
                augmented_utility,
                6,
            ),

            "throughput_difference": round(
                throughput_difference,
                6,
            ),

            "energy_difference": round(
                energy_difference,
                6,
            ),

            "utility_difference": round(
                utility_difference,
                6,
            ),

            "throughput_feasible": (
                throughput_feasible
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

    negotiation_selection_rate = (
        100.0
        * negotiated_selected
        / conflict_count
        if conflict_count
        else 0.0
    )


    mean_t_difference = (
        mean(
            throughput_differences
        )
        if throughput_differences
        else 0.0
    )


    mean_energy_difference = (
        mean(
            energy_differences
        )
        if energy_differences
        else 0.0
    )


    mean_utility_difference = (
        mean(
            utility_differences
        )
        if utility_differences
        else 0.0
    )


    mean_negotiated_t_difference = (
        mean(
            negotiated_t_differences
        )
        if negotiated_t_differences
        else 0.0
    )


    mean_negotiated_energy_difference = (
        mean(
            negotiated_energy_differences
        )
        if negotiated_energy_differences
        else 0.0
    )


    mean_negotiated_utility_difference = (
        mean(
            negotiated_utility_differences
        )
        if negotiated_utility_differences
        else 0.0
    )


    if selected_alphas:

        min_alpha = min(
            selected_alphas
        )

        max_alpha = max(
            selected_alphas
        )

        mean_alpha = mean(
            selected_alphas
        )

        median_alpha = median(
            selected_alphas
        )

    else:

        min_alpha = 0.0
        max_alpha = 0.0
        mean_alpha = 0.0
        median_alpha = 0.0


    most_common_alphas = (
        alpha_counts.most_common(
            10
        )
    )


    summary_lines = [
        "=" * 76,

        "ADAPTIVE POWER NEGOTIATION STUDY",

        "=" * 76,

        "",

        f"Seed: {SEED}",

        f"Trials: {NUM_TRIALS}",

        (
            "Alpha search: "
            "0.01 to 0.99 "
            "in increments of 0.01"
        ),

        (
            "Utility weights: "
            f"T={THROUGHPUT_WEIGHT:.2f}, "
            f"E={ENERGY_WEIGHT:.2f}"
        ),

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

        "INDIRECT-CONFLICT DECISIONS",

        (
            "Indirect conflicts evaluated: "
            f"{conflict_count}"
        ),

        (
            "Negotiated candidate selected: "
            f"{negotiated_selected}/"
            f"{conflict_count} "
            f"({negotiation_selection_rate:.2f}%)"
        ),

        (
            "Original candidate retained: "
            f"{original_selected}/"
            f"{conflict_count}"
        ),

        "",

        "SAFETY",

        (
            "Throughput-feasibility violations: "
            f"{feasibility_violations}"
        ),

        "",

        "ALL INDIRECT CONFLICTS",

        (
            "Mean throughput difference "
            "(adaptive - original): "
            f"{mean_t_difference:+.6f}"
        ),

        (
            "Mean energy difference "
            "(adaptive - original): "
            f"{mean_energy_difference:+.6f}"
        ),

        (
            "Mean utility difference "
            "(adaptive - original): "
            f"{mean_utility_difference:+.6f}"
        ),

        "",

        "WHEN NEGOTIATION WAS SELECTED",

        (
            "Mean throughput difference: "
            f"{mean_negotiated_t_difference:+.6f}"
        ),

        (
            "Mean energy difference: "
            f"{mean_negotiated_energy_difference:+.6f}"
        ),

        (
            "Mean utility difference: "
            f"{mean_negotiated_utility_difference:+.6f}"
        ),

        "",

        "SELECTED ALPHA STATISTICS",

        (
            "Minimum selected alpha: "
            f"{min_alpha:.2f}"
        ),

        (
            "Maximum selected alpha: "
            f"{max_alpha:.2f}"
        ),

        (
            "Mean selected alpha: "
            f"{mean_alpha:.4f}"
        ),

        (
            "Median selected alpha: "
            f"{median_alpha:.4f}"
        ),

        "",

        "MOST COMMON SELECTED ALPHAS",
    ]


    if most_common_alphas:

        for alpha, count in (
            most_common_alphas
        ):

            summary_lines.append(
                f"{alpha:.2f}: "
                f"{count}"
            )

    else:

        summary_lines.append(
            "None"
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