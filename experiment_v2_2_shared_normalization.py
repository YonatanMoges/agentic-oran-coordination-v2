# experiment_v2_2_shared_normalization.py
#
# Shared-normalization comparison for bounded negotiation.
#
# Purpose:
#
#   Compare:
#
#       original four-candidate coordination
#
#   against:
#
#       original four candidates
#       +
#       bounded negotiated Power candidates
#
#   using EXACTLY the same normalization constants.
#
# This fixes a methodological issue in earlier exploratory
# experiments where the two candidate sets could be scored
# using different Tmax and Emax values.
#
# Both systems therefore use:
#
#   feasibility:
#
#       T(a) >= T0
#
#   utility:
#
#       U(a) =
#           wT * T(a)/Tmax
#           -
#           wE * E(a)/Emax
#
# where Tmax and Emax are computed ONCE from the complete
# augmented candidate set.
#
# Negotiation is evaluated only for indirect conflicts.
#
# coordination.py remains unchanged.


import csv
import os
import random
import shutil

from collections import Counter
from datetime import datetime
from statistics import mean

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


COMPROMISE_FRACTIONS = [
    0.01,
    0.025,
    0.05,
    0.075,
    0.10,
    0.15,
    0.20,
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
    Generate a valid allocation while ensuring each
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


    # Guarantee one RBG per BS.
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
    Same stress-test ranges used in the preceding
    randomized negotiation experiments.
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
                ] = (
                    direct_gain
                )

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
            "allocation": (
                current_allocation
            ),
        },

        "power_only": {
            "power": power_proposal,
            "allocation": (
                current_allocation
            ),
        },

        "resource_only": {
            "power": current_power,
            "allocation": (
                resource_proposal
            ),
        },

        "joint": {
            "power": power_proposal,
            "allocation": (
                resource_proposal
            ),
        },
    }


    candidates = {}


    for name, config in (
        configurations.items()
    ):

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

            "result": (
                env.evaluate_action(
                    config[
                        "power"
                    ],
                    config[
                        "allocation"
                    ],
                )
            ),
        }


    return candidates


# ============================================================
# CLASSIFICATION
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
# NEGOTIATED CANDIDATES
# ============================================================

def generate_negotiated_candidates(
    env,
    current_power,
    power_proposal,
    resource_proposal,
):
    """
    Generate bounded intermediate Power counterproposals.

    A changed BS retains only a fraction of its proposed
    movement away from the current setting.

    Example:

        current = 2.0
        proposal = 3.0
        fraction = 0.01

        revised = 2.01
    """

    candidates = {}


    changed_bs_list = [
        bs
        for bs in env.base_stations
        if (
            current_power[
                bs
            ]
            != power_proposal[
                bs
            ]
        )
    ]


    counter = 0


    for bs in changed_bs_list:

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


        for fraction in (
            COMPROMISE_FRACTIONS
        ):

            counter += 1


            revised_power = dict(
                power_proposal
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


            revised_power[
                bs
            ] = round(
                revised_value,
                4,
            )


            name = (
                f"negotiated_"
                f"{counter}"
            )


            candidates[
                name
            ] = {
                "name": name,

                "source": (
                    "negotiated"
                ),

                "changed_bs": bs,

                "fraction": fraction,

                "power": revised_power,

                "allocation": dict(
                    resource_proposal
                ),

                "result": (
                    env.evaluate_action(
                        revised_power,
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
    """
    Compute one Tmax and one Emax from the full augmented
    candidate space.

    These values are then reused for BOTH:
      - original four-candidate selection
      - augmented selection
    """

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
    """
    Evaluate a candidate subset using normalization constants
    supplied externally.

    This ensures different candidate subsets are compared
    using the same utility scale.
    """

    evaluated = {}


    for name, item in (
        candidates.items()
    ):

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


        feasible = (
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
        ] = feasible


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
    Select highest-utility feasible candidate.

    Dictionary insertion order gives deterministic tie
    behavior when utilities are exactly equal.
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
        "v2_2_shared_normalization_"
        f"{timestamp}.csv"
    )


    latest_csv = (
        "results/"
        "v2_2_shared_normalization_latest.csv"
    )


    summary_path = (
        "results/"
        "v2_2_shared_normalization_"
        f"{timestamp}_summary.txt"
    )


    latest_summary = (
        "results/"
        "v2_2_shared_normalization_latest_summary.txt"
    )


    rows = []


    classification_counts = (
        Counter()
    )


    conflict_count = 0


    negotiated_selected = 0

    original_selected = 0


    selected_fraction_counts = (
        Counter()
    )


    selected_bs_counts = (
        Counter()
    )


    feasibility_violations = 0


    throughput_differences = []

    energy_differences = []

    utility_differences = []


    negotiated_throughput_differences = []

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
        # Negotiated candidates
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
        # ONE SHARED NORMALIZATION BASIS
        # ----------------------------------------------------

        (
            max_throughput,
            max_energy,
        ) = calculate_shared_normalization(
            complete_candidate_set
        )


        # ----------------------------------------------------
        # Original four-candidate decision
        # using shared normalization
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
        # Augmented decision
        # using EXACT SAME normalization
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


        # ----------------------------------------------------
        # RESULTS
        # ----------------------------------------------------

        selected_negotiated = (
            augmented_choice[
                "source"
            ]
            == "negotiated"
        )


        if selected_negotiated:

            negotiated_selected += 1


            selected_fraction_counts[
                augmented_choice[
                    "fraction"
                ]
            ] += 1


            selected_bs_counts[
                augmented_choice[
                    "changed_bs"
                ]
            ] += 1

        else:

            original_selected += 1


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

            negotiated_throughput_differences.append(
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
        # SAVE ROW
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

            "selected_negotiated": (
                selected_negotiated
            ),

            "negotiated_fraction": (
                augmented_choice.get(
                    "fraction",
                    "",
                )
            ),

            "negotiated_changed_bs": (
                augmented_choice.get(
                    "changed_bs",
                    "",
                )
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
            negotiated_throughput_differences
        )
        if negotiated_throughput_differences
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


    summary_lines = [
        "=" * 76,

        "SHARED-NORMALIZATION NEGOTIATION COMPARISON",

        "=" * 76,

        "",

        f"Seed: {SEED}",

        f"Trials: {NUM_TRIALS}",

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
            "(augmented - original): "
            f"{mean_t_difference:+.6f}"
        ),

        (
            "Mean energy difference "
            "(augmented - original): "
            f"{mean_energy_difference:+.6f}"
        ),

        (
            "Mean utility difference "
            "(augmented - original): "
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

        "SELECTED FRACTIONS",
    ]


    for fraction in (
        COMPROMISE_FRACTIONS
    ):

        summary_lines.append(
            f"{fraction:.3f}: "
            f"{selected_fraction_counts[fraction]}"
        )


    summary_lines.extend([
        "",

        "SELECTED CHANGED BS",

        (
            "BS1: "
            f"{selected_bs_counts['BS1']}"
        ),

        (
            "BS2: "
            f"{selected_bs_counts['BS2']}"
        ),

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