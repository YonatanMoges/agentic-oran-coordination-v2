# experiment_v2_randomized_validation.py
#
# V2 randomized consistency / stress validation.
#
# Purpose:
#   Move beyond hand-designed deterministic cases by evaluating the
#   existing V2 coordinator across many randomized network states and
#   independently generated Power/Resource proposals.
#
# IMPORTANT:
#   - This does NOT modify environment.py or coordination.py.
#   - Random ranges are stress-test ranges, not claimed physical measurements.
#   - Fixed seed makes the experiment exactly reproducible.

import contextlib
import csv
import io
import os
import random
import shutil
from collections import Counter
from datetime import datetime
from statistics import mean

from environment import ORANEnvironment
from coordination import proposed_coordination


SEED = 20260927
NUM_TRIALS = 5000
EPSILON = 1e-9

POWER_LEVELS = [1.0, 2.0, 3.0]


# ------------------------------------------------------------
# RANDOM STATE GENERATION
# ------------------------------------------------------------

def random_power(rng):
    return {
        "BS1": rng.choice(POWER_LEVELS),
        "BS2": rng.choice(POWER_LEVELS),
    }


def different_power(rng, current_power):
    while True:
        proposal = random_power(rng)

        if proposal != current_power:
            return proposal


def random_allocation(rng, env):
    """
    Generate a valid four-RBG allocation while keeping both cells active.

    At least one RBG is assigned to a UE served by each BS.
    """

    bs1_users = [
        ue for ue in env.users
        if env.serving_bs[ue] == "BS1"
    ]

    bs2_users = [
        ue for ue in env.users
        if env.serving_bs[ue] == "BS2"
    ]

    # 1/3, 2/2, or 3/1 split between the two cells.
    bs1_count = rng.randint(
        1,
        len(env.rbgs) - 1,
    )

    cell_labels = (
        ["BS1"] * bs1_count
        + ["BS2"] * (len(env.rbgs) - bs1_count)
    )

    rng.shuffle(cell_labels)

    allocation = {}

    for rbg, cell in zip(
        env.rbgs,
        cell_labels,
    ):
        if cell == "BS1":
            allocation[rbg] = rng.choice(
                bs1_users
            )
        else:
            allocation[rbg] = rng.choice(
                bs2_users
            )

    return allocation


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

        if proposal != current_allocation:
            return proposal


def randomize_environment(rng, env):
    """
    Randomize radio and traffic state while preserving the V2 topology.

    Serving links remain stronger than cross-cell links.
    """

    for ue in env.users:

        serving = env.serving_bs[ue]

        # Normalized direct-link gain.
        direct_gain = rng.uniform(
            0.60,
            1.40,
        )

        # Cross-cell gain is a fraction of the serving-link gain.
        cross_ratio = rng.uniform(
            0.05,
            0.60,
        )

        for bs in env.base_stations:

            if bs == serving:
                env.channel_gains[ue][bs] = (
                    direct_gain
                )

            else:
                env.channel_gains[ue][bs] = (
                    direct_gain
                    * cross_ratio
                )

        # Random traffic demand.
        env.users[ue]["buffer"] = rng.uniform(
            20.0,
            100.0,
        )

        env.users[ue]["arrival_rate"] = rng.uniform(
            2.0,
            10.0,
        )

    # Normalized noise variation.
    env.noise_power = rng.uniform(
        0.05,
        0.20,
    )


# ------------------------------------------------------------
# INDEPENDENT EXPECTED CLASSIFICATION
# ------------------------------------------------------------

def expected_classification(
    t0,
    tp,
    tr,
    tj,
):
    power_acceptable = (
        tp + EPSILON >= t0
    )

    resource_acceptable = (
        tr + EPSILON >= t0
    )

    if (
        not power_acceptable
        or not resource_acceptable
    ):
        return "individual_proposal_issue"

    if (
        tj + EPSILON
        < min(tp, tr)
    ):
        return "indirect_conflict"

    return "safe_joint"


def identify_selected_candidate(
    final_power,
    final_allocation,
    current_power,
    current_allocation,
    power_proposal,
    resource_proposal,
):
    candidates = {
        "original": (
            current_power,
            current_allocation,
        ),
        "power_only": (
            power_proposal,
            current_allocation,
        ),
        "resource_only": (
            current_power,
            resource_proposal,
        ),
        "joint": (
            power_proposal,
            resource_proposal,
        ),
    }

    for name, (
        candidate_power,
        candidate_allocation,
    ) in candidates.items():

        if (
            final_power == candidate_power
            and final_allocation
            == candidate_allocation
        ):
            return name

    return "unknown"


# ------------------------------------------------------------
# MAIN EXPERIMENT
# ------------------------------------------------------------

def main():

    rng = random.Random(SEED)

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    os.makedirs(
        "results",
        exist_ok=True,
    )

    csv_path = (
        "results/"
        f"v2_randomized_validation_{timestamp}.csv"
    )

    latest_csv = (
        "results/"
        "v2_randomized_validation_latest.csv"
    )

    summary_path = (
        "results/"
        f"v2_randomized_validation_{timestamp}_summary.txt"
    )

    latest_summary = (
        "results/"
        "v2_randomized_validation_latest_summary.txt"
    )

    rows = []

    classification_counts = Counter()
    selected_counts = Counter()

    classification_mismatches = 0
    throughput_feasibility_violations = 0

    harmful_joint_cases = 0
    harmful_joint_blocked = 0

    strict_conflicts = 0
    strict_conflicts_blocked = 0

    throughput_gains = []
    changed_action_gains = []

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

        current_power = random_power(
            rng
        )

        power_proposal = different_power(
            rng,
            current_power,
        )

        current_allocation = random_allocation(
            rng,
            env,
        )

        resource_proposal = (
            different_allocation(
                rng,
                env,
                current_allocation,
            )
        )

        power_message = {
            "agent": "PowerAgent",
            "proposal": power_proposal,
            "reason": (
                "Randomized validation proposal"
            ),
            "priority": 0.8,
        }

        resource_message = {
            "agent": "ResourceAgent",
            "proposal": resource_proposal,
            "reason": (
                "Randomized validation proposal"
            ),
            "priority": 0.8,
        }

        # --------------------------------------------
        # Four counterfactuals
        # --------------------------------------------

        original = env.evaluate_action(
            current_power,
            current_allocation,
        )

        power_only = env.evaluate_action(
            power_proposal,
            current_allocation,
        )

        resource_only = env.evaluate_action(
            current_power,
            resource_proposal,
        )

        joint = env.evaluate_action(
            power_proposal,
            resource_proposal,
        )

        t0 = original["throughput"]
        tp = power_only["throughput"]
        tr = resource_only["throughput"]
        tj = joint["throughput"]

        expected = expected_classification(
            t0,
            tp,
            tr,
            tj,
        )

        # --------------------------------------------
        # Actual V2 coordinator
        # --------------------------------------------

        # Suppress thousands of per-trial coordinator prints.
        with contextlib.redirect_stdout(
            io.StringIO()
        ):
            (
                final_power,
                final_allocation,
                log,
            ) = proposed_coordination(
                power_message=power_message,
                resource_message=resource_message,
                env=env,
                current_power=current_power,
                current_allocation=current_allocation,
            )

        final_result = env.evaluate_action(
            final_power,
            final_allocation,
        )

        final_t = final_result[
            "throughput"
        ]

        final_energy = final_result[
            "energy"
        ]

        actual = log[
            "interaction_classification"
        ]

        selected_candidate = (
            identify_selected_candidate(
                final_power=final_power,
                final_allocation=final_allocation,
                current_power=current_power,
                current_allocation=current_allocation,
                power_proposal=power_proposal,
                resource_proposal=resource_proposal,
            )
        )

        classification_counts[
            actual
        ] += 1

        selected_counts[
            selected_candidate
        ] += 1

        classification_match = (
            actual == expected
        )

        if not classification_match:
            classification_mismatches += 1

        throughput_feasible = (
            final_t + EPSILON >= t0
        )

        if not throughput_feasible:
            throughput_feasibility_violations += 1

        harmful_joint = (
            tj + EPSILON < t0
        )

        if harmful_joint:
            harmful_joint_cases += 1

            if selected_candidate != "joint":
                harmful_joint_blocked += 1

        strict_conflict = (
            tp + EPSILON >= t0
            and tr + EPSILON >= t0
            and tj + EPSILON < min(
                tp,
                tr,
            )
        )

        if strict_conflict:
            strict_conflicts += 1

            if selected_candidate != "joint":
                strict_conflicts_blocked += 1

        coordinator_changed_action = (
            selected_candidate != "joint"
        )

        throughput_gain = (
            final_t - tj
        )

        throughput_gains.append(
            throughput_gain
        )

        if coordinator_changed_action:
            changed_action_gains.append(
                throughput_gain
            )

        conflict_severity = (
            log.get(
                "conflict_severity",
                0.0,
            )
            * 100.0
        )

        rows.append(
            {
                "trial": trial,
                "seed": SEED,
                "classification": actual,
                "expected_classification": expected,
                "classification_match": classification_match,
                "T0": round(t0, 6),
                "TP": round(tp, 6),
                "TR": round(tr, 6),
                "TJ": round(tj, 6),
                "final_throughput": round(
                    final_t,
                    6,
                ),
                "baseline_joint_energy": round(
                    joint["energy"],
                    6,
                ),
                "final_energy": round(
                    final_energy,
                    6,
                ),
                "throughput_gain_vs_joint": round(
                    throughput_gain,
                    6,
                ),
                "throughput_feasible": throughput_feasible,
                "harmful_joint": harmful_joint,
                "strict_indirect_conflict": strict_conflict,
                "conflict_severity_percent": round(
                    conflict_severity,
                    6,
                ),
                "selected_candidate": selected_candidate,
                "coordinator_changed_action": (
                    coordinator_changed_action
                ),
                "current_power": repr(
                    current_power
                ),
                "power_proposal": repr(
                    power_proposal
                ),
                "current_allocation": repr(
                    current_allocation
                ),
                "resource_proposal": repr(
                    resource_proposal
                ),
                "final_power": repr(
                    final_power
                ),
                "final_allocation": repr(
                    final_allocation
                ),
            }
        )

    # ------------------------------------------------------------
    # SAVE CSV
    # ------------------------------------------------------------

    fieldnames = list(
        rows[0].keys()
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
        writer.writerows(rows)

    shutil.copyfile(
        csv_path,
        latest_csv,
    )

    # ------------------------------------------------------------
    # SUMMARY
    # ------------------------------------------------------------

    harmful_block_rate = (
        100.0
        * harmful_joint_blocked
        / harmful_joint_cases
        if harmful_joint_cases
        else 0.0
    )

    strict_block_rate = (
        100.0
        * strict_conflicts_blocked
        / strict_conflicts
        if strict_conflicts
        else 0.0
    )

    summary_lines = [
        "=" * 56,
        "V2 RANDOMIZED CONSISTENCY VALIDATION",
        "=" * 56,
        "",
        f"Seed: {SEED}",
        f"Trials: {NUM_TRIALS}",
        "",
        "INTERACTION CLASSIFICATIONS",
        (
            f"safe_joint: "
            f"{classification_counts['safe_joint']}"
        ),
        (
            f"individual_proposal_issue: "
            f"{classification_counts['individual_proposal_issue']}"
        ),
        (
            f"indirect_conflict: "
            f"{classification_counts['indirect_conflict']}"
        ),
        "",
        "SELECTED CANDIDATES",
        (
            f"original: "
            f"{selected_counts['original']}"
        ),
        (
            f"power_only: "
            f"{selected_counts['power_only']}"
        ),
        (
            f"resource_only: "
            f"{selected_counts['resource_only']}"
        ),
        (
            f"joint: "
            f"{selected_counts['joint']}"
        ),
        (
            f"unknown: "
            f"{selected_counts['unknown']}"
        ),
        "",
        "CONSISTENCY CHECKS",
        (
            "Classification mismatches: "
            f"{classification_mismatches}"
        ),
        (
            "Throughput-feasibility violations: "
            f"{throughput_feasibility_violations}"
        ),
        "",
        (
            "Harmful joint cases "
            "(TJ < T0): "
            f"{harmful_joint_cases}"
        ),
        (
            "Harmful joint actions blocked: "
            f"{harmful_joint_blocked}/"
            f"{harmful_joint_cases} "
            f"({harmful_block_rate:.2f}%)"
        ),
        "",
        (
            "Strict indirect conflicts: "
            f"{strict_conflicts}"
        ),
        (
            "Strict indirect conflicts blocked: "
            f"{strict_conflicts_blocked}/"
            f"{strict_conflicts} "
            f"({strict_block_rate:.2f}%)"
        ),
        "",
        "PERFORMANCE",
        (
            "Mean throughput difference "
            "vs uncoordinated joint execution: "
            f"{mean(throughput_gains):+.4f}"
        ),
        (
            "Mean gain when coordinator changed action: "
            f"{mean(changed_action_gains):+.4f}"
            if changed_action_gains
            else
            "Mean gain when coordinator changed action: N/A"
        ),
        "",
        "FILES",
        csv_path,
        latest_csv,
        summary_path,
        latest_summary,
    ]

    summary = "\n".join(
        summary_lines
    )

    print(summary)

    with open(
        summary_path,
        "w",
        encoding="utf-8",
    ) as file:
        file.write(
            summary + "\n"
        )

    shutil.copyfile(
        summary_path,
        latest_summary,
    )


if __name__ == "__main__":
    main()