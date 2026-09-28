# experiment_v2_trace_informed_validation.py
#
# V2 Stage 3C: trace-informed coordination validation.
#
# Purpose:
#   Evaluate the existing V2 coordination mechanism across network
#   states generated in Stage 3B from measured O-RAN trace observations.
#
# Trace-informed dimensions:
#   - UE buffer
#   - UE arrival pressure
#   - serving-link channel quality
#
# Simulation-controlled dimensions:
#   - current BS power
#   - current RBG allocation
#   - noise power
#   - cross-cell interference ratio (generated and saved in Stage 3B)
#
# IMPORTANT:
#   - This does NOT modify environment.py, agents.py, or coordination.py.
#   - The deterministic coordinator is unchanged.
#   - Real traces inform operating states but do not provide the
#     counterfactual T0, TP, TR, and TJ outcomes.

import contextlib
import csv
import io
import os
import random
import shutil
from collections import Counter
from datetime import datetime
from statistics import mean

import pandas as pd

from environment import ORANEnvironment
from agents import PowerAgent, ResourceAgent
from coordination import proposed_coordination


SEED = 20260928
TRACE_STATE_PATH = "results/v2_trace_informed_states.csv"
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


def random_allocation(rng, env):
    """
    Generate a valid four-RBG allocation while keeping both cells active.
    """

    bs1_users = [
        ue for ue in env.users
        if env.serving_bs[ue] == "BS1"
    ]

    bs2_users = [
        ue for ue in env.users
        if env.serving_bs[ue] == "BS2"
    ]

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


def load_trace_informed_state(
    env,
    state_rows,
):
    """
    Reconstruct one Stage 3B trace-informed 2-BS / 4-UE state.

    Buffer, arrival pressure, serving-link quality, and the saved
    cross/direct ratio come directly from the Stage 3B output.

    Noise remains simulation-controlled and is assigned separately
    in the main experiment.
    """

    if len(state_rows) != len(env.users):
        raise ValueError(
            "Trace-informed state does not contain "
            f"{len(env.users)} UE rows."
        )

    rows_by_ue = {
        row["sim_ue"]: row
        for _, row in state_rows.iterrows()
    }

    for ue in env.users:

        if ue not in rows_by_ue:
            raise ValueError(
                f"Missing {ue} in trace-informed state."
            )

        row = rows_by_ue[ue]

        env.users[ue]["buffer"] = float(
            row["sim_buffer"]
        )

        env.users[ue]["arrival_rate"] = float(
            row["sim_arrival_rate"]
        )

        env.users[ue]["previous_throughput"] = 0.0

        serving = env.serving_bs[ue]

        serving_gain = float(
            row["sim_serving_gain"]
        )

        cross_ratio = float(
            row["sim_cross_ratio"]
        )

        for bs in env.base_stations:

            if bs == serving:
                env.channel_gains[ue][bs] = (
                    serving_gain
                )
            else:
                env.channel_gains[ue][bs] = (
                    serving_gain
                    * cross_ratio
                )

# ------------------------------------------------------------
# PREVIOUS SERVICE OBSERVATION
# ------------------------------------------------------------

def populate_previous_throughput(
    env,
    current_power,
    current_allocation,
):
    """
    Produce the service-performance observation used by PowerAgent.

    The current configuration is evaluated without mutating the
    environment. Each UE's resulting throughput becomes its
    previous_throughput observation.

    This avoids the all-zero first-step condition while keeping
    the randomized current traffic state unchanged.
    """

    result = env.evaluate_action(
        current_power,
        current_allocation,
    )

    for ue in env.users:
        env.users[ue]["previous_throughput"] = (
            result["per_user_metrics"][ue]["throughput"]
        )

    return result


# ------------------------------------------------------------
# HELPERS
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


def get_coordinator_decision(log):
    """
    Recover the coordinator's actual logical decision.

    For safe_joint interactions, the coordinator directly accepts
    the joint proposal.

    For interactions requiring resolution, the coordinator records
    the selected candidate in its candidate-evaluation round.

    This deliberately uses the coordinator's decision log rather
    than inferring the choice from the final configuration, because
    multiple candidate labels can represent identical actions when
    an agent proposal is a no-op.
    """

    if (
        log["interaction_classification"]
        == "safe_joint"
    ):
        return "joint"

    for round_info in log["negotiation_rounds"]:
        if (
            round_info.get("type")
            == "candidate_evaluation"
        ):
            return round_info[
                "selected_candidate"
            ]

    return "unknown"


# ------------------------------------------------------------
# MAIN EXPERIMENT
# ------------------------------------------------------------

def main():

    rng = random.Random(SEED)
    trace_states = pd.read_csv(
        TRACE_STATE_PATH
    )

    state_ids = sorted(
        trace_states["state_id"].unique()
    )

    if len(state_ids) != NUM_TRIALS:
        raise ValueError(
            f"Expected {NUM_TRIALS} trace-informed states, "
            f"found {len(state_ids)}."
        )

    print(
        "=== V2 STAGE 3C: TRACE-INFORMED "
        "COORDINATION VALIDATION ==="
    )

    print(
        f"Trace-informed states loaded: "
        f"{len(state_ids)}"
)
    power_agent = PowerAgent()
    resource_agent = ResourceAgent()

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    os.makedirs(
        "results",
        exist_ok=True,
    )

    csv_path = (
        "results/"
        f"v2_trace_informed_validation_{timestamp}.csv"
    )

    latest_csv = (
        "results/"
        "v2_trace_informed_validation_latest.csv"
    )

    summary_path = (
        "results/"
        f"v2_trace_informed_validation_{timestamp}_summary.txt"
    )

    latest_summary = (
        "results/"
        "v2_trace_informed_validation_latest_summary.txt"
    )

    rows = []

    classification_counts = Counter()
    selected_counts = Counter()

    power_proposal_counts = Counter()

    classification_mismatches = 0
    throughput_feasibility_violations = 0

    harmful_joint_cases = 0
    harmful_joint_blocked = 0

    strict_conflicts = 0
    strict_conflicts_blocked = 0

    throughput_gains = []
    changed_action_gains = []

    # Track cases where coordination is triggered,
    # but joint execution is still selected.
    resolution_joint_cases = 0
    resolution_joint_by_class = Counter()
    resolution_joint_harmful = 0
    resolution_joint_gains = []

    for trial, state_id in enumerate(
        state_ids,
        start=1,
    ):

        env = ORANEnvironment(
            scenario="normal"
        )

        state_rows = trace_states[
            trace_states["state_id"]
            == state_id
        ]

        load_trace_informed_state(
            env,
            state_rows,
        )

        # Noise remains simulation-controlled because Stage 3B
        # does not derive V2 noise power from the source traces.
        env.noise_power = rng.uniform(
            0.05,
            0.20,
        )

        # Current power remains simulation-controlled.
        current_power = random_power(
            rng
        )

        current_allocation = random_allocation(
            rng,
            env,
        )

        # Give PowerAgent a meaningful previous-service observation.
        original = populate_previous_throughput(
            env=env,
            current_power=current_power,
            current_allocation=current_allocation,
        )

        state = env.get_state()

        # ----------------------------------------------------
        # ACTUAL INDEPENDENT AGENTS
        # ----------------------------------------------------

        power_message = power_agent.propose_action(
            power_agent.observe(state)
        )

        resource_message = resource_agent.propose_action(
            resource_agent.observe(state)
        )

        power_proposal = power_message[
            "proposal"
        ]

        resource_proposal = resource_message[
            "proposal"
        ]

        # ----------------------------------------------------
        # FOUR COUNTERFACTUALS
        # ----------------------------------------------------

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

        # ----------------------------------------------------
        # V2 COORDINATOR
        # ----------------------------------------------------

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
            get_coordinator_decision(log)
        )

        classification_counts[
            actual
        ] += 1

        selected_counts[
            selected_candidate
        ] += 1
        # Track resolution cases where joint is still selected.
        if (
            actual != "safe_joint"
            and selected_candidate == "joint"
        ):
            resolution_joint_cases += 1

            resolution_joint_by_class[
                actual
            ] += 1

            if tj + EPSILON < t0:
                resolution_joint_harmful += 1

            resolution_joint_gains.append(
                tj - t0
            )

        power_signature = (
            power_proposal["BS1"],
            power_proposal["BS2"],
        )

        power_proposal_counts[
            power_signature
        ] += 1

        if actual != expected:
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
            tp > t0 + EPSILON
            and tr > t0 + EPSILON
            and tj + EPSILON < min(
                tp,
                tr,
            )
        )

        if strict_conflict:
            strict_conflicts += 1

            if selected_candidate != "joint":
                strict_conflicts_blocked += 1

        coordinator_overrode_joint = (
            selected_candidate != "joint"
        )

        throughput_gain = (
            final_t - tj
        )

        throughput_gains.append(
            throughput_gain
        )

        if coordinator_overrode_joint:
            changed_action_gains.append(
                throughput_gain
            )

        rows.append(
            {
                "trial": trial,
                "state_id": int(state_id),
                "seed": SEED,
                "state_source": "trace_informed",
                "classification": actual,
                "expected_classification": expected,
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
                "selected_candidate": selected_candidate,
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
                "power_observed_performance": repr(
                    power_message.get(
                        "observed_performance"
                    )
                ),
                "resource_observed_demand": repr(
                    resource_message.get(
                        "observed_demand"
                    )
                ),
                "mean_trace_buffer_bytes": round(
                    state_rows[
                        "trace_dl_buffer_bytes"
                    ].mean(),
                    6,
                ),
                "mean_trace_dl_cqi": round(
                    state_rows[
                        "trace_dl_cqi"
                    ].mean(),
                    6,
                ),
                "mean_trace_requested_prbs": round(
                    state_rows[
                        "trace_requested_prbs"
                    ].mean(),
                    6,
                ),
                "mean_trace_granted_prbs": round(
                    state_rows[
                        "trace_granted_prbs"
                    ].mean(),
                    6,
                ),
                "mean_trace_dl_throughput_mbps": round(
                    state_rows[
                        "trace_dl_throughput_mbps"
                    ].mean(),
                    6,
                ),
                "mean_sim_buffer": round(
                    state_rows["sim_buffer"].mean(),
                    6,
                ),
                "mean_sim_arrival_rate": round(
                    state_rows["sim_arrival_rate"].mean(),
                    6,
                ),
                "mean_sim_serving_gain": round(
                    state_rows["sim_serving_gain"].mean(),
                    6,
                ),
                "sim_cross_ratio": round(
                    state_rows["sim_cross_ratio"].mean(),
                    6,
                ),
            }
        )

    # ------------------------------------------------------------
    # SAVE RESULTS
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
        "=" * 60,
        "V2 TRACE-INFORMED AGENT-DRIVEN VALIDATION",
        "=" * 60,
        "",
        f"Seed: {SEED}",
        f"Trials: {NUM_TRIALS}",
        "",
        "INTERACTION CLASSIFICATIONS",
        f"safe_joint: {classification_counts['safe_joint']}",
        (
            "individual_proposal_issue: "
            f"{classification_counts['individual_proposal_issue']}"
        ),
        (
            "indirect_conflict: "
            f"{classification_counts['indirect_conflict']}"
        ),
        "",
        "SELECTED CANDIDATES",
        f"original: {selected_counts['original']}",
        f"power_only: {selected_counts['power_only']}",
        f"resource_only: {selected_counts['resource_only']}",
        f"joint: {selected_counts['joint']}",
        f"unknown: {selected_counts['unknown']}",
        "",
        "POWER AGENT PROPOSALS",
        *[
            f"{signature}: {count}"
            for signature, count
            in sorted(power_proposal_counts.items())
        ],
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
            "Harmful joint cases (TJ < T0): "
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
                "",
        "RESOLUTION CASES SELECTING JOINT",
        (
            "Resolution triggered but joint selected: "
            f"{resolution_joint_cases}"
        ),
        (
            "  individual_proposal_issue: "
            f"{resolution_joint_by_class['individual_proposal_issue']}"
        ),
        (
            "  indirect_conflict: "
            f"{resolution_joint_by_class['indirect_conflict']}"
        ),
        (
            "  harmful joint (TJ < T0): "
            f"{resolution_joint_harmful}"
        ),
        (
            "  mean TJ - T0: "
            f"{mean(resolution_joint_gains):+.4f}"
            if resolution_joint_gains
            else
            "  mean TJ - T0: N/A"
        ),
        "",
        "PERFORMANCE",
        
        (
            "Mean throughput difference vs "
            "uncoordinated joint execution: "
            f"{mean(throughput_gains):+.4f}"
        ),
        (
            "Mean gain when coordinator overrode joint execution: "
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