# experiment_v2_radio_regime_validation.py
#
# V2 Stage 2B: paired dynamic radio-regime validation.
#
# Purpose:
#   Test the V2 coordination mechanism over temporally connected
#   network trajectories rather than independent randomized snapshots.
#
# Two branches are simulated from identical initial conditions:
#
#   1. Coordinated:
#        PowerAgent + ResourceAgent -> V2 coordinator -> execute
#
#   2. Uncoordinated:
#        PowerAgent + ResourceAgent -> execute both proposals jointly
#
# Both branches receive the SAME exogenous traffic and channel
# disturbances at every step. Any later divergence therefore arises
# from their different action histories.
#
# IMPORTANT:
#   - environment.py is NOT modified.
#   - agents.py is NOT modified.
#   - coordination.py is NOT modified.
#   - Channel variation is experiment-specific and bounded.
#   - Results remain normalized simulation results, not measurements.

import contextlib
import csv
import io
import os
import random
import shutil
from collections import Counter
from copy import deepcopy
from datetime import datetime
from statistics import mean

from environment import ORANEnvironment
from agents import PowerAgent, ResourceAgent
from coordination import proposed_coordination


# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

SEED = 20260928

NUM_EPISODES = 50
STEPS_PER_EPISODE = 100

EPSILON = 1e-9

POWER_LEVELS = [1.0, 2.0, 3.0]

# Small multiplicative per-link channel variation.
FADING_FRACTION = 0.05

MIN_CHANNEL_GAIN = 0.01
MAX_CHANNEL_GAIN = 2.00

# ------------------------------------------------------------
# Fixed moderate / near-capacity traffic condition
# ------------------------------------------------------------
#
# Stage 2B showed that aggregate offered traffic around 8
# normalized units per step produces a useful near-capacity
# operating condition.
#
# Stage 2B holds this traffic condition fixed while varying
# cross-cell radio coupling.

ARRIVAL_MIN = 1.5
ARRIVAL_MAX = 2.5
TRAFFIC_VARIATION = 0.50

# ------------------------------------------------------------
# Radio / interference regimes
# ------------------------------------------------------------
#
# Stage 1 randomized cross/direct channel-gain ratios over
# 0.05-0.60. Stage 2B partitions that same stress-test range
# into controlled radio conditions.
#
# Only the cross-cell coupling range changes between regimes.

RADIO_REGIMES = {
    "favorable": {
        "cross_ratio_min": 0.05,
        "cross_ratio_max": 0.20,
    },
    "mixed": {
        "cross_ratio_min": 0.20,
        "cross_ratio_max": 0.40,
    },
    "interference_heavy": {
        "cross_ratio_min": 0.40,
        "cross_ratio_max": 0.60,
    },
}




# ============================================================
# INITIAL STATE GENERATION
# ============================================================

def random_power(rng):
    return {
        "BS1": rng.choice(POWER_LEVELS),
        "BS2": rng.choice(POWER_LEVELS),
    }


def random_allocation(rng, env):
    """
    Generate a valid four-RBG allocation while ensuring that
    both cells receive at least one RBG.
    """

    bs1_users = [
        ue
        for ue in env.users
        if env.serving_bs[ue] == "BS1"
    ]

    bs2_users = [
        ue
        for ue in env.users
        if env.serving_bs[ue] == "BS2"
    ]

    bs1_count = rng.randint(
        1,
        len(env.rbgs) - 1,
    )

    cell_labels = (
        ["BS1"] * bs1_count
        + ["BS2"] * (
            len(env.rbgs) - bs1_count
        )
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

def generate_episode_spec(rng, env):
    """
    Generate the common starting conditions for one episode.

    This specification is reused across all three radio regimes.
    The regimes therefore share:
      - direct serving-link gains,
      - initial UE buffers,
      - arrival rates,
      - noise,
      - initial power,
      - initial allocation.

    Only cross-cell coupling differs intentionally.
    """

    direct_gains = {}
    initial_buffers = {}
    arrival_rates = {}

    for ue in env.users:

        direct_gains[ue] = rng.uniform(
            0.60,
            1.40,
        )

        initial_buffers[ue] = rng.uniform(
            20.0,
            100.0,
        )

        arrival_rates[ue] = rng.uniform(
            ARRIVAL_MIN,
            ARRIVAL_MAX,
        )

    return {
        "direct_gains": direct_gains,
        "initial_buffers": initial_buffers,
        "arrival_rates": arrival_rates,
        "noise_power": rng.uniform(
            0.05,
            0.20,
        ),
        "initial_power": random_power(rng),
        "initial_allocation": random_allocation(
            rng,
            env,
        ),
    }


def apply_episode_spec(
    rng,
    env,
    episode_spec,
    radio_config,
):
    """
    Apply the common episode specification and then introduce
    the radio-regime-specific cross-cell coupling.

    Direct gains remain identical across regimes.

    Cross gain =
        direct gain * regime-specific cross/direct ratio
    """

    for ue in env.users:

        serving = env.serving_bs[ue]

        direct_gain = episode_spec[
            "direct_gains"
        ][ue]

        for bs in env.base_stations:

            if bs == serving:

                env.channel_gains[ue][bs] = (
                    direct_gain
                )

            else:

                cross_ratio = rng.uniform(
                    radio_config[
                        "cross_ratio_min"
                    ],
                    radio_config[
                        "cross_ratio_max"
                    ],
                )

                env.channel_gains[ue][bs] = (
                    direct_gain
                    * cross_ratio
                )

        env.users[ue]["buffer"] = (
            episode_spec[
                "initial_buffers"
            ][ue]
        )

        env.users[ue]["arrival_rate"] = (
            episode_spec[
                "arrival_rates"
            ][ue]
        )

        env.users[ue][
            "previous_throughput"
        ] = 0.0

    env.noise_power = episode_spec[
        "noise_power"
    ]

# ============================================================
# MATCHED EXOGENOUS DISTURBANCES
# ============================================================

def generate_disturbances(rng, env):
    """
    Generate one set of external disturbances.

    The exact same disturbances are later applied to the
    coordinated and uncoordinated branches.

    Channel variation:
        independent multiplicative variation for each UE-BS link.

    Traffic variation:
        zero-centered additive change to each UE buffer.
    """

    channel_factors = {}

    for ue in env.users:

        channel_factors[ue] = {}

        for bs in env.base_stations:

            channel_factors[ue][bs] = (
                1.0
                + rng.uniform(
                    -FADING_FRACTION,
                    FADING_FRACTION,
                )
            )

    traffic_noise = {
        ue: rng.uniform(
            -TRAFFIC_VARIATION,
            TRAFFIC_VARIATION,
        )
        for ue in env.users
    }
    return (
        channel_factors,
        traffic_noise,
    )


def apply_external_transition(
    env,
    channel_factors,
    traffic_noise,
):
    """
    Advance one environment after an action has been applied.

    This replaces env.update_network_state() for Stage 2B so
    paired branches can receive identical external disturbances.

    Buffer transition:

        next_buffer =
            post-service buffer
            + arrival_rate
            + matched traffic disturbance

    Channel transition:

        next_gain =
            current_gain * matched fading factor
    """

    for ue in env.users:

        env.users[ue]["buffer"] += (
            env.users[ue]["arrival_rate"]
            + traffic_noise[ue]
        )

        env.users[ue]["buffer"] = max(
            0.0,
            round(
                env.users[ue]["buffer"],
                4,
            ),
        )

    for ue in env.channel_gains:

        for bs in env.channel_gains[ue]:

            updated_gain = (
                env.channel_gains[ue][bs]
                * channel_factors[ue][bs]
            )

            env.channel_gains[ue][bs] = min(
                MAX_CHANNEL_GAIN,
                max(
                    MIN_CHANNEL_GAIN,
                    updated_gain,
                ),
            )


# ============================================================
# COORDINATION HELPERS
# ============================================================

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

    Safe joint:
        joint is directly accepted.

    Resolution:
        selected candidate is recorded in the
        candidate-evaluation negotiation round.
    """

    if (
        log["interaction_classification"]
        == "safe_joint"
    ):
        return "joint"

    for round_info in log[
        "negotiation_rounds"
    ]:

        if (
            round_info.get("type")
            == "candidate_evaluation"
        ):
            return round_info[
                "selected_candidate"
            ]

    return "unknown"


def propose_agents(
    env,
    power_agent,
    resource_agent,
):
    """
    Obtain independent proposals from the two existing agents.
    """

    state = env.get_state()

    power_message = (
        power_agent.propose_action(
            power_agent.observe(state)
        )
    )

    resource_message = (
        resource_agent.propose_action(
            resource_agent.observe(state)
        )
    )

    return (
        power_message,
        resource_message,
    )


# ============================================================
# STATE EXECUTION
# ============================================================

def execute_without_transition(
    env,
    power,
    allocation,
):
    """
    Evaluate and apply an action WITHOUT invoking the environment's
    random update_network_state().

    Stage 2B performs the external transition separately so both
    branches receive matched disturbances.
    """

    result = env.evaluate_action(
        power,
        allocation,
    )

    env.apply_action(
        power,
        allocation,
        result,
    )

    return result

def total_buffer(env):
    return sum(
        env.users[ue]["buffer"]
        for ue in env.users
    )

def mean_cross_ratio(env):
    """
    Mean instantaneous cross/direct channel-gain ratio
    across all UEs.

    This is diagnostic instrumentation only and does not
    affect environment dynamics or coordinator decisions.
    """

    ratios = []

    for ue in env.users:

        serving = env.serving_bs[ue]

        direct_gain = (
            env.channel_gains[ue][serving]
        )

        for bs in env.base_stations:

            if bs != serving:

                cross_gain = (
                    env.channel_gains[ue][bs]
                )

                ratios.append(
                    cross_gain / direct_gain
                )

    return mean(ratios)


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    rng = random.Random(SEED)

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    os.makedirs(
        "results",
        exist_ok=True,
    )

    step_csv_path = (
        "results/"
        f"v2_radio_regime_validation_steps_{timestamp}.csv"
    )

    latest_step_csv = (
        "results/"
        "v2_radio_regime_validation_steps_latest.csv"
    )

    episode_csv_path = (
        "results/"
        f"v2_radio_regime_validation_episodes_{timestamp}.csv"
    )

    latest_episode_csv = (
        "results/"
        "v2_radio_regime_validation_episodes_latest.csv"
    )

    summary_path = (
        "results/"
        f"v2_radio_regime_validation_{timestamp}_summary.txt"
    )

    latest_summary = (
        "results/"
        "v2_radio_regime_validation_latest_summary.txt"
    )

    step_rows = []
    episode_rows = []

    # --------------------------------------------------------
    # MATCHED EPISODE BANK
    # --------------------------------------------------------
    #
    # Generate each episode's common initial state and complete
    # exogenous disturbance sequence ONCE.
    #
    # The exact same episode is then replayed under favorable,
    # mixed, and interference-heavy radio coupling.
    #
    # Separate regime-specific RNGs are used later only for the
    # intentional cross/direct ratios.

    template_env = ORANEnvironment(
        scenario="normal"
    )

    episode_bank = []

    for episode in range(
        1,
        NUM_EPISODES + 1,
    ):

        episode_spec = generate_episode_spec(
            rng,
            template_env,
        )

        disturbances = []

        for step in range(
            1,
            STEPS_PER_EPISODE + 1,
        ):

            disturbances.append(
                generate_disturbances(
                    rng,
                    template_env,
                )
            )

        episode_bank.append(
            {
                "episode": episode,
                "spec": episode_spec,
                "disturbances": disturbances,
            }
        )

    # --------------------------------------------------------
    # GLOBAL COUNTERS

    # --------------------------------------------------------
    # GLOBAL COUNTERS
    # --------------------------------------------------------

    classification_counts = Counter()
    selected_counts = Counter()

    classification_mismatches = 0
    throughput_feasibility_violations = 0

    harmful_joint_cases = 0
    harmful_joint_blocked = 0

    strict_conflicts = 0
    strict_conflicts_blocked = 0

    same_state_gains = []

    coordinated_throughputs = []
    uncoordinated_throughputs = []

    coordinated_energies = []
    uncoordinated_energies = []

    coordinated_fairness = []
    uncoordinated_fairness = []

    coordinated_buffers = []
    uncoordinated_buffers = []

    # ========================================================
    # EPISODES
    # ========================================================

    for regime_index, (
        radio_regime,
        radio_config,
    ) in enumerate(
        RADIO_REGIMES.items()
    ):

        for episode_data in episode_bank:

            episode = episode_data[
                "episode"
            ]

            episode_spec = episode_data[
                "spec"
            ]

            episode_disturbances = (
                episode_data[
                    "disturbances"
                ]
            )

            # ------------------------------------------------
            # MATCHED INITIAL ENVIRONMENTS
            # ------------------------------------------------

            coordinated_env = ORANEnvironment(
                scenario="normal"
            )

            # This RNG controls ONLY the regime-specific
            # cross/direct ratios.
            #
            # The seed is deterministic for each
            # (radio regime, episode) pair and does not affect
            # traffic, fading, buffers, direct gains, noise,
            # power, or allocation.
            radio_rng = random.Random(
                SEED
                + 100000 * (regime_index + 1)
                + episode
            )

            apply_episode_spec(
                radio_rng,
                coordinated_env,
                episode_spec,
                radio_config,
            )

            uncoordinated_env = deepcopy(
                coordinated_env
            )

            # Agents have no persistent internal learning state,
            # but separate objects make the branch distinction clear.
            coordinated_power_agent = PowerAgent()
            coordinated_resource_agent = ResourceAgent()

            uncoordinated_power_agent = PowerAgent()
            uncoordinated_resource_agent = ResourceAgent()

            initial_power = deepcopy(
                episode_spec[
                    "initial_power"
                ]
            )

            initial_allocation = deepcopy(
                episode_spec[
                    "initial_allocation"
                ]
            )

            coordinated_power = deepcopy(
                initial_power
            )

            uncoordinated_power = deepcopy(
                initial_power
            )

            coordinated_allocation = deepcopy(
                initial_allocation
            )

            uncoordinated_allocation = deepcopy(
                initial_allocation
            )

            # Episode accumulators.
            episode_coordinated_t = []
            episode_uncoordinated_t = []

            episode_coordinated_e = []
            episode_uncoordinated_e = []

            episode_conflicts = 0
            episode_harmful_joint = 0
            episode_overrides = 0

            # ====================================================
            # TIME STEPS
            # ====================================================

            for step in range(
                1,
                STEPS_PER_EPISODE + 1,
            ):
                
                # ------------------------------------------------
                # RADIO-REGIME DIAGNOSTICS
                # ------------------------------------------------

                coordinated_cross_ratio = (
                    mean_cross_ratio(
                        coordinated_env
                    )
                )

                uncoordinated_cross_ratio = (
                    mean_cross_ratio(
                        uncoordinated_env
                    )
                )

                # ------------------------------------------------
                # COORDINATED BRANCH: AGENT PROPOSALS
                # ------------------------------------------------

                (
                    c_power_message,
                    c_resource_message,
                ) = propose_agents(
                    coordinated_env,
                    coordinated_power_agent,
                    coordinated_resource_agent,
                )

                c_power_proposal = (
                    c_power_message["proposal"]
                )

                c_resource_proposal = (
                    c_resource_message["proposal"]
                )

                # ------------------------------------------------
                # COORDINATED BRANCH: FOUR COUNTERFACTUALS
                # ------------------------------------------------

                c_original = (
                    coordinated_env.evaluate_action(
                        coordinated_power,
                        coordinated_allocation,
                    )
                )

                c_power_only = (
                    coordinated_env.evaluate_action(
                        c_power_proposal,
                        coordinated_allocation,
                    )
                )

                c_resource_only = (
                    coordinated_env.evaluate_action(
                        coordinated_power,
                        c_resource_proposal,
                    )
                )

                c_joint = (
                    coordinated_env.evaluate_action(
                        c_power_proposal,
                        c_resource_proposal,
                    )
                )

                t0 = c_original["throughput"]
                tp = c_power_only["throughput"]
                tr = c_resource_only["throughput"]
                tj = c_joint["throughput"]

                expected = expected_classification(
                    t0,
                    tp,
                    tr,
                    tj,
                )

                # ------------------------------------------------
                # COORDINATOR
                # ------------------------------------------------

                with contextlib.redirect_stdout(
                    io.StringIO()
                ):
                    (
                        final_power,
                        final_allocation,
                        log,
                    ) = proposed_coordination(
                        power_message=c_power_message,
                        resource_message=c_resource_message,
                        env=coordinated_env,
                        current_power=coordinated_power,
                        current_allocation=coordinated_allocation,
                    )

                actual = log[
                    "interaction_classification"
                ]

                selected_candidate = (
                    get_coordinator_decision(
                        log
                    )
                )

                classification_counts[
                    actual
                ] += 1

                selected_counts[
                    selected_candidate
                ] += 1

                if actual != expected:
                    classification_mismatches += 1

                # ------------------------------------------------
                # SAFETY CHECKS
                # ------------------------------------------------

                harmful_joint = (
                    tj + EPSILON < t0
                )

                strict_conflict = (
                    tp > t0 + EPSILON
                    and tr > t0 + EPSILON
                    and tj + EPSILON
                    < min(tp, tr)
                )

                if harmful_joint:
                    harmful_joint_cases += 1
                    episode_harmful_joint += 1

                    if selected_candidate != "joint":
                        harmful_joint_blocked += 1

                if strict_conflict:
                    strict_conflicts += 1
                    episode_conflicts += 1

                    if selected_candidate != "joint":
                        strict_conflicts_blocked += 1

                if selected_candidate != "joint":
                    episode_overrides += 1

                # ------------------------------------------------
                # SAME-STATE COUNTERFACTUAL EFFECT
                # ------------------------------------------------

                coordinated_result_preview = (
                    coordinated_env.evaluate_action(
                        final_power,
                        final_allocation,
                    )
                )

                final_t = (
                    coordinated_result_preview[
                        "throughput"
                    ]
                )

                if (
                    final_t + EPSILON
                    < t0
                ):
                    throughput_feasibility_violations += 1

                same_state_gain = (
                    final_t - tj
                )

                same_state_gains.append(
                    same_state_gain
                )

                # ------------------------------------------------
                # UNCOORDINATED BRANCH: ITS OWN AGENT PROPOSALS
                # ------------------------------------------------

                (
                    u_power_message,
                    u_resource_message,
                ) = propose_agents(
                    uncoordinated_env,
                    uncoordinated_power_agent,
                    uncoordinated_resource_agent,
                )

                u_power_proposal = (
                    u_power_message["proposal"]
                )

                u_resource_proposal = (
                    u_resource_message["proposal"]
                )

                # ------------------------------------------------
                # EXECUTE BOTH BRANCHES
                # ------------------------------------------------

                c_result = execute_without_transition(
                    coordinated_env,
                    final_power,
                    final_allocation,
                )

                u_result = execute_without_transition(
                    uncoordinated_env,
                    u_power_proposal,
                    u_resource_proposal,
                )

                # Actions become the current configuration
                # for the next time step.
                coordinated_power = deepcopy(
                    final_power
                )

                coordinated_allocation = deepcopy(
                    final_allocation
                )

                uncoordinated_power = deepcopy(
                    u_power_proposal
                )

                uncoordinated_allocation = deepcopy(
                    u_resource_proposal
                )

                # ------------------------------------------------
                # RECORD POST-SERVICE BUFFERS
                # ------------------------------------------------

                c_post_service_buffer = (
                    total_buffer(
                        coordinated_env
                    )
                )

                u_post_service_buffer = (
                    total_buffer(
                        uncoordinated_env
                    )
                )

                # ------------------------------------------------
                # MATCHED EXTERNAL DISTURBANCES
                # ------------------------------------------------


            
                (
                    channel_factors,
                    traffic_noise,
                ) = episode_disturbances[
                    step - 1
                ]

                apply_external_transition(
                    coordinated_env,
                    channel_factors,
                    traffic_noise,
                )

                apply_external_transition(
                    uncoordinated_env,
                    channel_factors,
                    traffic_noise,
                )

                c_next_buffer = total_buffer(
                    coordinated_env
                )

                u_next_buffer = total_buffer(
                    uncoordinated_env
                )

                # ------------------------------------------------
                # GLOBAL METRICS
                # ------------------------------------------------

                coordinated_throughputs.append(
                    c_result["throughput"]
                )

                uncoordinated_throughputs.append(
                    u_result["throughput"]
                )

                coordinated_energies.append(
                    c_result["energy"]
                )

                uncoordinated_energies.append(
                    u_result["energy"]
                )

                coordinated_fairness.append(
                    c_result["fairness"]
                )

                uncoordinated_fairness.append(
                    u_result["fairness"]
                )

                coordinated_buffers.append(
                    c_next_buffer
                )

                uncoordinated_buffers.append(
                    u_next_buffer
                )

                episode_coordinated_t.append(
                    c_result["throughput"]
                )

                episode_uncoordinated_t.append(
                    u_result["throughput"]
                )

                episode_coordinated_e.append(
                    c_result["energy"]
                )

                episode_uncoordinated_e.append(
                    u_result["energy"]
                )

                # ------------------------------------------------
                # STEP ROW
                # ------------------------------------------------

                step_rows.append(
                    {
                        "radio_regime": radio_regime,
                        "episode": episode,
                        "step": step,
                        "seed": SEED,
                        "coordinated_mean_cross_ratio": round(
                            coordinated_cross_ratio,
                            6,
                        ),
                        "uncoordinated_mean_cross_ratio": round(
                            uncoordinated_cross_ratio,
                            6,
                        ),

                        "classification": actual,
                        "expected_classification": expected,
                        "selected_candidate": selected_candidate,

                        "T0": round(t0, 6),
                        "TP": round(tp, 6),
                        "TR": round(tr, 6),
                        "TJ": round(tj, 6),

                        "coordinated_throughput": (
                            c_result["throughput"]
                        ),
                        "uncoordinated_throughput": (
                            u_result["throughput"]
                        ),

                        "same_state_gain_vs_joint": round(
                            same_state_gain,
                            6,
                        ),

                        "trajectory_throughput_difference": round(
                            c_result["throughput"]
                            - u_result["throughput"],
                            6,
                        ),

                        "coordinated_energy": (
                            c_result["energy"]
                        ),
                        "uncoordinated_energy": (
                            u_result["energy"]
                        ),

                        "coordinated_fairness": (
                            c_result["fairness"]
                        ),
                        "uncoordinated_fairness": (
                            u_result["fairness"]
                        ),

                        "coordinated_post_service_buffer": round(
                            c_post_service_buffer,
                            6,
                        ),
                        "uncoordinated_post_service_buffer": round(
                            u_post_service_buffer,
                            6,
                        ),

                        "coordinated_next_buffer": round(
                            c_next_buffer,
                            6,
                        ),
                        "uncoordinated_next_buffer": round(
                            u_next_buffer,
                            6,
                        ),

                        "harmful_joint": harmful_joint,
                        "strict_indirect_conflict": strict_conflict,

                        "coordinated_power": repr(
                            coordinated_power
                        ),
                        "uncoordinated_power": repr(
                            uncoordinated_power
                        ),

                        "coordinated_allocation": repr(
                            coordinated_allocation
                        ),
                        "uncoordinated_allocation": repr(
                            uncoordinated_allocation
                        ),

                        "coordinated_power_proposal": repr(
                            c_power_proposal
                        ),
                        "coordinated_resource_proposal": repr(
                            c_resource_proposal
                        ),

                        "uncoordinated_power_proposal": repr(
                            u_power_proposal
                        ),
                        "uncoordinated_resource_proposal": repr(
                            u_resource_proposal
                        ),
                    }
                )

            # ====================================================
            # EPISODE SUMMARY
            # ====================================================

            c_total_t = sum(
                episode_coordinated_t
            )

            u_total_t = sum(
                episode_uncoordinated_t
            )

            episode_rows.append(
                {

                    "radio_regime": radio_regime,
                    "episode": episode,
                    "steps": STEPS_PER_EPISODE,

                    "coordinated_total_throughput": round(
                        c_total_t,
                        6,
                    ),
                    "uncoordinated_total_throughput": round(
                        u_total_t,
                        6,
                    ),

                    "throughput_difference": round(
                        c_total_t - u_total_t,
                        6,
                    ),

                    "throughput_difference_percent": round(
                        (
                            100.0
                            * (c_total_t - u_total_t)
                            / u_total_t
                        )
                        if u_total_t > 0
                        else 0.0,
                        6,
                    ),

                    "coordinated_mean_energy": round(
                        mean(
                            episode_coordinated_e
                        ),
                        6,
                    ),

                    "uncoordinated_mean_energy": round(
                        mean(
                            episode_uncoordinated_e
                        ),
                        6,
                    ),

                    "strict_conflicts": (
                        episode_conflicts
                    ),

                    "harmful_joint_cases": (
                        episode_harmful_joint
                    ),

                    "joint_overrides": (
                        episode_overrides
                    ),

                    "final_coordinated_buffer": round(
                        total_buffer(
                            coordinated_env
                        ),
                        6,
                    ),

                    "final_uncoordinated_buffer": round(
                        total_buffer(
                            uncoordinated_env
                        ),
                        6,
                    ),
                }
            )

    # ========================================================
    # SAVE STEP RESULTS
    # ========================================================

    with open(
        step_csv_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(
                step_rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(
            step_rows
        )

    shutil.copyfile(
        step_csv_path,
        latest_step_csv,
    )

    # ========================================================
    # SAVE EPISODE RESULTS
    # ========================================================

    with open(
        episode_csv_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(
                episode_rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(
            episode_rows
        )

    shutil.copyfile(
        episode_csv_path,
        latest_episode_csv,
    )

    # ========================================================
    # FINAL STATISTICS BY RADIO REGIME
    # ========================================================

    summary_lines = [
        "=" * 68,
        "V2 STAGE 2B PAIRED DYNAMIC VALIDATION BY RADIO REGIME",
        "=" * 68,
        "",
        f"Seed: {SEED}",
        f"Radio regimes: {len(RADIO_REGIMES)}",
        f"Episodes per regime: {NUM_EPISODES}",
        f"Steps per episode: {STEPS_PER_EPISODE}",
        (
            "Total dynamic decisions: "
            f"{len(RADIO_REGIMES) * NUM_EPISODES * STEPS_PER_EPISODE}"
        ),
        (
            "Fixed arrival range per UE: "
            f"{ARRIVAL_MIN:.2f}-{ARRIVAL_MAX:.2f}"
        ),
        (
            "Approx. mean aggregate offered load: "
            f"{4.0 * ((ARRIVAL_MIN + ARRIVAL_MAX) / 2.0):.2f}"
        ),
        (
            "Traffic disturbance range: +/-"
            f"{TRAFFIC_VARIATION:.2f}"
        ),
        f"Per-link fading fraction: +/-{FADING_FRACTION:.2f}",
        "",
    ]

    # --------------------------------------------------------
    # REGIME-SPECIFIC RESULTS
    # --------------------------------------------------------

    for radio_regime, radio_config in RADIO_REGIMES.items():

        regime_steps = [
            row
            for row in step_rows
            if row["radio_regime"] == radio_regime
        ]

        regime_episodes = [
            row
            for row in episode_rows
            if row["radio_regime"] == radio_regime
        ]

        regime_classifications = Counter(
            row["classification"]
            for row in regime_steps
        )

        regime_selections = Counter(
            row["selected_candidate"]
            for row in regime_steps
        )

        regime_mismatches = sum(
            1
            for row in regime_steps
            if (
                row["classification"]
                != row["expected_classification"]
            )
        )

        regime_feasibility_violations = sum(
            1
            for row in regime_steps
            if (
                float(row["coordinated_throughput"])
                + EPSILON
                < float(row["T0"])
            )
        )

        regime_harmful = [
            row
            for row in regime_steps
            if row["harmful_joint"]
        ]

        regime_harmful_blocked = sum(
            1
            for row in regime_harmful
            if row["selected_candidate"] != "joint"
        )

        regime_strict = [
            row
            for row in regime_steps
            if row["strict_indirect_conflict"]
        ]

        regime_strict_blocked = sum(
            1
            for row in regime_strict
            if row["selected_candidate"] != "joint"
        )

        regime_same_state_gains = [
            float(
                row["same_state_gain_vs_joint"]
            )
            for row in regime_steps
        ]

        regime_c_throughput = [
            float(
                row["coordinated_throughput"]
            )
            for row in regime_steps
        ]

        regime_u_throughput = [
            float(
                row["uncoordinated_throughput"]
            )
            for row in regime_steps
        ]

        regime_c_energy = [
            float(
                row["coordinated_energy"]
            )
            for row in regime_steps
        ]

        regime_u_energy = [
            float(
                row["uncoordinated_energy"]
            )
            for row in regime_steps
        ]

        regime_c_fairness = [
            float(
                row["coordinated_fairness"]
            )
            for row in regime_steps
        ]

        regime_u_fairness = [
            float(
                row["uncoordinated_fairness"]
            )
            for row in regime_steps
        ]

        regime_c_buffers = [
            float(
                row["coordinated_next_buffer"]
            )
            for row in regime_steps
        ]

        regime_u_buffers = [
            float(
                row["uncoordinated_next_buffer"]
            )
            for row in regime_steps
        ]

        c_total = sum(
            regime_c_throughput
        )

        u_total = sum(
            regime_u_throughput
        )

        trajectory_difference = (
            c_total - u_total
        )

        trajectory_difference_percent = (
            100.0
            * trajectory_difference
            / u_total
            if u_total > 0
            else 0.0
        )

        harmful_block_rate = (
            100.0
            * regime_harmful_blocked
            / len(regime_harmful)
            if regime_harmful
            else 0.0
        )

        strict_block_rate = (
            100.0
            * regime_strict_blocked
            / len(regime_strict)
            if regime_strict
            else 0.0
        )

        positive_episodes = sum(
            1
            for row in regime_episodes
            if row["throughput_difference"] > 0
        )

        negative_episodes = sum(
            1
            for row in regime_episodes
            if row["throughput_difference"] < 0
        )

        tied_episodes = (
            len(regime_episodes)
            - positive_episodes
            - negative_episodes
        )

        summary_lines.extend(
            [
                "-" * 68,
                f"RADIO REGIME: {radio_regime.upper()}",
                "-" * 68,
                (
                    "Cross/direct ratio range: "
                    f"{radio_config['cross_ratio_min']:.2f}"
                    "-"
                    f"{radio_config['cross_ratio_max']:.2f}"
                ),
                "",
                "INTERACTION CLASSIFICATIONS",
                (
                    "safe_joint: "
                    f"{regime_classifications['safe_joint']}"
                ),
                (
                    "individual_proposal_issue: "
                    f"{regime_classifications['individual_proposal_issue']}"
                ),
                (
                    "indirect_conflict: "
                    f"{regime_classifications['indirect_conflict']}"
                ),
                "",
                "COORDINATOR DECISIONS",
                (
                    "original: "
                    f"{regime_selections['original']}"
                ),
                (
                    "power_only: "
                    f"{regime_selections['power_only']}"
                ),
                (
                    "resource_only: "
                    f"{regime_selections['resource_only']}"
                ),
                (
                    "joint: "
                    f"{regime_selections['joint']}"
                ),
                (
                    "unknown: "
                    f"{regime_selections['unknown']}"
                ),
                "",
                "CONSISTENCY / SAFETY",
                (
                    "Classification mismatches: "
                    f"{regime_mismatches}"
                ),
                (
                    "Throughput-feasibility violations: "
                    f"{regime_feasibility_violations}"
                ),
                (
                    "Harmful joint cases (TJ < T0): "
                    f"{len(regime_harmful)}"
                ),
                (
                    "Harmful joint actions blocked: "
                    f"{regime_harmful_blocked}/"
                    f"{len(regime_harmful)} "
                    f"({harmful_block_rate:.2f}%)"
                ),
                (
                    "Strict indirect conflicts: "
                    f"{len(regime_strict)}"
                ),
                (
                    "Strict indirect conflicts blocked: "
                    f"{regime_strict_blocked}/"
                    f"{len(regime_strict)} "
                    f"({strict_block_rate:.2f}%)"
                ),
                "",
                "SAME-STATE COORDINATION EFFECT",
                (
                    "Mean selected-action gain vs joint proposal: "
                    f"{mean(regime_same_state_gains):+.4f}"
                ),
                "",
                "PAIRED TRAJECTORY PERFORMANCE",
                (
                    "Mean coordinated throughput per step: "
                    f"{mean(regime_c_throughput):.4f}"
                ),
                (
                    "Mean uncoordinated throughput per step: "
                    f"{mean(regime_u_throughput):.4f}"
                ),
                (
                    "Aggregate trajectory throughput difference: "
                    f"{trajectory_difference:+.4f}"
                ),
                (
                    "Aggregate trajectory throughput difference (%): "
                    f"{trajectory_difference_percent:+.2f}%"
                ),
                (
                    "Mean coordinated energy: "
                    f"{mean(regime_c_energy):.4f}"
                ),
                (
                    "Mean uncoordinated energy: "
                    f"{mean(regime_u_energy):.4f}"
                ),
                (
                    "Mean coordinated fairness: "
                    f"{mean(regime_c_fairness):.4f}"
                ),
                (
                    "Mean uncoordinated fairness: "
                    f"{mean(regime_u_fairness):.4f}"
                ),
                (
                    "Mean coordinated total buffer: "
                    f"{mean(regime_c_buffers):.4f}"
                ),
                (
                    "Mean uncoordinated total buffer: "
                    f"{mean(regime_u_buffers):.4f}"
                ),
                "",
                "EPISODE OUTCOMES",
                (
                    "Higher coordinated cumulative throughput: "
                    f"{positive_episodes}/"
                    f"{len(regime_episodes)}"
                ),
                (
                    "Lower coordinated cumulative throughput: "
                    f"{negative_episodes}/"
                    f"{len(regime_episodes)}"
                ),
                (
                    "Tied cumulative throughput: "
                    f"{tied_episodes}/"
                    f"{len(regime_episodes)}"
                ),
                "",
            ]
        )

    # --------------------------------------------------------
    # OUTPUT FILES
    # --------------------------------------------------------

    summary_lines.extend(
        [
            "=" * 68,
            "FILES",
            step_csv_path,
            latest_step_csv,
            episode_csv_path,
            latest_episode_csv,
            summary_path,
            latest_summary,
        ]
    )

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