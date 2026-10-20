# experiment_v2_2_gemini_random_conflicts.py
#
# Randomized live-Gemini evaluation of the preview-aware
# agentic coordination architecture.
#
# Design:
#
#   30 naturally occurring indirect-conflict states
#       x
#   3 operator intents
#
#   balanced
#   throughput
#   energy
#
# Total target:
#
#   90 valid Gemini decisions
#
# Goals:
#
#   1. Test policy sensitivity to operator intent.
#   2. Test mitigation-strategy adaptation on naturally
#      occurring random conflict states.
#   3. Compare Gemini's chosen strategy with the
#      deterministic best strategy under the selected policy.
#   4. Verify throughput safety.
#   5. Measure strategy switching across intents.
#   6. Record fallback and latency behavior.
#
# IMPORTANT:
#
#   - Only successful live Gemini decisions are saved.
#   - Any fallback/API failure pauses the experiment.
#   - The experiment is fully resumable.
#   - State generation is deterministic through a fixed seed.


import csv
import json
import os
import random
import sys
import time

from environment import ORANEnvironment

from agents import (
    PowerAgent,
    ResourceAgent,
)

from coordination import (
    evaluate_interaction,
    classify_interaction,
)

from coordination_v2_2 import (
    build_complete_candidate_universe,
    calculate_shared_normalization,
    evaluate_candidate_family,
    select_best_feasible_candidate,
)

from agentic_supervisor import (
    get_policy_settings,
)

from agentic_coordination_v2_2 import (
    preview_aware_agentic_coordination,
)

from experiment_v2_agent_randomized_validation import (
    random_power,
    random_allocation,
    randomize_environment,
    populate_previous_throughput,
)


SEED = 20261012

TARGET_STATES = 30

MAX_RANDOM_TRIALS = 20000

INTENTS = [
    "balanced",
    "throughput",
    "energy",
]


EXPECTED_POLICY = {
    "balanced": "balanced",
    "throughput": "throughput_focused",
    "energy": "energy_aware",
}


STATE_FILE = (
    "results/"
    "v2_2_gemini_random_conflict_states.json"
)


OUTPUT_FILE = (
    "results/"
    "v2_2_gemini_random_conflicts_live.csv"
)


FIELDNAMES = [
    "state_id",
    "operator_intent",
    "expected_policy",
    "selected_policy",
    "policy_match",
    "reference_strategy",
    "selected_strategy",
    "strategy_match",
    "strategy_changed_from_balanced",
    "final_candidate",
    "T0",
    "final_throughput",
    "final_energy",
    "throughput_feasible",
    "used_fallback",
    "confidence",
    "latency_seconds",
    "reason",
]


# ============================================================
# PRE-RUN SAFETY CHECK
# ============================================================

if not os.getenv(
    "GEMINI_API_KEY"
):
    raise RuntimeError(
        "GEMINI_API_KEY is not set. "
        "Load it before running this experiment."
    )


# ============================================================
# HELPERS
# ============================================================

def save_rows(
    rows,
):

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


def load_rows():

    if not os.path.exists(
        OUTPUT_FILE
    ):
        return []


    rows = []


    with open(
        OUTPUT_FILE,
        newline="",
    ) as file:

        reader = csv.DictReader(
            file
        )


        for row in reader:

            row[
                "state_id"
            ] = int(
                row[
                    "state_id"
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
                "strategy_match"
            ] = (
                row[
                    "strategy_match"
                ]
                == "True"
            )


            row[
                "strategy_changed_from_balanced"
            ] = (
                row[
                    "strategy_changed_from_balanced"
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
                "T0"
            ] = float(
                row[
                    "T0"
                ]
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


def make_state_record(
    state_id,
    env,
    current_power,
    current_allocation,
    power_proposal,
    resource_proposal,
):

    return {

        "state_id": (
            state_id
        ),

        "channel_gains": (
            env.channel_gains
        ),

        "noise_power": (
            env.noise_power
        ),

        "users": (
            env.users
        ),

        "current_power": (
            current_power
        ),

        "current_allocation": (
            current_allocation
        ),

        "power_proposal": (
            power_proposal
        ),

        "resource_proposal": (
            resource_proposal
        ),
    }


def restore_environment(
    record,
):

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


    return env


def deterministic_reference_strategy(
    env,
    current_power,
    current_allocation,
    power_proposal,
    resource_proposal,
    policy_name,
):
    """
    Select the best feasible candidate from the COMPLETE
    bounded universe under one policy.

    The returned source is the deterministic reference
    strategy for the selected policy.
    """

    interaction = (
        evaluate_interaction(
            env=env,
            current_power=current_power,
            current_allocation=current_allocation,
            power_proposal=power_proposal,
            resource_proposal=resource_proposal,
        )
    )


    t0 = (
        interaction[
            "original"
        ][
            "throughput"
        ]
    )


    universe = (
        build_complete_candidate_universe(
            current_power=current_power,
            power_proposal=power_proposal,
            current_allocation=current_allocation,
            resource_proposal=resource_proposal,
        )
    )


    (
        shared_tmax,
        shared_emax,

    ) = calculate_shared_normalization(
        env=env,
        complete_candidate_universe=(
            universe
        ),
    )


    settings = (
        get_policy_settings(
            policy_name
        )
    )


    evaluated = (
        evaluate_candidate_family(
            env=env,
            candidates=universe,
            baseline_throughput=t0,
            throughput_weight=(
                settings[
                    "throughput_weight"
                ]
            ),
            energy_weight=(
                settings[
                    "energy_weight"
                ]
            ),
            normalization_max_throughput=(
                shared_tmax
            ),
            normalization_max_energy=(
                shared_emax
            ),
        )
    )


    best = (
        select_best_feasible_candidate(
            evaluated
        )
    )


    source = (
        best.get(
            "source"
        )
    )


    name = (
        best[
            "name"
        ]
    )


    # Map original candidate-family labels to supervisory
    # strategy labels where necessary.

    if (
        name
        == "original"
    ):
        return "retain_original"


    if (
        name
        == "power_only"
    ):
        return "prefer_power"


    if (
        name
        == "resource_only"
    ):
        return "prefer_resource"


    if (
        source
        in {
            "moderate_power",
            "moderate_resource",
            "revise_both",
        }
    ):
        return source


    if (
        name.startswith(
            "moderate_power"
        )
    ):
        return "moderate_power"


    if (
        name.startswith(
            "moderate_resource"
        )
    ):
        return "moderate_resource"


    if (
        name.startswith(
            "revise_both"
        )
    ):
        return "revise_both"


    raise RuntimeError(
        "Unable to map deterministic reference candidate: "
        f"name={name}, source={source}"
    )


# ============================================================
# STATE DISCOVERY
# ============================================================

if os.path.exists(
    STATE_FILE
):

    with open(
        STATE_FILE,
        "r",
    ) as file:

        states = json.load(
            file
        )


    print(
        "Loaded existing random conflict states:",
        len(
            states
        ),
    )


else:

    print()
    print("========================================")
    print("DISCOVERING RANDOM INDIRECT CONFLICTS")
    print("========================================")


    rng = random.Random(
        SEED
    )


    power_agent = (
        PowerAgent()
    )


    resource_agent = (
        ResourceAgent()
    )


    states = []


    for trial in range(
        1,
        MAX_RANDOM_TRIALS + 1,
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
                rng
            )
        )


        current_allocation = (
            random_allocation(
                rng,
                env,
            )
        )


        populate_previous_throughput(
            env,
            current_power,
            current_allocation,
        )


        state = {
            "throughput": sum(
                user.get(
                    "previous_throughput",
                    0.0,
                )
                for user
                in env.users.values()
            ),
            "interference": 0.0,
        }


        power_message = (
            power_agent.propose_action(
                state
            )
        )


        resource_message = (
            resource_agent.propose_action(
                {
                    "users": (
                        env.users
                    )
                }
            )
        )


        power_proposal = (
            power_message[
                "proposal"
            ]
        )


        resource_proposal = (
            resource_message[
                "proposal"
            ]
        )


        interaction = (
            evaluate_interaction(
                env=env,
                current_power=current_power,
                current_allocation=current_allocation,
                power_proposal=power_proposal,
                resource_proposal=resource_proposal,
            )
        )


        if (
            classify_interaction(
                interaction
            )
            != "indirect_conflict"
        ):

            continue


        state_id = (
            len(
                states
            )
            + 1
        )


        states.append(
            make_state_record(
                state_id=state_id,
                env=env,
                current_power=current_power,
                current_allocation=current_allocation,
                power_proposal=power_proposal,
                resource_proposal=resource_proposal,
            )
        )


        print(
            f"Found indirect conflict "
            f"{state_id}/{TARGET_STATES} "
            f"at random trial {trial}"
        )


        if (
            len(
                states
            )
            >= TARGET_STATES
        ):
            break


    if (
        len(
            states
        )
        < TARGET_STATES
    ):

        raise RuntimeError(
            "Could not discover enough indirect-conflict "
            "states."
        )


    os.makedirs(
        "results",
        exist_ok=True,
    )


    with open(
        STATE_FILE,
        "w",
    ) as file:

        json.dump(
            states,
            file,
            indent=2,
        )


    print(
        "Saved state set to:",
        STATE_FILE,
    )


# ============================================================
# LIVE GEMINI EVALUATION
# ============================================================

rows = (
    load_rows()
)


completed = {
    (
        row[
            "state_id"
        ],
        row[
            "operator_intent"
        ],
    )
    for row in rows
}


print()
print("========================================")
print("RANDOM GEMINI CONFLICT EVALUATION")
print("========================================")

print(
    "Target valid decisions:",
    TARGET_STATES
    * len(
        INTENTS
    ),
)

print(
    "Previously completed:",
    len(
        completed
    ),
)

print(
    "Remaining:",
    (
        TARGET_STATES
        * len(
            INTENTS
        )
        - len(
            completed
        )
    ),
)


for state_record in states:

    state_id = (
        state_record[
            "state_id"
        ]
    )


    for operator_intent in (
        INTENTS
    ):

        key = (
            state_id,
            operator_intent,
        )


        if (
            key
            in completed
        ):

            continue


        print()
        print("========================================")

        print(
            "State:",
            state_id,
            "/",
            TARGET_STATES,
        )

        print(
            "Intent:",
            operator_intent,
        )

        print("========================================")


        env = (
            restore_environment(
                state_record
            )
        )


        current_power = (
            state_record[
                "current_power"
            ]
        )


        current_allocation = (
            state_record[
                "current_allocation"
            ]
        )


        power_proposal = (
            state_record[
                "power_proposal"
            ]
        )


        resource_proposal = (
            state_record[
                "resource_proposal"
            ]
        )


        interaction = (
            evaluate_interaction(
                env=env,
                current_power=current_power,
                current_allocation=current_allocation,
                power_proposal=power_proposal,
                resource_proposal=resource_proposal,
            )
        )


        t0 = (
            interaction[
                "original"
            ][
                "throughput"
            ]
        )


        expected_policy = (
            EXPECTED_POLICY[
                operator_intent
            ]
        )


        reference_strategy = (
            deterministic_reference_strategy(
                env=env,
                current_power=current_power,
                current_allocation=current_allocation,
                power_proposal=power_proposal,
                resource_proposal=resource_proposal,
                policy_name=expected_policy,
            )
        )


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


        metadata = (
            log[
                "supervisor_metadata"
            ]
        )


        # ----------------------------------------------------
        # INVALID LIVE OBSERVATION
        # ----------------------------------------------------

        if decision.get(
            "used_fallback",
            False,
        ):

            print()
            print(
                "GEMINI SUPERVISOR FALLBACK."
            )

            print(
                "This observation will NOT be saved."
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


        policy_match = (
            selected_policy
            == expected_policy
        )


        strategy_match = (
            selected_strategy
            == reference_strategy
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


        final_candidate = (
            coordination[
                "final_candidate"
            ]
        )


        throughput_feasible = (
            coordination[
                "throughput_feasible"
            ]
        )


        # ----------------------------------------------------
        # STRATEGY CHANGE RELATIVE TO BALANCED INTENT
        # ----------------------------------------------------

        balanced_strategy = None


        for previous in rows:

            if (
                previous[
                    "state_id"
                ]
                == state_id
                and previous[
                    "operator_intent"
                ]
                == "balanced"
            ):

                balanced_strategy = (
                    previous[
                        "selected_strategy"
                    ]
                )

                break


        if (
            operator_intent
            == "balanced"
        ):

            strategy_changed = False

        elif (
            balanced_strategy
            is None
        ):

            strategy_changed = False

        else:

            strategy_changed = (
                selected_strategy
                != balanced_strategy
            )


        row = {

            "state_id": (
                state_id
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

            "reference_strategy": (
                reference_strategy
            ),

            "selected_strategy": (
                selected_strategy
            ),

            "strategy_match": (
                strategy_match
            ),

            "strategy_changed_from_balanced": (
                strategy_changed
            ),

            "final_candidate": (
                final_candidate
            ),

            "T0": (
                t0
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

            "used_fallback": False,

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


        completed.add(
            key
        )


        save_rows(
            rows
        )


        print(
            "Expected policy:",
            expected_policy,
        )

        print(
            "Selected policy:",
            selected_policy,
        )

        print(
            "Policy match:",
            policy_match,
        )

        print(
            "Reference strategy:",
            reference_strategy,
        )

        print(
            "Selected strategy:",
            selected_strategy,
        )

        print(
            "Strategy match:",
            strategy_match,
        )

        print(
            "Strategy changed from balanced:",
            strategy_changed,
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
            "Safety:",
            throughput_feasible,
        )

        print(
            "Confidence:",
            decision[
                "confidence"
            ],
        )


        # Keep below free-tier request-per-minute limits.
        print(
            "Waiting 15 seconds...",
            flush=True,
        )

        time.sleep(
            15
        )


# ============================================================
# FINAL SUMMARY
# ============================================================

total = len(
    rows
)


policy_matches = sum(
    row[
        "policy_match"
    ]
    for row in rows
)


strategy_matches = sum(
    row[
        "strategy_match"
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


states_with_strategy_change = 0


for state_id in range(
    1,
    TARGET_STATES + 1,
):

    state_rows = [
        row
        for row in rows
        if row[
            "state_id"
        ]
        == state_id
    ]


    if (
        len(
            state_rows
        )
        != 3
    ):
        continue


    selected = {
        row[
            "selected_strategy"
        ]
        for row in state_rows
    }


    if (
        len(
            selected
        )
        > 1
    ):

        states_with_strategy_change += 1


latencies = [
    row[
        "latency_seconds"
    ]
    for row in rows
    if isinstance(
        row[
            "latency_seconds"
        ],
        (
            int,
            float,
        ),
    )
]


mean_latency = (
    sum(
        latencies
    )
    / len(
        latencies
    )
    if latencies
    else None
)


print()
print("========================================")
print("RANDOM GEMINI EVALUATION SUMMARY")
print("========================================")

print(
    "Valid decisions:",
    total,
    "/",
    TARGET_STATES
    * len(
        INTENTS
    ),
)

print(
    "Policy-intent matches:",
    policy_matches,
    "/",
    total,
)

print(
    "Strategy-reference matches:",
    strategy_matches,
    "/",
    total,
)

print(
    "States with strategy change across intents:",
    states_with_strategy_change,
    "/",
    TARGET_STATES,
)

print(
    "Distinct selected strategies:",
    distinct_strategies,
)

print(
    "Safety violations:",
    safety_violations,
)

print(
    "Mean Gemini latency:",
    (
        round(
            mean_latency,
            4,
        )
        if mean_latency is not None
        else None
    ),
)

print(
    "Saved to:",
    OUTPUT_FILE,
)

print()
print("========================================")
print("EXPERIMENT COMPLETE")
print("========================================")