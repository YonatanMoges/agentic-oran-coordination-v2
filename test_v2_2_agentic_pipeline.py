# test_v2_2_agentic_pipeline.py

import json

from environment import ORANEnvironment

from agentic_coordination_v2_2 import (
    preview_aware_agentic_coordination,
)


INPUT_FILE = (
    "results/"
    "v2_2_conflict_structures.json"
)


with open(
    INPUT_FILE,
    "r",
) as file:

    discovered = json.load(
        file
    )


record = (
    discovered[
        "revise_both"
    ]
)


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

print("Starting full agentic pipeline...", flush=True)

(
    final_power,
    final_allocation,
    log,

) = preview_aware_agentic_coordination(

    env=env,

    current_power=(
        record[
            "current_power"
        ]
    ),

    current_allocation=(
        record[
            "current_allocation"
        ]
    ),

    power_proposal=(
        record[
            "power_proposal"
        ]
    ),

    resource_proposal=(
        record[
            "resource_proposal"
        ]
    ),

    operator_priority="balanced",

    throughput_trend="stable",
)


decision = (
    log[
        "supervisory_decision"
    ]
)


coordination = (
    log[
        "coordination_log"
    ]
)


print()
print("========================================")
print("PREVIEW-AWARE AGENTIC PIPELINE")
print("========================================")

print(
    "Classification:",
    log[
        "classification"
    ],
)

print(
    "Gemini invoked:",
    log[
        "gemini_invoked"
    ],
)

print(
    "Selected policy:",
    decision[
        "selected_policy"
    ],
)

print(
    "Selected strategy:",
    decision[
        "selected_strategy"
    ],
)

print(
    "Fallback:",
    decision[
        "used_fallback"
    ],
)

print(
    "Reason:",
    decision[
        "reason"
    ],
)

print()

print(
    "Final candidate:",
    coordination.get(
        "final_candidate"
    ),
)

print(
    "Final throughput:",
    coordination.get(
        "final_throughput"
    ),
)

print(
    "Final energy:",
    coordination.get(
        "final_energy"
    ),
)

print(
    "Throughput feasible:",
    coordination.get(
        "throughput_feasible"
    ),
)

print()

print(
    "Final power:",
    final_power,
)

print(
    "Final allocation:",
    final_allocation,
)

print()
print("========================================")
print("PIPELINE TEST COMPLETE")
print("========================================")