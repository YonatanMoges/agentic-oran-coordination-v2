# experiments/experiment_14_llm_multiseed.py

import argparse
import csv
import os
import statistics
import sys
from datetime import datetime


PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)


from experiments.experiment_11_dynamic_supervisor import (
    run_dynamic_mode,
    summarize_run,
)

from experiments.experiment_13_llm_dynamic_pilot import (
    run_llm_dynamic_mode,
    summarize_llm_run,
)


DEFAULT_SEEDS = [1, 7, 21]


NETWORK_METRICS = [
    "avg_throughput",
    "avg_interference",
    "avg_energy",
    "avg_reward",
    "avg_delay",
    "avg_fairness",
]


def count_safety_rejections(
    supervisor_records,
):
    """
    Count LLM decisions rejected by the semantic
    safety validation layer.
    """

    return sum(
        1
        for record in supervisor_records
        if record.get(
            "safety_rejected",
            False,
        )
    )


def build_llm_seed_summary(
    seed,
    results,
    step_rows,
    supervisor_records,
):
    """
    Build one per-seed summary for the guarded
    Gemini controller.

    This mirrors the summary format used for the
    fixed and deterministic controllers while
    adding LLM-specific metrics.
    """

    count = len(results)

    if count == 0:
        raise ValueError(
            "Cannot summarize an empty LLM run."
        )

    policy_switches = sum(
        1
        for record in supervisor_records
        if record.get(
            "policy_changed",
            False,
        )
    )

    latencies = [
        record.get(
            "latency_seconds",
            0.0,
        )
        for record in supervisor_records
    ]

    valid_responses = sum(
        1
        for record in supervisor_records
        if record.get(
            "valid_response",
            False,
        )
    )

    fallbacks = sum(
        1
        for record in supervisor_records
        if record.get(
            "llm_used_fallback",
            False,
        )
    )

    safety_rejections = (
        count_safety_rejections(
            supervisor_records
        )
    )
    total_api_attempts = sum(
        record.get(
            "api_attempts",
            0,
        )
        for record in supervisor_records
    )

    total_transient_retries = sum(
        record.get(
            "transient_retry_count",
            0,
        )
        for record in supervisor_records
    )

    avg_latency = 0.0

    if latencies:
        avg_latency = (
            sum(latencies)
            / len(latencies)
        )

    return {
        "controller": "llm_adaptive",
        "seed": seed,
        "steps": count,
        "avg_throughput": sum(
            result["throughput"]
            for result in results
        ) / count,
        "avg_interference": sum(
            result["interference"]
            for result in results
        ) / count,
        "avg_energy": sum(
            result["energy"]
            for result in results
        ) / count,
        "avg_reward": sum(
            result["reward"]
            for result in results
        ) / count,
        "avg_delay": sum(
            result["avg_delay"]
            for result in results
        ) / count,
        "avg_fairness": sum(
            result["fairness"]
            for result in results
        ) / count,
        "conflicts_detected": sum(
            1
            for row in step_rows
            if row.get(
                "conflict_detected",
                False,
            )
        ),
        "actions_changed": sum(
            1
            for row in step_rows
            if row.get(
                "action_changed",
                False,
            )
        ),
        "supervisor_reviews": len(
            supervisor_records
        ),
        "policy_switches": (
            policy_switches
        ),
        "avg_llm_latency_seconds": (
            avg_latency
        ),
        "valid_llm_responses": (
            valid_responses
        ),
        "llm_fallbacks": fallbacks,
        "safety_rejections": (
            safety_rejections
        ),
        "api_attempts": (
        total_api_attempts
    ),
    "transient_retries": (
        total_transient_retries
    ),
    }


def aggregate_controller(
    raw_rows,
    controller,
):
    """
    Aggregate all seeds for one controller.
    """

    matching_rows = [
        row
        for row in raw_rows
        if row["controller"] == controller
    ]

    if not matching_rows:
        raise ValueError(
            f"No rows found for "
            f"controller={controller}"
        )

    output = {
        "controller": controller,
        "seeds": len(matching_rows),
    }

    metrics = [
        "avg_throughput",
        "avg_interference",
        "avg_energy",
        "avg_reward",
        "avg_delay",
        "avg_fairness",
        "conflicts_detected",
        "actions_changed",
        "supervisor_reviews",
        "policy_switches",
    ]

    if controller == "llm_adaptive":
        metrics.extend(
            [
                "avg_llm_latency_seconds",
                "valid_llm_responses",
                "llm_fallbacks",
                "safety_rejections",
                "api_attempts",
                "transient_retries",
            ]
        )

    for metric in metrics:

        values = [
            float(row[metric])
            for row in matching_rows
        ]

        output[
            f"{metric}_mean"
        ] = round(
            statistics.mean(values),
            6,
        )

        if len(values) > 1:
            output[
                f"{metric}_std"
            ] = round(
                statistics.stdev(values),
                6,
            )
        else:
            output[
                f"{metric}_std"
            ] = 0.0

    return output


def save_csv(
    rows,
    filename,
    fieldnames,
):
    with open(
        filename,
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Run Experiment 14 for selected paired seeds."
        )
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=DEFAULT_SEEDS,
        help=(
            "Seeds to evaluate. "
            "Example: --seeds 42 84 126"
        ),
    )

    return parser.parse_args()

def run_experiment(seeds):

    seed_tag = "-".join(
        str(seed)
        for seed in seeds
    )
    results_directory = os.path.join(
        PROJECT_ROOT,
        "results",
    )

    os.makedirs(
        results_directory,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    raw_filename = os.path.join(
        results_directory,
        (
            f"experiment_14_raw_seeds_{seed_tag}_"
            f"{timestamp}.csv"
        ),
    )

    summary_filename = os.path.join(
        results_directory,
        (
            f"experiment_14_summary_seeds_{seed_tag}_"
            f"{timestamp}.csv"
        ),
    )

    decision_filename = os.path.join(
        results_directory,
        (
            f"experiment_14_llm_decisions_seeds_{seed_tag}_"
            f"{timestamp}.csv"
        ),
    )

    raw_rows = []
    all_llm_decisions = []

    print(
        "Experiment 14: Guarded Gemini "
        "Multi-Seed Evaluation"
    )

    print(
        f"Seeds: {seeds}"
    )

    print(
        "Controllers:"
    )

    print(
        "  1. fixed"
    )

    print(
        "  2. deterministic_adaptive"
    )

    print(
        "  3. llm_adaptive"
    )

    print(
        f"Expected Gemini calls: "
        f"{len(seeds) * 5}"
    )

    #
    # Run paired seeds.
    #
    for seed in seeds:

        print(
            "\n================================"
        )

        print(
            f"Seed {seed}"
        )

        print(
            "================================"
        )

        #
        # Fixed moderate policy
        #
        print(
            "\nRunning fixed controller..."
        )

        (
            fixed_results,
            fixed_steps,
            fixed_records,
        ) = run_dynamic_mode(
            controller_type="fixed",
            seed=seed,
        )

        fixed_summary = summarize_run(
            controller="fixed",
            seed=seed,
            results=fixed_results,
            step_rows=fixed_steps,
            supervisor_records=(
                fixed_records
            ),
        )

        fixed_summary[
            "avg_llm_latency_seconds"
        ] = ""

        fixed_summary[
            "valid_llm_responses"
        ] = ""

        fixed_summary[
            "llm_fallbacks"
        ] = ""

        fixed_summary[
            "safety_rejections"
        ] = ""

        raw_rows.append(
            fixed_summary
        )

        #
        # Deterministic adaptive supervisor
        #
        print(
            "Running deterministic "
            "adaptive controller..."
        )

        (
            deterministic_results,
            deterministic_steps,
            deterministic_records,
        ) = run_dynamic_mode(
            controller_type="adaptive",
            seed=seed,
        )

        deterministic_summary = summarize_run(
            controller=(
                "deterministic_adaptive"
            ),
            seed=seed,
            results=(
                deterministic_results
            ),
            step_rows=(
                deterministic_steps
            ),
            supervisor_records=(
                deterministic_records
            ),
        )

        deterministic_summary[
            "avg_llm_latency_seconds"
        ] = ""

        deterministic_summary[
            "valid_llm_responses"
        ] = ""

        deterministic_summary[
            "llm_fallbacks"
        ] = ""

        deterministic_summary[
            "safety_rejections"
        ] = ""

        raw_rows.append(
            deterministic_summary
        )

        #
        # Guarded Gemini supervisor
        #
        print(
            "Running guarded Gemini "
            "controller..."
        )

        (
            llm_results,
            llm_steps,
            llm_records,
        ) = run_llm_dynamic_mode(
            seed=seed
        )

        llm_summary = (
            build_llm_seed_summary(
                seed=seed,
                results=llm_results,
                step_rows=llm_steps,
                supervisor_records=(
                    llm_records
                ),
            )
        )

        raw_rows.append(
            llm_summary
        )

        #
        # Preserve decision-level LLM records.
        #
        for record in llm_records:

            all_llm_decisions.append(
                {
                    "seed": seed,
                    "step": record[
                        "step"
                    ],
                    "scenario": record[
                        "scenario"
                    ],
                    "current_policy": record[
                        "current_policy"
                    ],
                    "selected_policy": record[
                        "selected_policy"
                    ],
                    "policy_changed": record[
                        "policy_changed"
                    ],
                    "diagnosis": record[
                        "diagnosis"
                    ],
                    "reason": record[
                        "reason"
                    ],
                    "confidence": record[
                        "confidence"
                    ],
                    "review_after_steps": (
                        record[
                            "review_after_steps"
                        ]
                    ),
                    "provider": record.get(
                        "provider",
                        "",
                    ),
                    "model": record.get(
                        "model",
                        "",
                    ),
                    "latency_seconds": (
                        record.get(
                            "latency_seconds",
                            0.0,
                        )
                    ),
                    "api_attempts": (
                        record.get(
                            "api_attempts",
                            0,
                        )
                    ),
                    "transient_retry_count": (
                        record.get(
                            "transient_retry_count",
                            0,
                        )
                    ),
                    "final_api_status": (
                        record.get(
                            "final_api_status",
                            "",
                        )
                    ),
                    "valid_response": (
                        record.get(
                            "valid_response",
                            False,
                        )
                    ),
                    "used_fallback": (
                        record.get(
                            "llm_used_fallback",
                            False,
                        )
                    ),
                    "safety_rejected": (
                        record.get(
                            "safety_rejected",
                            False,
                        )
                    ),
                    "safety_reason": (
                        record.get(
                            "safety_reason",
                            "",
                        )
                    ),
                    "error": record.get(
                        "llm_error",
                        "",
                    ),
                }
            )

        print(
            f"Seed {seed} complete."
        )

    #
    # Aggregate controller results.
    #
    summary_rows = [
        aggregate_controller(
            raw_rows,
            "fixed",
        ),
        aggregate_controller(
            raw_rows,
            "deterministic_adaptive",
        ),
        aggregate_controller(
            raw_rows,
            "llm_adaptive",
        ),
    ]

    #
    # Raw per-seed results CSV
    #
    raw_fieldnames = [
        "controller",
        "seed",
        "steps",
        "avg_throughput",
        "avg_interference",
        "avg_energy",
        "avg_reward",
        "avg_delay",
        "avg_fairness",
        "conflicts_detected",
        "actions_changed",
        "supervisor_reviews",
        "policy_switches",
        "avg_llm_latency_seconds",
        "valid_llm_responses",
        "llm_fallbacks",
        "safety_rejections",
        "api_attempts",
        "transient_retries",
    ]

    save_csv(
        raw_rows,
        raw_filename,
        raw_fieldnames,
    )

    #
    # Aggregated summary CSV
    #
    summary_fieldnames = [
        "controller",
        "seeds",

        "avg_throughput_mean",
        "avg_throughput_std",

        "avg_interference_mean",
        "avg_interference_std",

        "avg_energy_mean",
        "avg_energy_std",

        "avg_reward_mean",
        "avg_reward_std",

        "avg_delay_mean",
        "avg_delay_std",

        "avg_fairness_mean",
        "avg_fairness_std",

        "conflicts_detected_mean",
        "conflicts_detected_std",

        "actions_changed_mean",
        "actions_changed_std",

        "supervisor_reviews_mean",
        "supervisor_reviews_std",

        "policy_switches_mean",
        "policy_switches_std",

        "avg_llm_latency_seconds_mean",
        "avg_llm_latency_seconds_std",

        "valid_llm_responses_mean",
        "valid_llm_responses_std",

        "llm_fallbacks_mean",
        "llm_fallbacks_std",

        "safety_rejections_mean",
        "safety_rejections_std",

        "api_attempts_mean",
        "api_attempts_std",

        "transient_retries_mean",
        "transient_retries_std",
    ]

    #
    # Non-LLM controllers do not have these fields,
    # so insert blanks before writing the shared schema.
    #
    llm_only_fields = [
        "avg_llm_latency_seconds_mean",
        "avg_llm_latency_seconds_std",
        "valid_llm_responses_mean",
        "valid_llm_responses_std",
        "llm_fallbacks_mean",
        "llm_fallbacks_std",
        "safety_rejections_mean",
        "safety_rejections_std",
        "api_attempts_mean",
        "api_attempts_std",
        "transient_retries_mean",
        "transient_retries_std",
    ]

    for row in summary_rows:
        for field in llm_only_fields:
            row.setdefault(
                field,
                "",
            )

    save_csv(
        summary_rows,
        summary_filename,
        summary_fieldnames,
    )

    #
    # LLM decision-level CSV
    #
    decision_fieldnames = [
        "seed",
        "step",
        "scenario",
        "current_policy",
        "selected_policy",
        "policy_changed",
        "diagnosis",
        "reason",
        "confidence",
        "review_after_steps",
        "provider",
        "model",
        "latency_seconds",
        "api_attempts",
        "transient_retry_count",
        "final_api_status",
        "valid_response",
        "used_fallback",
        "safety_rejected",
        "safety_reason",
        "error",
    ]

    save_csv(
        all_llm_decisions,
        decision_filename,
        decision_fieldnames,
    )

    #
    # Console output
    #
    print(
        "\n================================"
    )

    print(
        "Experiment 14 Summary"
    )

    print(
        "================================"
    )

    for row in summary_rows:
        print(
            "\nController:",
            row["controller"],
        )

        print(
            "Throughput:",
            row[
                "avg_throughput_mean"
            ],
        )

        print(
            "Interference:",
            row[
                "avg_interference_mean"
            ],
        )

        print(
            "Energy:",
            row[
                "avg_energy_mean"
            ],
        )

        print(
            "Reward:",
            row[
                "avg_reward_mean"
            ],
        )

        print(
            "Delay:",
            row[
                "avg_delay_mean"
            ],
        )

        print(
            "Fairness:",
            row[
                "avg_fairness_mean"
            ],
        )

        print(
            "Policy switches:",
            row[
                "policy_switches_mean"
            ],
        )

        if (
            row["controller"]
            == "llm_adaptive"
        ):
            print(
                "Average LLM latency:",
                row[
                    "avg_llm_latency_seconds_mean"
                ],
            )

            print(
                "Valid responses:",
                row[
                    "valid_llm_responses_mean"
                ],
            )

            print(
                "Fallbacks:",
                row[
                    "llm_fallbacks_mean"
                ],
            )

            print(
                "Safety rejections:",
                row[
                    "safety_rejections_mean"
                ],
            )

    print(
        f"\nSaved raw results to: "
        f"{raw_filename}"
    )

    print(
        f"Saved summary to: "
        f"{summary_filename}"
    )

    print(
        f"Saved LLM decisions to: "
        f"{decision_filename}"
    )


if __name__ == "__main__":
    args = parse_arguments()

    run_experiment(
        seeds=args.seeds
    )