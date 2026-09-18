import os
import sys

sys.path.append(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

from agents import PowerAgent, ResourceAgent
from coordination import (
    baseline_coordination,
    proposed_coordination,
)
from trace_environment import TraceDrivenORANEnvironment


TRACE_PATH = (
    "../external_datasets/oran_original/"
    "users_1_1_2/Trial_5"
)


def find_first_multi_active_index(env, min_active_users=2):
    """
    Return the first trace index where at least min_active_users
    have positive resource demand.
    """
    for index in range(len(env.trace)):
        env.current_trace_index = index
        env._load_trace_row(index)

        active_users = [
            ue
            for ue, user in env.users.items()
            if user["buffer"] > 0
        ]

        if len(active_users) >= min_active_users:
            return index, active_users

    raise RuntimeError(
        f"No trace observation found with at least "
        f"{min_active_users} active UEs."
    )


def print_user_state(env):
    print("\n=== TRACE STATE ===")

    print(
        f"Trace index: {env.current_trace_index}, "
        f"timestamp: {env.current_timestamp}"
    )

    for ue, state in env.users.items():
        print(
            f"{ue} "
            f"slice={state['slice_name']} "
            f"channel_quality={state['channel_quality']:.3f} "
            f"demand_proxy={state['buffer']:.3f} "
            f"requested_prbs={state['requested_prbs']:.1f} "
            f"granted_prbs={state['granted_prbs']:.1f} "
            f"measured_throughput="
            f"{state['measured_throughput']:.6f}"
        )


def print_result(label, result):
    print(f"\n=== {label} ===")

    for key in [
        "throughput",
        "interference",
        "energy",
        "reward",
        "avg_delay",
        "fairness",
    ]:
        if key in result:
            print(
                f"{key}: {result[key]}"
            )


def main():
    # -------------------------------------------------
    # Load real O-RAN trace
    # -------------------------------------------------

    env = TraceDrivenORANEnvironment(
        TRACE_PATH
    )

    active_index, active_users = find_first_multi_active_index(
        env,
        min_active_users=2,
    )

    print(
        "First multi-active trace observation "
        f"found at index {active_index}."
    )

    print(
        "Active UEs:",
        active_users,
    )

    print_user_state(env)

    state = env.get_state()

    print(
        "\nTrace-derived throughput:",
        state["throughput"],
    )

    print(
        "Trace-derived interference proxy:",
        state["interference"],
    )

    # -------------------------------------------------
    # Create agents
    # -------------------------------------------------

    power_agent = PowerAgent()
    resource_agent = ResourceAgent()

    # -------------------------------------------------
    # Independent proposals
    # -------------------------------------------------

    power_message = (
        power_agent.propose_action(state)
    )

    resource_message = (
        resource_agent.propose_action(state)
    )

    print(
        "\n=== POWER AGENT PROPOSAL ==="
    )
    print(power_message)

    print(
        "\n=== RESOURCE AGENT PROPOSAL ==="
    )
    print(resource_message)

    initial_power = (
        power_message["proposal"]
    )

    initial_allocation = (
        resource_message["proposal"]
    )

    print(
        "\n=== INITIAL JOINT ACTION ==="
    )

    print(
        "Power:",
        initial_power,
    )

    print(
        "Allocation:",
        initial_allocation,
    )

    # -------------------------------------------------
    # Predict consequence of the initial joint action
    # -------------------------------------------------

    initial_result = env.evaluate_action(
        initial_power,
        initial_allocation,
    )

    initial_predicted_interference = (
        initial_result["interference"]
    )

    print(
        "\nPredicted interference for initial joint action:",
        initial_predicted_interference,
    )

    # -------------------------------------------------
    # Baseline:
    # execute initial proposals without negotiation
    # -------------------------------------------------

    (
        baseline_power,
        baseline_allocation,
        baseline_log,
    ) = baseline_coordination(
        power=initial_power,
        allocation=initial_allocation,
    )

    baseline_result = env.evaluate_action(
        baseline_power,
        baseline_allocation,
    )

    # -------------------------------------------------
    # Proposed:
    # conflict detection uses predicted action outcome
    # -------------------------------------------------

    (
        proposed_power,
        proposed_allocation,
        proposed_log,
    ) = proposed_coordination(
        power_message=power_message,
        resource_message=resource_message,
        interference=initial_predicted_interference,
        env=env,
    )

    proposed_result = env.evaluate_action(
        proposed_power,
        proposed_allocation,
    )

    # -------------------------------------------------
    # Logs
    # -------------------------------------------------

    print(
        "\n=== BASELINE COORDINATION LOG ==="
    )
    print(baseline_log)

    print(
        "\n=== NEGOTIATED COORDINATION LOG ==="
    )
    print(proposed_log)

    # -------------------------------------------------
    # Results
    # -------------------------------------------------

    print_result(
        "BASELINE RESULT",
        baseline_result,
    )

    print_result(
        "NEGOTIATED RESULT",
        proposed_result,
    )

    # -------------------------------------------------
    # Action comparison
    # -------------------------------------------------

    print(
        "\n=== ACTION COMPARISON ==="
    )

    print(
        "Baseline power:",
        baseline_power,
    )

    print(
        "Negotiated power:",
        proposed_power,
    )

    print(
        "Power changed:",
        baseline_power != proposed_power,
    )

    print(
        "Allocation changed:",
        baseline_allocation
        != proposed_allocation,
    )

    # -------------------------------------------------
    # Measured dataset reference
    # -------------------------------------------------

    print(
        "\n=== MEASURED DATASET REFERENCE ==="
    )

    total_measured_throughput = sum(
        user["measured_throughput"]
        for user in env.users.values()
    )

    total_requested_prbs = sum(
        user["requested_prbs"]
        for user in env.users.values()
    )

    total_granted_prbs = sum(
        user["granted_prbs"]
        for user in env.users.values()
    )

    print(
        "Measured total throughput:",
        total_measured_throughput,
    )

    print(
        "Measured requested PRBs:",
        total_requested_prbs,
    )

    print(
        "Measured granted PRBs:",
        total_granted_prbs,
    )


if __name__ == "__main__":
    main()