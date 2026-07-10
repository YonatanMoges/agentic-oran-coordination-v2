# main.py

import sys
from datetime import datetime

from agents import PowerAgent, ResourceAgent
from environment import ORANEnvironment
from coordination import baseline_coordination, proposed_coordination
from metrics import log_metrics, summarize_results


class Tee:
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        self.log.close()


def build_agent_state(previous_result, env):
    state = previous_result.copy()
    env_state = env.get_state()
    state["users"] = env_state["users"]
    # Version 2.1 scaffolding: expose RBG list to agents without changing interfaces.
    state["rbgs"] = env_state["rbgs"]
    return state


def run_mode(mode="baseline", steps=5, scenario="normal"):
    print(f"Scenario: {scenario}")
    env = ORANEnvironment(scenario=scenario)

    power_agent = PowerAgent()
    resource_agent = ResourceAgent()

    results = []
    coordination_logs = []

    previous_result = {
        "throughput": 10,
        "interference": 3,
        "energy": 3,
        "reward": 8.5,
        "buffer": 40,
        "channel_quality": 10
    }

    for step in range(1, steps + 1):
        print("\n----------------------------")

        state = build_agent_state(previous_result, env)

        power_message = power_agent.propose_action(state)
        resource_message = resource_agent.propose_action(state)

        print("Current User State:", state["users"])
        print("Power Agent Message:", power_message)
        print("Resource Agent Message:", resource_message)

        power = power_message["proposal"]
        user = resource_message["proposal"]

        initial_result = env.evaluate_action(power, user)

        if mode == "baseline":
            power, user, coordination_log = baseline_coordination(power, user)

        elif mode == "proposed":
            power, user, coordination_log = proposed_coordination(
                power_message,
                resource_message,
                initial_result["interference"],
                env
            )

        else:
            raise ValueError("Mode must be 'baseline' or 'proposed'")

        coordination_log["step"] = step
        coordination_logs.append(coordination_log)

        final_result = env.step(power, user)
        results.append(final_result)

        log_metrics(step, final_result, mode.capitalize(), coordination_log)

        previous_result = final_result

    summarize_results(results, mode.capitalize(), coordination_logs)

    return results, coordination_logs


if __name__ == "__main__":
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"experiment_log_{timestamp}.txt"

    tee = Tee(log_filename)
    sys.stdout = tee

    try:
        print(f"Experiment log file: {log_filename}")

        print("\n===== Running Baseline =====")
        run_mode(mode="baseline", steps=5)

        print("\n===== Running Proposed =====")
        run_mode(mode="proposed", steps=5)

    finally:
        sys.stdout = tee.terminal
        tee.close()
        print(f"\nSaved experiment output to: {log_filename}")