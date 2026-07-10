# environment.py

import random
from config import BETA


class ORANEnvironment:
    """
    Simplified O-RAN environment with scenario-based initialization,
    persistent users, channel quality, buffer demand, interference coupling,
    and KPI computation.
    """

    def __init__(self, scenario="normal"):
        self.scenario = scenario
        self.users = self.initialize_users(scenario)

    def initialize_users(self, scenario):
        if scenario == "normal":
            return {
                "UE1": {"channel_quality": 18, "buffer": 40},
                "UE2": {"channel_quality": 10, "buffer": 70}
            }

        elif scenario == "good_channel":
            return {
                "UE1": {"channel_quality": 25, "buffer": 40},
                "UE2": {"channel_quality": 22, "buffer": 60}
            }

        elif scenario == "poor_channel":
            return {
                "UE1": {"channel_quality": 8, "buffer": 50},
                "UE2": {"channel_quality": 6, "buffer": 80}
            }

        elif scenario == "high_traffic":
            return {
                "UE1": {"channel_quality": 18, "buffer": 90},
                "UE2": {"channel_quality": 10, "buffer": 110}
            }

        elif scenario == "congested":
            return {
                "UE1": {"channel_quality": 12, "buffer": 100},
                "UE2": {"channel_quality": 9, "buffer": 120}
            }

        else:
            raise ValueError(f"Unknown scenario: {scenario}")

    def update_network_state(self):
        """
        Simulate small changes in channel quality and buffer demand.
        """
        for user in self.users:
            self.users[user]["channel_quality"] += random.randint(-2, 2)
            self.users[user]["channel_quality"] = max(
                1,
                self.users[user]["channel_quality"]
            )

            self.users[user]["buffer"] += random.randint(-10, 10)
            self.users[user]["buffer"] = max(
                0,
                self.users[user]["buffer"]
            )

    def get_state(self):
        return {
            "scenario": self.scenario,
            "users": self.users
        }

    def power_to_value(self, power):
        power_map = {
            "low": 1,
            "medium": 2,
            "high": 3
        }
        return power_map[power]

    def evaluate_action(self, power, user):
        """
        Compute KPIs for a candidate action using the current state.
        Does not mutate users, buffers, channel quality, or random state.
        """
        power_value = self.power_to_value(power)
        selected_user = self.users[user]

        channel_quality = selected_user["channel_quality"]
        buffer = selected_user["buffer"]

        interference = power_value ** 2
        energy = power_value ** 2

        sinr = (channel_quality * power_value) / (1 + 0.5 * interference)

        throughput = min(buffer, sinr * 2)

        reward = throughput - BETA * energy

        return {
            "throughput": round(throughput, 2),
            "interference": round(interference, 2),
            "energy": round(energy, 2),
            "reward": round(reward, 2),
            "sinr": round(sinr, 2),
            "selected_user": user,
            "buffer": buffer,
            "channel_quality": channel_quality,
            "scenario": self.scenario
        }

    def apply_action(self, power, user, result):
        """
        Apply the selected action once to the environment state.
        In this simplified model, action effects are reflected in KPIs only.
        """
        pass

    def step(self, power, user):
        """
        Evaluate the selected action, apply it once, then advance state
        for the next time step.
        """
        result = self.evaluate_action(power, user)
        self.apply_action(power, user, result)
        self.update_network_state()
        return result