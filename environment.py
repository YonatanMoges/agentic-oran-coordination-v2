# environment.py

import random
from config import BETA, RBGS


class ORANEnvironment:
    """
    Simplified O-RAN environment with scenario-based initialization,
    persistent users, channel quality, buffer demand, interference coupling,
    and KPI computation.

    Version 2.1 scaffolding:
    - Three persistent UEs (UE1, UE2, UE3) with extended per-UE state.
    - Four RBG identifiers (RBG1–RBG4) tracked for future allocation logic.
    - Per-RBG SINR, interference, and power allocation are not yet implemented.
    """

    def __init__(self, scenario="normal"):
        self.scenario = scenario
        self.users = self.initialize_users(scenario)
        # Version 2.1 scaffolding: RBG list is tracked but not yet used in KPI math.
        self.rbgs = self.initialize_rbgs()

    def _make_user(self, channel_quality, buffer, arrival_rate, previous_throughput=0.0):
        """Version 2.1 scaffolding: standard per-UE state template."""
        return {
            "channel_quality": channel_quality,
            "buffer": buffer,
            "arrival_rate": arrival_rate,
            "previous_throughput": previous_throughput,
        }

    def initialize_users(self, scenario):
        if scenario == "normal":
            return {
                "UE1": self._make_user(channel_quality=18, buffer=40, arrival_rate=5),
                "UE2": self._make_user(channel_quality=10, buffer=70, arrival_rate=8),
                "UE3": self._make_user(channel_quality=14, buffer=55, arrival_rate=6),
            }

        elif scenario == "good_channel":
            return {
                "UE1": self._make_user(channel_quality=25, buffer=40, arrival_rate=5),
                "UE2": self._make_user(channel_quality=22, buffer=60, arrival_rate=7),
                "UE3": self._make_user(channel_quality=23, buffer=50, arrival_rate=6),
            }

        elif scenario == "poor_channel":
            return {
                "UE1": self._make_user(channel_quality=8, buffer=50, arrival_rate=6),
                "UE2": self._make_user(channel_quality=6, buffer=80, arrival_rate=9),
                "UE3": self._make_user(channel_quality=7, buffer=65, arrival_rate=7),
            }

        elif scenario == "high_traffic":
            return {
                "UE1": self._make_user(channel_quality=18, buffer=90, arrival_rate=12),
                "UE2": self._make_user(channel_quality=10, buffer=110, arrival_rate=14),
                "UE3": self._make_user(channel_quality=14, buffer=100, arrival_rate=13),
            }

        elif scenario == "congested":
            return {
                "UE1": self._make_user(channel_quality=12, buffer=100, arrival_rate=15),
                "UE2": self._make_user(channel_quality=9, buffer=120, arrival_rate=16),
                "UE3": self._make_user(channel_quality=10, buffer=110, arrival_rate=15),
            }

        else:
            raise ValueError(f"Unknown scenario: {scenario}")

    def initialize_rbgs(self):
        """Version 2.1 scaffolding: return the four RBG identifiers."""
        return list(RBGS)

    def update_network_state(self):
        """
        Simulate small changes in channel quality and buffer demand.
        Version 2.1 scaffolding: buffer also grows by each UE's arrival_rate.
        """
        for user in self.users:
            self.users[user]["channel_quality"] += random.randint(-2, 2)
            self.users[user]["channel_quality"] = max(
                1,
                self.users[user]["channel_quality"]
            )

            self.users[user]["buffer"] += random.randint(-10, 10)
            # Version 2.1 scaffolding: persistent traffic arrivals per UE.
            self.users[user]["buffer"] += self.users[user]["arrival_rate"]
            self.users[user]["buffer"] = max(
                0,
                self.users[user]["buffer"]
            )

    def get_state(self):
        return {
            "scenario": self.scenario,
            "users": self.users,
            # Version 2.1 scaffolding: expose RBG list for future allocation agents.
            "rbgs": self.rbgs,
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

        Version 2.1 note: KPI math remains UE-level; RBG allocation is not yet applied.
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
        Version 2.1 scaffolding: record served throughput on the selected UE.
        """
        self.users[user]["previous_throughput"] = result["throughput"]

    def step(self, power, user):
        """
        Evaluate the selected action, apply it once, then advance state
        for the next time step.
        """
        result = self.evaluate_action(power, user)
        self.apply_action(power, user, result)
        self.update_network_state()
        return result
