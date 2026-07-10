# environment.py

import copy
import random
from config import BETA, RBGS, USERS


class ORANEnvironment:
    """
    Simplified O-RAN environment with scenario-based initialization,
    persistent users, channel quality, buffer demand, interference coupling,
    and KPI computation.

    Version 2.1 scaffolding:
    - Three persistent UEs (UE1, UE2, UE3) with extended per-UE state.
    - Four RBG identifiers (RBG1–RBG4) tracked for future allocation logic.

    Version 2.2:
    - Explicit RBG allocation dictionaries map each RBG to a UE.
    - Per-UE throughput scales with allocated RBG count using the simplified KPI model.
    - System-level KPIs aggregate served traffic across allocated UEs.
    """

    def __init__(self, scenario="normal"):
        self.scenario = scenario
        self.users = self.initialize_users(scenario)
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

    def validate_allocation(self, allocation):
        """
        Version 2.2: ensure all RBGs are assigned and only known UEs are used.
        """
        if not isinstance(allocation, dict):
            raise ValueError("Allocation must be a dictionary mapping RBGs to UEs.")

        if set(allocation.keys()) != set(self.rbgs):
            raise ValueError(
                f"Allocation must include exactly these RBGs: {self.rbgs}. "
                f"Received: {sorted(allocation.keys())}"
            )

        for rbg, user in allocation.items():
            if rbg not in self.rbgs:
                raise ValueError(f"Unknown RBG in allocation: {rbg}")
            if user not in self.users:
                raise ValueError(f"Unknown UE in allocation: {user}")

    def _count_rbgs_per_user(self, allocation):
        """Version 2.2: count how many RBGs each UE receives."""
        counts = {user: 0 for user in self.users}
        for user in allocation.values():
            counts[user] += 1
        return counts

    def update_network_state(self):
        """
        Advance channel quality and buffer demand for the next time step.
        Version 2.2: traffic arrivals are applied here, after apply_action().
        """
        for user in self.users:
            self.users[user]["channel_quality"] += random.randint(-2, 2)
            self.users[user]["channel_quality"] = max(
                1,
                self.users[user]["channel_quality"]
            )

            self.users[user]["buffer"] += random.randint(-10, 10)
            self.users[user]["buffer"] += self.users[user]["arrival_rate"]
            self.users[user]["buffer"] = max(
                0,
                self.users[user]["buffer"]
            )

    def get_state(self):
        return {
            "scenario": self.scenario,
            "users": self.users,
            "rbgs": self.rbgs,
        }

    def power_to_value(self, power):
        power_map = {
            "low": 1,
            "medium": 2,
            "high": 3
        }
        return power_map[power]

    def _compute_ue_metrics(self, user, num_rbgs, power_value):
        """
        Version 2.2: simplified per-UE KPIs scaled by allocated RBG count.
        Per-RBG power levels and detailed interference coupling are not yet modeled.
        """
        if num_rbgs == 0:
            return {
                "throughput": 0.0,
                "sinr": 0.0,
                "num_rbgs": 0,
                "buffer": self.users[user]["buffer"],
                "channel_quality": self.users[user]["channel_quality"],
            }

        channel_quality = self.users[user]["channel_quality"]
        buffer = self.users[user]["buffer"]

        interference = power_value ** 2
        sinr = (channel_quality * power_value) / (1 + 0.5 * interference)
        throughput = min(buffer, sinr * 2 * num_rbgs)

        return {
            "throughput": round(throughput, 2),
            "sinr": round(sinr, 2),
            "num_rbgs": num_rbgs,
            "buffer": buffer,
            "channel_quality": channel_quality,
        }

    def evaluate_action(self, power, allocation):
        """
        Compute system and per-UE KPIs for a candidate action using the current state.
        Does not mutate users, buffers, channel quality, or random state.

        Version 2.2: allocation is a dict mapping each RBG to a UE.
        """
        self.validate_allocation(allocation)

        power_value = self.power_to_value(power)
        rbg_counts = self._count_rbgs_per_user(allocation)

        per_user_metrics = {}
        for user in self.users:
            per_user_metrics[user] = self._compute_ue_metrics(
                user,
                rbg_counts[user],
                power_value,
            )

        total_throughput = sum(
            metrics["throughput"] for metrics in per_user_metrics.values()
        )

        interference = power_value ** 2
        energy = power_value ** 2
        reward = total_throughput - BETA * energy

        active_sinrs = [
            metrics["sinr"]
            for metrics in per_user_metrics.values()
            if metrics["num_rbgs"] > 0
        ]
        system_sinr = (
            round(sum(active_sinrs) / len(active_sinrs), 2)
            if active_sinrs
            else 0.0
        )

        primary_user = max(
            self.users,
            key=lambda user: (self.users[user]["buffer"], user),
        )

        return {
            "throughput": round(total_throughput, 2),
            "interference": round(interference, 2),
            "energy": round(energy, 2),
            "reward": round(reward, 2),
            "sinr": system_sinr,
            "allocation": dict(allocation),
            "per_user_metrics": per_user_metrics,
            "buffer": self.users[primary_user]["buffer"],
            "channel_quality": self.users[primary_user]["channel_quality"],
            "scenario": self.scenario,
        }

    def apply_action(self, power, allocation, result):
        """
        Apply the selected action once to the environment state.
        Version 2.2: subtract served throughput from each allocated UE's buffer
        and record previous_throughput before arrivals are added.
        """
        self.validate_allocation(allocation)

        for user, metrics in result["per_user_metrics"].items():
            served = metrics["throughput"]
            self.users[user]["previous_throughput"] = served
            self.users[user]["buffer"] = max(
                0,
                round(self.users[user]["buffer"] - served, 2),
            )

    def step(self, power, allocation):
        """
        Evaluate the selected action, apply it once, then advance state
        for the next time step.
        """
        result = self.evaluate_action(power, allocation)
        self.apply_action(power, allocation, result)
        self.update_network_state()
        return result
