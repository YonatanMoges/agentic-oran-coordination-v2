# environment.py

import math
import random

from config import (
    BANDWIDTH_PER_RBG,
    BETA,
    INTERFERENCE_COEFF,
    NOISE,
    RBGS,
    TRANSMIT_POWER,
    BASE_USERS,
    SCENARIOS,
)


class ORANEnvironment:
    """
    Simplified O-RAN environment with scenario-based initialization,
    persistent users, channel quality, buffer demand, interference coupling,
    and KPI computation.

    Version 2.3:
    - Per-RBG signal, interference, SINR, throughput, and energy calculations.
    - Global power maps to explicit transmit-power values on every active RBG.
    - System interference (top-level ``interference`` field) is the average
      per-RBG experienced interference coupling term across active RBGs.
      Noise is excluded from this metric because it is a constant baseline.
    - Total energy is the sum of transmit power consumed on all active RBGs.
    """

    def __init__(self, scenario="normal"):
        if scenario not in SCENARIOS:
            raise ValueError(
                f"Unknown scenario: {scenario}. "
                f"Available scenarios: {sorted(SCENARIOS)}"
            )

        self.scenario = scenario
        self.scenario_config = dict(SCENARIOS[scenario])
        self.users = self.initialize_users()
        self.rbgs = self.initialize_rbgs()

    def transition_scenario(self, new_scenario):
        """
        Transition an existing persistent environment to a new scenario.

        The environment is not reset. Current UE state is preserved and
        rescaled according to the relative change between the old and new
        scenario parameters.

        This supports non-stationary experiments in which network
        conditions change during one continuous simulation.
        """

        if new_scenario not in SCENARIOS:
            raise ValueError(
                f"Unknown scenario: {new_scenario}. "
                f"Available scenarios: {sorted(SCENARIOS)}"
            )

        if new_scenario == self.scenario:
            return

        old_config = self.scenario_config
        new_config = dict(SCENARIOS[new_scenario])

        channel_ratio = (
            new_config["channel_multiplier"]
            / old_config["channel_multiplier"]
        )

        buffer_ratio = (
            new_config["buffer_multiplier"]
            / old_config["buffer_multiplier"]
        )

        arrival_ratio = (
            new_config["arrival_multiplier"]
            / old_config["arrival_multiplier"]
        )

        for user in self.users:
            current = self.users[user]

            current["channel_quality"] = max(
                1,
                round(
                    current["channel_quality"]
                    * channel_ratio
                ),
            )

            current["buffer"] = max(
                0,
                round(
                    current["buffer"]
                    * buffer_ratio,
                    2,
                ),
            )

            current["arrival_rate"] = max(
                0,
                round(
                    current["arrival_rate"]
                    * arrival_ratio,
                    2,
                ),
            )

        self.scenario = new_scenario
        self.scenario_config = new_config

    def _make_user(self, channel_quality, buffer, arrival_rate, previous_throughput=0.0):
        """Return the standard persistent per-UE state structure."""
        return {
            "channel_quality": channel_quality,
            "buffer": buffer,
            "arrival_rate": arrival_rate,
            "previous_throughput": previous_throughput,
        }

    def initialize_users(self):
        """Initialize all UEs from the shared base profile and scenario multipliers."""
        cfg = self.scenario_config
        users = {}

        for user, base in BASE_USERS.items():
            channel_quality = max(
                1,
                round(base["channel_quality"] * cfg["channel_multiplier"]),
            )
            buffer = max(
                0,
                round(base["buffer"] * cfg["buffer_multiplier"], 2),
            )
            arrival_rate = max(
                0,
                round(base["arrival_rate"] * cfg["arrival_multiplier"], 2),
            )

            users[user] = self._make_user(
                channel_quality=channel_quality,
                buffer=buffer,
                arrival_rate=arrival_rate,
            )

        return users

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

    def _is_rbg_active(self, user):
        """Version 2.3: an RBG is active when its allocated UE has queued data."""
        return self.users[user]["buffer"] > 0

    def update_network_state(self):
        """
        Advance channel quality and buffer demand for the next time step.
        Version 2.2: traffic arrivals are applied here, after apply_action().
        """
        channel_variation = self.scenario_config["channel_variation"]
        buffer_variation = self.scenario_config["buffer_variation"]

        for user in self.users:
            self.users[user]["channel_quality"] += random.randint(
                -channel_variation,
                channel_variation,
            )
            self.users[user]["channel_quality"] = max(
                1,
                self.users[user]["channel_quality"],
            )

            self.users[user]["buffer"] += random.randint(
                -buffer_variation,
                buffer_variation,
            )
            self.users[user]["buffer"] += self.users[user]["arrival_rate"]
            self.users[user]["buffer"] = max(
                0,
                round(self.users[user]["buffer"], 2),
            )

    def get_state(self):
        return {
            "scenario": self.scenario,
            "users": self.users,
            "rbgs": self.rbgs,
        }

    def power_to_value(self, power):
        """Version 2.3: map global power level to explicit transmit power."""
        if power not in TRANSMIT_POWER:
            raise ValueError(f"Unknown power level: {power}")
        return TRANSMIT_POWER[power]

    def _compute_per_rbg_metrics(self, allocation, transmit_power):
        """
        Version 2.3: compute physically consistent KPIs for each allocated RBG.

        Useful signal on an active RBG:
            transmit_power × allocated UE channel quality
        Interference coupling on each active RBG:
            INTERFERENCE_COEFF × total active transmit power
        Per-RBG throughput (uncapped):
            BANDWIDTH_PER_RBG × log2(1 + sinr)
        """
        active_items = [
            (rbg, user)
            for rbg, user in allocation.items()
            if self._is_rbg_active(user)
        ]
        total_active_power = transmit_power * len(active_items)
        per_rbg_metrics = {}

        for rbg, user in allocation.items():
            if not self._is_rbg_active(user):
                per_rbg_metrics[rbg] = {
                    "user": user,
                    "active": False,
                    "signal": 0.0,
                    "interference": 0.0,
                    "sinr": 0.0,
                    "throughput": 0.0,
                    "energy": 0.0,
                }
                continue

            channel_quality = self.users[user]["channel_quality"]
            signal = transmit_power * channel_quality
            interference = INTERFERENCE_COEFF * total_active_power
            sinr = signal / (NOISE + interference)
            throughput = BANDWIDTH_PER_RBG * math.log2(1 + sinr)
            energy = transmit_power

            per_rbg_metrics[rbg] = {
                "user": user,
                "active": True,
                "signal": round(signal, 2),
                "interference": round(interference, 2),
                "sinr": round(sinr, 2),
                "throughput": round(throughput, 2),
                "energy": round(energy, 2),
            }

        return per_rbg_metrics

    def _aggregate_user_metrics(self, allocation, per_rbg_metrics):
        """
        Version 2.3: sum uncapped per-RBG throughput by UE and cap by buffer.
        """
        raw_by_user = {user: 0.0 for user in self.users}
        sinr_values = {user: [] for user in self.users}
        rbg_counts = {user: 0 for user in self.users}
        active_rbg_counts = {user: 0 for user in self.users}

        for rbg, user in allocation.items():
            rbg_counts[user] += 1
            metrics = per_rbg_metrics[rbg]
            if metrics["active"]:
                active_rbg_counts[user] += 1
                raw_by_user[user] += metrics["throughput"]
                sinr_values[user].append(metrics["sinr"])

        per_user_metrics = {}
        for user in self.users:
            buffer = self.users[user]["buffer"]
            raw_throughput = round(raw_by_user[user], 2)
            served_throughput = round(min(buffer, raw_throughput), 2)
            avg_sinr = (
                round(sum(sinr_values[user]) / len(sinr_values[user]), 2)
                if sinr_values[user]
                else 0.0
            )

            # Queue-based delay proxy, measured in approximate simulation steps.
            # A minimum service rate of 1.0 keeps the value finite when a UE
            # receives no throughput during the current step.
            delay_proxy = round(buffer / max(served_throughput, 1.0), 4)

            per_user_metrics[user] = {
                "throughput": served_throughput,
                "raw_throughput": raw_throughput,
                "sinr": avg_sinr,
                "num_rbgs": rbg_counts[user],
                "active_rbgs": active_rbg_counts[user],
                "buffer": buffer,
                "channel_quality": self.users[user]["channel_quality"],
                "delay": delay_proxy,
            }

        return per_user_metrics

    def evaluate_action(self, power, allocation):
        """
        Compute system, per-RBG, and per-UE KPIs for a candidate action.
        Does not mutate users, buffers, channel quality, or random state.
        """
        self.validate_allocation(allocation)

        transmit_power = self.power_to_value(power)
        per_rbg_metrics = self._compute_per_rbg_metrics(allocation, transmit_power)
        per_user_metrics = self._aggregate_user_metrics(allocation, per_rbg_metrics)

        total_throughput = round(
            sum(metrics["throughput"] for metrics in per_user_metrics.values()),
            2,
        )

        active_interferences = [
            metrics["interference"]
            for metrics in per_rbg_metrics.values()
            if metrics["active"]
        ]
        system_interference = (
            round(sum(active_interferences) / len(active_interferences), 2)
            if active_interferences
            else 0.0
        )

        total_energy = round(
            sum(metrics["energy"] for metrics in per_rbg_metrics.values()),
            2,
        )

        active_sinrs = [
            metrics["sinr"]
            for metrics in per_rbg_metrics.values()
            if metrics["active"]
        ]
        system_sinr = (
            round(sum(active_sinrs) / len(active_sinrs), 2)
            if active_sinrs
            else 0.0
        )

        reward = round(total_throughput - BETA * total_energy, 2)

        user_throughputs = [
            metrics["throughput"]
            for metrics in per_user_metrics.values()
        ]
        squared_throughput_sum = sum(
            throughput ** 2 for throughput in user_throughputs
        )

        # Jain's fairness index. When no UE receives service, fairness is set
        # to 0.0 because the usual formula is undefined for an all-zero vector.
        fairness = (
            round(
                (sum(user_throughputs) ** 2)
                / (len(user_throughputs) * squared_throughput_sum),
                4,
            )
            if squared_throughput_sum > 0
            else 0.0
        )

        average_delay = round(
            sum(
                metrics["delay"]
                for metrics in per_user_metrics.values()
            )
            / len(per_user_metrics),
            4,
        )

        primary_user = max(
            self.users,
            key=lambda user: (self.users[user]["buffer"], user),
        )

        return {
            "throughput": total_throughput,
            "interference": system_interference,
            "energy": total_energy,
            "reward": reward,
            "avg_delay": average_delay,
            "fairness": fairness,
            "sinr": system_sinr,
            "allocation": dict(allocation),
            "per_rbg_metrics": per_rbg_metrics,
            "per_user_metrics": per_user_metrics,
            "buffer": self.users[primary_user]["buffer"],
            "channel_quality": self.users[primary_user]["channel_quality"],
            "scenario": self.scenario,
        }

    def apply_action(self, power, allocation, result):
        """
        Apply the selected action once to the environment state.
        Version 2.2: subtract served throughput from each UE's buffer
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
