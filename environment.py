# environment.py
#
# V2: literature-backed multi-cell radio environment.
#
# Core model:
#   SINR_i = (P_serving * h_i,serving) /
#            (noise + sum(P_other * h_i,other))
#
#   Throughput_i = (# allocated RBGs) * bandwidth_per_rbg *
#                  log2(1 + SINR_i)
#
# The structure follows standard multi-cell wireless modeling and the
# power-control + resource-allocation interaction used in O-RAN conflict work.
#
# IMPORTANT:
# - This first V2 implementation uses normalized linear power/channel units so
#   we can verify the mathematics by hand.
# - It removes the old INTERFERENCE_COEFF and INTERFERENCE_THRESHOLD logic.
# - Conflict detection will be implemented later in coordination.py.
# - The public evaluate_action(...) interface is kept flexible so later code
#   can migrate gradually.

import math
import random

from config import (
    BETA,
    RBGS,
    SCENARIOS,
    TRANSMIT_POWER,
)


# ---------------------------------------------------------------------------
# V2 topology
# ---------------------------------------------------------------------------

BASE_STATIONS = ["BS1", "BS2"]

# Two users per base station.
SERVING_BS = {
    "UE1": "BS1",
    "UE2": "BS1",
    "UE3": "BS2",
    "UE4": "BS2",
}

# Normalized channel gains.
#
# A user's own base station has the strongest gain.
# The neighboring base station reaches that user more weakly and therefore
# acts as interference.
#
# UE1 and UE3 are intentionally symmetric so the hand-worked example gives:
#   P_BS1 = 2, P_BS2 = 2 -> SINR = 4
CHANNEL_GAINS = {
    "UE1": {"BS1": 1.00, "BS2": 0.20},
    "UE2": {"BS1": 0.90, "BS2": 0.25},
    "UE3": {"BS1": 0.20, "BS2": 1.00},
    "UE4": {"BS1": 0.25, "BS2": 0.90},
}

# Small normalized noise term used for the first hand-verifiable model.
NOISE_POWER = 0.10

# Keep this at 1.0 initially so throughput is in "normalized throughput units"
# and the hand calculation is easy to verify.
#
# Later, after the mechanism is validated, this can be replaced by a
# literature-backed physical RBG bandwidth.
BANDWIDTH_PER_RBG_V2 = 1.0

# Persistent traffic state used only to let the existing agents/environment
# structure continue working while V2 is developed.
BASE_USERS_V2 = {
    "UE1": {"buffer": 40.0, "arrival_rate": 5.0},
    "UE2": {"buffer": 30.0, "arrival_rate": 4.0},
    "UE3": {"buffer": 40.0, "arrival_rate": 5.0},
    "UE4": {"buffer": 30.0, "arrival_rate": 4.0},
}


class ORANEnvironment:
    """
    V2 multi-cell O-RAN environment.

    Main change from V1:
    --------------------
    Interference is no longer:
        INTERFERENCE_COEFF * total_active_power

    Instead, each UE receives:
      1. wanted signal from its serving base station;
      2. interference from the other base station(s);
      3. background noise.

    Resource allocation and power therefore meet naturally in throughput:

        SINR_i =
            wanted_received_power /
            (noise + received_interference_power)

        throughput_i =
            allocated_RBGs * bandwidth_per_RBG * log2(1 + SINR_i)

    This lets PowerAgent and ResourceAgent affect the same KPI through
    different control parameters.
    """

    def __init__(
        self,
        scenario="normal",
        num_bs=2,
        ues_per_bs=2,
    ):
        if scenario not in SCENARIOS:
            raise ValueError(
                f"Unknown scenario: {scenario}. "
                f"Available scenarios: {sorted(SCENARIOS)}"
            )

        self.scenario = scenario
        self.scenario_config = dict(SCENARIOS[scenario])

        self.num_bs = num_bs
        self.ues_per_bs = ues_per_bs
        self.num_users = num_bs * ues_per_bs

        if num_bs < 2:
            raise ValueError("num_bs must be at least 2.")

        if ues_per_bs < 1:
            raise ValueError("ues_per_bs must be at least 1.")

        # --------------------------------------------------------------
        # Preserve the original validated 2-BS / 4-UE topology exactly.
        # --------------------------------------------------------------
        if num_bs == 2 and ues_per_bs == 2:

            self.base_stations = list(BASE_STATIONS)
            self.serving_bs = dict(SERVING_BS)
            self.rbgs = list(RBGS)

            self.base_users = {
                ue: dict(values)
                for ue, values in BASE_USERS_V2.items()
            }

            self.channel_gains = {
                ue: dict(gains)
                for ue, gains in CHANNEL_GAINS.items()
            }

        # --------------------------------------------------------------
        # Generalized topology used by Stage 2C scalability experiments.
        # Two UEs are added with every additional BS, and the RBG budget
        # scales with the number of UEs.
        # --------------------------------------------------------------
        else:

            self.base_stations = [
                f"BS{i}"
                for i in range(1, num_bs + 1)
            ]

            self.serving_bs = {}
            self.base_users = {}
            self.channel_gains = {}

            ue_index = 1

            for bs_index, bs in enumerate(
                self.base_stations,
                start=1,
            ):
                for local_index in range(ues_per_bs):

                    ue = f"UE{ue_index}"

                    self.serving_bs[ue] = bs

                    # Alternate the two validated UE profiles.
                    if local_index % 2 == 0:
                        direct_gain = 1.00
                        cross_gain = 0.20
                        buffer = 40.0
                        arrival_rate = 5.0
                    else:
                        direct_gain = 0.90
                        cross_gain = 0.25
                        buffer = 30.0
                        arrival_rate = 4.0

                    self.base_users[ue] = {
                        "buffer": buffer,
                        "arrival_rate": arrival_rate,
                    }

                    self.channel_gains[ue] = {}

                    for other_bs in self.base_stations:

                        if other_bs == bs:
                            gain = direct_gain
                        else:
                            gain = cross_gain

                        self.channel_gains[ue][other_bs] = gain

                    ue_index += 1

            self.rbgs = [
                f"RBG{i}"
                for i in range(1, self.num_users + 1)
            ]

        self.users = self.initialize_users()

        self.noise_power = NOISE_POWER
        self.bandwidth_per_rbg = BANDWIDTH_PER_RBG_V2

    # ------------------------------------------------------------------
    # State initialization / progression
    # ------------------------------------------------------------------

    def initialize_users(self):
        cfg = self.scenario_config
        users = {}

        for ue, base in self.base_users.items():
            users[ue] = {
                "buffer": max(
                    0.0,
                    round(base["buffer"] * cfg["buffer_multiplier"], 2),
                ),
                "arrival_rate": max(
                    0.0,
                    round(base["arrival_rate"] * cfg["arrival_multiplier"], 2),
                ),
                "previous_throughput": 0.0,

                # Retained for compatibility with agent-facing state.
                # In V2, physical radio quality is represented by
                # self.channel_gains rather than this scalar.
                "channel_quality": 10.0,
            }

        return users

    def transition_scenario(self, new_scenario):
        if new_scenario not in SCENARIOS:
            raise ValueError(
                f"Unknown scenario: {new_scenario}. "
                f"Available scenarios: {sorted(SCENARIOS)}"
            )

        if new_scenario == self.scenario:
            return

        old_cfg = self.scenario_config
        new_cfg = dict(SCENARIOS[new_scenario])

        buffer_ratio = (
            new_cfg["buffer_multiplier"]
            / old_cfg["buffer_multiplier"]
        )
        arrival_ratio = (
            new_cfg["arrival_multiplier"]
            / old_cfg["arrival_multiplier"]
        )

        for ue in self.users:
            self.users[ue]["buffer"] = max(
                0.0,
                round(self.users[ue]["buffer"] * buffer_ratio, 2),
            )
            self.users[ue]["arrival_rate"] = max(
                0.0,
                round(self.users[ue]["arrival_rate"] * arrival_ratio, 2),
            )

        # Scenario channel multiplier now scales channel gains rather than
        # the old abstract channel_quality scalar.
        channel_ratio = (
            new_cfg["channel_multiplier"]
            / old_cfg["channel_multiplier"]
        )

        for ue in self.channel_gains:
            for bs in self.channel_gains[ue]:
                self.channel_gains[ue][bs] = max(
                    1e-9,
                    self.channel_gains[ue][bs] * channel_ratio,
                )

        self.scenario = new_scenario
        self.scenario_config = new_cfg

    def update_network_state(self):
        """
        Advance traffic demand.

        For this first V2 radio-model validation, channel gains are kept fixed.
        We want to verify the power/resource interaction before adding channel
        mobility or fading.
        """
        buffer_variation = self.scenario_config["buffer_variation"]

        for ue in self.users:
            self.users[ue]["buffer"] += random.randint(
                -buffer_variation,
                buffer_variation,
            )
            self.users[ue]["buffer"] += self.users[ue]["arrival_rate"]
            self.users[ue]["buffer"] = max(
                0.0,
                round(self.users[ue]["buffer"], 2),
            )

    def get_state(self):
        return {
            "scenario": self.scenario,
            "users": self.users,
            "rbgs": self.rbgs,
            "base_stations": self.base_stations,
            "serving_bs": self.serving_bs,
            "channel_gains": self.channel_gains,
        }

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------

    def validate_allocation(self, allocation):
        """
        Allocation remains a dictionary:
            RBG -> UE

        Example:
            {
                "RBG1": "UE1",
                "RBG2": "UE1",
                "RBG3": "UE3",
                "RBG4": "UE3",
            }
        """
        if not isinstance(allocation, dict):
            raise ValueError(
                "Allocation must be a dictionary mapping RBGs to UEs."
            )

        if set(allocation.keys()) != set(self.rbgs):
            raise ValueError(
                f"Allocation must include exactly these RBGs: {self.rbgs}. "
                f"Received: {sorted(allocation.keys())}"
            )

        for rbg, ue in allocation.items():
            if ue not in self.users:
                raise ValueError(
                    f"Unknown UE '{ue}' in allocation for {rbg}."
                )

    def _power_level_to_linear_value(self, value):
        """
        Accept either:
        - old labels: "low", "medium", "high"
        - direct numeric normalized power values: 1.0, 2.0, 3.0, ...

        This makes V2 easier to test while keeping some compatibility with
        the previous codebase.
        """
        if isinstance(value, str):
            if value not in TRANSMIT_POWER:
                raise ValueError(f"Unknown power level: {value}")
            return float(TRANSMIT_POWER[value])

        value = float(value)
        if value <= 0:
            raise ValueError("Transmit power must be greater than zero.")
        return value

    def normalize_power_action(self, power):
        """
        Convert a power action into:
            {"BS1": numeric_power, "BS2": numeric_power}

        Supported inputs:

        1. Old single action:
            "medium"

           applies the same power to both BSs.

        2. New per-BS action:
            {"BS1": 2.0, "BS2": 3.0}

        3. New per-BS labels:
            {"BS1": "medium", "BS2": "high"}
        """
        if isinstance(power, dict):
            if set(power.keys()) != set(self.base_stations):
                raise ValueError(
                    "Per-BS power action must contain exactly "
                    f"{self.base_stations}. Received: {sorted(power.keys())}"
                )

            return {
                bs: self._power_level_to_linear_value(power[bs])
                for bs in self.base_stations
            }

        shared = self._power_level_to_linear_value(power)
        return {
            bs: shared
            for bs in self.base_stations
        }

    def _rbg_counts(self, allocation):
        counts = {
            ue: 0
            for ue in self.users
        }

        for ue in allocation.values():
            counts[ue] += 1

        return counts

    # ------------------------------------------------------------------
    # V2 physical model
    # ------------------------------------------------------------------

    def _compute_ue_radio_metrics(
        self,
        ue,
        power_by_bs,
        num_rbgs,
    ):
        """
        Compute one UE's radio metrics.

        SINR_i =
            P_serving * h_i,serving
            -----------------------------------------
            noise + sum(P_other * h_i,other)

        Throughput_i =
            num_RBGs * bandwidth_per_RBG * log2(1 + SINR_i)

        The first V2 version uses normalized linear power/channel units.
        """
        serving = self.serving_bs[ue]

        wanted_signal = (
            power_by_bs[serving]
            * self.channel_gains[ue][serving]
        )

        interference_terms = {}

        for bs in self.base_stations:
            if bs == serving:
                continue

            interference_terms[bs] = (
                power_by_bs[bs]
                * self.channel_gains[ue][bs]
            )

        total_interference = sum(
            interference_terms.values()
        )

        sinr = wanted_signal / (
            self.noise_power
            + total_interference
        )

        raw_throughput = (
            num_rbgs
            * self.bandwidth_per_rbg
            * math.log2(1.0 + sinr)
        )

        # Keep the existing queue interpretation:
        # the environment cannot serve more data than is waiting.
        buffer = self.users[ue]["buffer"]
        served_throughput = min(
            buffer,
            raw_throughput,
        )

        delay_proxy = (
            buffer / max(served_throughput, 1.0)
        )

        return {
            "serving_bs": serving,
            "num_rbgs": num_rbgs,
            "wanted_signal": wanted_signal,
            "interference": total_interference,
            "interference_terms": interference_terms,
            "noise": self.noise_power,
            "sinr": sinr,
            "raw_throughput": raw_throughput,
            "throughput": served_throughput,
            "buffer": buffer,
            "delay": delay_proxy,
        }

    def evaluate_action(self, power, allocation):
        """
        Evaluate a candidate joint power/resource action without mutating state.

        This is the key function the future coordinator will use to compare:
        - original configuration,
        - PowerAgent proposal only,
        - ResourceAgent proposal only,
        - both proposals together.
        """
        self.validate_allocation(allocation)

        power_by_bs = self.normalize_power_action(power)
        rbg_counts = self._rbg_counts(allocation)

        per_user_metrics = {}

        for ue in self.users:
            per_user_metrics[ue] = (
                self._compute_ue_radio_metrics(
                    ue=ue,
                    power_by_bs=power_by_bs,
                    num_rbgs=rbg_counts[ue],
                )
            )

        total_throughput = sum(
            metrics["throughput"]
            for metrics in per_user_metrics.values()
        )

        # V2 energy model:
        # total transmit power across the base stations.
        #
        # This replaces the old "power per active RBG" accounting.
        total_energy = sum(
            power_by_bs.values()
        )

        # Retained as a descriptive KPI only.
        # It is NOT used as a conflict threshold anymore.
        active_ues = [
            ue
            for ue, metrics in per_user_metrics.items()
            if metrics["num_rbgs"] > 0
        ]

        average_interference = (
            sum(
                per_user_metrics[ue]["interference"]
                for ue in active_ues
            )
            / len(active_ues)
            if active_ues
            else 0.0
        )

        average_sinr = (
            sum(
                per_user_metrics[ue]["sinr"]
                for ue in active_ues
            )
            / len(active_ues)
            if active_ues
            else 0.0
        )

        user_throughputs = [
            metrics["throughput"]
            for metrics in per_user_metrics.values()
        ]

        squared_sum = sum(
            value ** 2
            for value in user_throughputs
        )

        fairness = (
            (sum(user_throughputs) ** 2)
            / (
                len(user_throughputs)
                * squared_sum
            )
            if squared_sum > 0
            else 0.0
        )

        average_delay = (
            sum(
                metrics["delay"]
                for metrics in per_user_metrics.values()
            )
            / len(per_user_metrics)
        )

        # Keep reward only for backward compatibility.
        # The new coordinator will later use normalized utility instead.
        reward = (
            total_throughput
            - BETA * total_energy
        )

        primary_user = max(
            self.users,
            key=lambda ue: (
                self.users[ue]["buffer"],
                ue,
            ),
        )

        return {
            "throughput": round(total_throughput, 4),
            "interference": round(average_interference, 4),
            "energy": round(total_energy, 4),
            "reward": round(reward, 4),
            "avg_delay": round(average_delay, 4),
            "fairness": round(fairness, 4),
            "sinr": round(average_sinr, 4),

            "power_by_bs": {
                bs: round(value, 4)
                for bs, value in power_by_bs.items()
            },

            "allocation": dict(allocation),

            "per_user_metrics": {
                ue: {
                    key: (
                        round(value, 4)
                        if isinstance(value, float)
                        else value
                    )
                    for key, value in metrics.items()
                }
                for ue, metrics in per_user_metrics.items()
            },

            "buffer": self.users[primary_user]["buffer"],
            "channel_quality": self.users[primary_user][
                "channel_quality"
            ],
            "scenario": self.scenario,
        }

    # ------------------------------------------------------------------
    # State mutation
    # ------------------------------------------------------------------

    def apply_action(self, power, allocation, result):
        self.validate_allocation(allocation)

        for ue, metrics in result["per_user_metrics"].items():
            served = metrics["throughput"]

            self.users[ue]["previous_throughput"] = served

            self.users[ue]["buffer"] = max(
                0.0,
                round(
                    self.users[ue]["buffer"] - served,
                    2,
                ),
            )

    def step(self, power, allocation):
        result = self.evaluate_action(
            power,
            allocation,
        )

        self.apply_action(
            power,
            allocation,
            result,
        )

        self.update_network_state()

        return result
