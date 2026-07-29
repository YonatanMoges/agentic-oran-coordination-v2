# config.py

POWER_LEVELS = ["low", "medium", "high"]
# Version 2.1 scaffolding: three persistent UEs for resource selection.
USERS = ["UE1", "UE2", "UE3"]
# Version 2.1 scaffolding: four RBG identifiers.
RBGS = ["RBG1", "RBG2", "RBG3", "RBG4"]

INTERFERENCE_THRESHOLD = 4
BETA = 0.5

# Version 2.3: explicit numeric transmit-power values (same units across RBGs).
TRANSMIT_POWER = {
    "low": 1.0,
    "medium": 2.0,
    "high": 3.0,
}

# Version 2.3: physical-layer constants for per-RBG KPI calculations.
NOISE = 1.0
INTERFERENCE_COEFF = 0.5
BANDWIDTH_PER_RBG = 2.0

# Utility weights for proposed coordination
THROUGHPUT_WEIGHT = 1.0
INTERFERENCE_WEIGHT = 1.0
ENERGY_WEIGHT = 0.8

# Version 2.4: controlled scenario parameters.
# All scenarios reuse the same environment logic and alter only initial
# conditions and state-transition parameters.



# Version 2.6: optional QoS-aware utility terms.
# Defaults preserve the original utility formulation.
DELAY_WEIGHT = 0.0
FAIRNESS_WEIGHT = 0.0

BASE_USERS = {
    "UE1": {"channel_quality": 18, "buffer": 40, "arrival_rate": 5},
    "UE2": {"channel_quality": 10, "buffer": 70, "arrival_rate": 8},
    "UE3": {"channel_quality": 14, "buffer": 55, "arrival_rate": 6},
}

SCENARIOS = {
    "normal": {
        "channel_multiplier": 1.0,
        "buffer_multiplier": 1.0,
        "arrival_multiplier": 1.0,
        "channel_variation": 2,
        "buffer_variation": 10,
    },
    "good_channel": {
        "channel_multiplier": 1.5,
        "buffer_multiplier": 1.0,
        "arrival_multiplier": 1.0,
        "channel_variation": 1,
        "buffer_variation": 10,
    },
    "poor_channel": {
        "channel_multiplier": 0.5,
        "buffer_multiplier": 1.0,
        "arrival_multiplier": 1.0,
        "channel_variation": 2,
        "buffer_variation": 10,
    },
    "high_traffic": {
        "channel_multiplier": 1.0,
        "buffer_multiplier": 1.6,
        "arrival_multiplier": 1.8,
        "channel_variation": 2,
        "buffer_variation": 12,
    },
    "congested": {
        "channel_multiplier": 0.7,
        "buffer_multiplier": 2.0,
        "arrival_multiplier": 2.0,
        "channel_variation": 3,
        "buffer_variation": 15,
    },
}

