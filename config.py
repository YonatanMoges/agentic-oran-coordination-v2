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
