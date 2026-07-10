# config.py

POWER_LEVELS = ["low", "medium", "high"]
# Version 2.1 scaffolding: three persistent UEs for resource selection.
USERS = ["UE1", "UE2", "UE3"]
# Version 2.1 scaffolding: four RBG identifiers (allocation logic not yet implemented).
RBGS = ["RBG1", "RBG2", "RBG3", "RBG4"]

INTERFERENCE_THRESHOLD = 4
BETA = 0.5

# Utility weights for proposed coordination
THROUGHPUT_WEIGHT = 1.0
INTERFERENCE_WEIGHT = 1.0
ENERGY_WEIGHT = 0.8