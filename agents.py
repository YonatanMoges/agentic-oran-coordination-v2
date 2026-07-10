# agents.py

import random
from config import USERS


class PowerAgent:

    def observe(self, state):
        return state

    def propose_action(self, state):

        throughput = state["throughput"]
        interference = state["interference"]
        buffer = state.get("buffer", 0)
        channel_quality = state.get("channel_quality", 10)

        if buffer > 60 and throughput < 15:
            proposal = "high"
            reason = "High buffer demand and insufficient throughput"
            priority = 0.9

        elif channel_quality < 12 and throughput < 12:
            proposal = "high"
            reason = "Poor channel quality requires higher power"
            priority = 0.85

        elif interference > 5:
            proposal = "medium"
            reason = "Interference is high, so power should be limited"
            priority = 0.8

        elif buffer > 40:
            proposal = "medium"
            reason = "Moderate buffer demand requires balanced power"
            priority = 0.7

        else:
            proposal = "low"
            reason = "Network conditions are stable"
            priority = 0.5

        return {
            "agent": "PowerAgent",
            "proposal": proposal,
            "reason": reason,
            "constraint": "Limit interference while maintaining throughput",
            "priority": priority
        }


class ResourceAgent:
    """
    Version 2.1 scaffolding: selects among all UEs present in environment state.
    RBG assignment is not yet implemented.
    """

    def observe(self, state):
        return state

    def propose_action(self, state):

        users = state.get("users")

        if users:
            # Version 2.1: choose from UE1, UE2, and UE3 based on buffer demand.
            proposal = max(users, key=lambda user: users[user]["buffer"])
            reason = "Selected user with highest buffer demand"
            priority = 0.8

        else:
            proposal = random.choice(USERS)
            reason = "Balanced resource allocation"
            priority = 0.5

        return {
            "agent": "ResourceAgent",
            "proposal": proposal,
            "reason": reason,
            "constraint": "Avoid overloaded RBG allocation",
            "priority": priority
        }