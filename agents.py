# agents.py

from config import RBGS


def allocate_rbgs_by_buffer(users, rbgs):
    """
    Version 2.2: deterministic RBG allocation based primarily on buffer demand.

    1. Active UEs (buffer > 0) receive at least one RBG when enough RBGs exist.
    2. Remaining RBGs go to the UEs with the highest buffer demand.
    """
    rbgs_list = list(rbgs)
    sorted_users = sorted(
        users.keys(),
        key=lambda user: (-users[user]["buffer"], user),
    )
    active_users = [user for user in sorted_users if users[user]["buffer"] > 0]

    if not active_users:
        active_users = list(sorted_users)

    allocation = {}

    if len(active_users) <= len(rbgs_list):
        for index, user in enumerate(active_users):
            allocation[rbgs_list[index]] = user
        remaining_rbgs = rbgs_list[len(active_users):]
    else:
        remaining_rbgs = rbgs_list

    for rbg in remaining_rbgs:
        allocation[rbg] = sorted_users[0]

    return allocation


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
    Version 2.2: proposes a full RBG allocation dictionary for all four RBGs.
    """

    def observe(self, state):
        return state

    def propose_action(self, state):
        users = state.get("users")
        rbgs = state.get("rbgs", RBGS)

        if users:
            proposal = allocate_rbgs_by_buffer(
                users,
                rbgs,
            )
            reason = (
                "Allocated RBGs by buffer demand with at least one RBG "
                "for each active UE when possible"
            )
            priority = 0.8

        else:
            proposal = {
                rbg: "UE1"
                for rbg in rbgs
            }
            reason = "Fallback balanced resource allocation"
            priority = 0.5

        return {
            "agent": "ResourceAgent",
            "proposal": proposal,
            "reason": reason,
            "constraint": "Avoid overloaded RBG allocation",
            "priority": priority
        }
