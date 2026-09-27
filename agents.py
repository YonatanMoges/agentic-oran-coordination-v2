# agents.py
#
# V2.1 independent control agents.
#
# Resource Agent:
#     reacts to TRAFFIC DEMAND (UE buffers)
#
# Power Agent:
#     reacts to RADIO/SERVICE PERFORMANCE
#     (previous throughput of users served by each BS)
#
# The agents make their decisions independently.
# The Coordination Engine evaluates their interaction before execution.

from config import RBGS


LOW_POWER = 1.0
MEDIUM_POWER = 2.0
HIGH_POWER = 3.0


# ============================================================
# POWER AGENT
# ============================================================

class PowerAgent:
    """
    V2.1 Power Agent.

    BS1 serves UE1 and UE2.
    BS2 serves UE3 and UE4.

    Unlike the Resource Agent, the Power Agent does NOT use
    buffer demand to decide which BS needs more power.

    Instead, it observes the service performance achieved by
    the users of each BS during the previous step.

    The BS whose users are receiving substantially lower
    throughput is given higher transmit power.

    This keeps the two agents independent:

        Power Agent    -> service/radio performance
        Resource Agent -> traffic demand
    """

    def observe(self, state):
        return state

    def propose_action(self, state):

        users = state.get("users", {})
        base_stations = list(
            state.get("base_stations", [])
        )
        serving_bs = state.get("serving_bs", {})

        # ----------------------------------------------------
        # Fallback behavior.
        # ----------------------------------------------------

        if not base_stations:
            base_stations = ["BS1", "BS2"]

        if not users or not serving_bs:

            proposal = {
                bs: MEDIUM_POWER
                for bs in base_stations
            }

            return {
                "agent": "PowerAgent",
                "proposal": proposal,
                "reason": (
                    "No UE performance information was available; "
                    "medium transmit power was selected."
                ),
                "constraint": (
                    "Improve poorly served radio links while limiting "
                    "unnecessary transmit power and interference."
                ),
                "priority": 0.5,
            }

        # ----------------------------------------------------
        # Aggregate previous throughput for each BS.
        # ----------------------------------------------------

        performance = {
            bs: 0.0
            for bs in base_stations
        }

        for ue, values in users.items():

            bs = serving_bs[ue]

            performance[bs] += values.get(
                "previous_throughput",
                0.0,
            )

        # ----------------------------------------------------
        # First simulation step:
        # no previous service information exists yet.
        # ----------------------------------------------------

        if all(
            value == 0.0
            for value in performance.values()
        ):

            proposal = {
                bs: MEDIUM_POWER
                for bs in base_stations
            }

            reason = (
                "No previous throughput observations are available yet, "
                "so all base stations use medium transmit power."
            )

            priority = 0.5

        else:

            minimum_performance = min(
                performance.values()
            )

            lowest_bs = [
                bs
                for bs in base_stations
                if performance[bs] == minimum_performance
            ]

            # If all BSs have equal performance, retain medium power.
            if len(lowest_bs) == len(base_stations):

                proposal = {
                    bs: MEDIUM_POWER
                    for bs in base_stations
                }

                reason = (
                    "All base stations achieved similar previous service "
                    "performance, so medium transmit power is maintained."
                )

                priority = 0.6

            else:

                proposal = {
                    bs: (
                        HIGH_POWER
                        if bs in lowest_bs
                        else MEDIUM_POWER
                    )
                    for bs in base_stations
                }

                reason = (
                    "The lowest-performing base station or stations "
                    "request higher transmit power based on previous "
                    "UE service throughput."
                )

                priority = 0.8

        return {
            "agent": "PowerAgent",
            "proposal": proposal,
            "reason": reason,
            "constraint": (
                "Improve poorly served radio links while limiting "
                "unnecessary transmit power and interference."
            ),
            "priority": priority,
            "observed_performance": {
                bs: round(value, 4)
                for bs, value in performance.items()
            },
        }


# ============================================================
# RESOURCE AGENT
# ============================================================

class ResourceAgent:
    """
    V2.1 Resource Agent.

    The Resource Agent independently reacts to traffic demand.

    It ranks UEs according to their current buffers:

        highest demand -> 2 RBGs
        second         -> 1 RBG
        third          -> 1 RBG
        fourth         -> 0 RBGs

    It does not use the Power Agent's decision.
    """

    def observe(self, state):
        return state

    def propose_action(self, state):

        users = state.get("users", {})
        rbgs = list(
            state.get("rbgs", RBGS)
        )

        if not users:

            return {
                "agent": "ResourceAgent",
                "proposal": {},
                "reason": (
                    "No UE traffic information was available."
                ),
                "constraint": (
                    "Allocate the available RBGs according "
                    "to traffic demand."
                ),
                "priority": 0.5,
            }

        # ----------------------------------------------------
        # Rank users by current buffer demand.
        # UE identifier provides deterministic tie-breaking.
        # ----------------------------------------------------

        ranked_users = sorted(
            users.keys(),
            key=lambda ue: (
                -users[ue]["buffer"],
                ue,
            ),
        )

        proposal = {}

        # Highest-demand UE receives two RBGs whenever possible.
        rbg_index = 0

        if rbgs:

            proposal[rbgs[rbg_index]] = ranked_users[0]
            rbg_index += 1

        if rbg_index < len(rbgs):

            proposal[rbgs[rbg_index]] = ranked_users[0]
            rbg_index += 1

        # Remaining RBGs go one each to the next-ranked UEs.
        user_index = 1

        while rbg_index < len(rbgs):

            if user_index >= len(ranked_users):
                user_index = 0

            proposal[rbgs[rbg_index]] = ranked_users[user_index]

            rbg_index += 1
            user_index += 1

        ranked_demand = {
            ue: round(
                users[ue]["buffer"],
                2,
            )
            for ue in ranked_users
        }

        return {
            "agent": "ResourceAgent",
            "proposal": proposal,
            "reason": (
                "The highest-demand UE receives two RBGs when "
                "available; remaining RBGs are assigned in "
                "descending buffer-demand order."
            ),
            "constraint": (
                "Prioritize higher traffic demand using the "
                "available RBG budget."
            ),
            "priority": 0.8,
            "observed_demand": ranked_demand,
        }