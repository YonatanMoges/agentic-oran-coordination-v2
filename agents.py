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

        # ----------------------------------------------------
        # Fallback / first-step behavior.
        # ----------------------------------------------------

        if not users:

            return {
                "agent": "PowerAgent",
                "proposal": {
                    "BS1": MEDIUM_POWER,
                    "BS2": MEDIUM_POWER,
                },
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
        # Previous throughput achieved by users of each BS.
        # ----------------------------------------------------

        bs1_performance = (
            users["UE1"].get("previous_throughput", 0.0)
            + users["UE2"].get("previous_throughput", 0.0)
        )

        bs2_performance = (
            users["UE3"].get("previous_throughput", 0.0)
            + users["UE4"].get("previous_throughput", 0.0)
        )

        # ----------------------------------------------------
        # First simulation step:
        # no previous service information exists yet.
        # ----------------------------------------------------

        if (
            bs1_performance == 0.0
            and bs2_performance == 0.0
        ):

            proposal = {
                "BS1": MEDIUM_POWER,
                "BS2": MEDIUM_POWER,
            }

            reason = (
                "No previous throughput observations are available yet, "
                "so both base stations use medium transmit power."
            )

            priority = 0.5

        # ----------------------------------------------------
        # BS1 users are receiving lower service.
        # ----------------------------------------------------

        elif bs1_performance < bs2_performance:

            proposal = {
                "BS1": HIGH_POWER,
                "BS2": MEDIUM_POWER,
            }

            reason = (
                "Users served by BS1 achieved lower previous throughput "
                "than users served by BS2, so BS1 requests higher "
                "transmit power."
            )

            priority = 0.8

        # ----------------------------------------------------
        # BS2 users are receiving lower service.
        # ----------------------------------------------------

        elif bs2_performance < bs1_performance:

            proposal = {
                "BS1": MEDIUM_POWER,
                "BS2": HIGH_POWER,
            }

            reason = (
                "Users served by BS2 achieved lower previous throughput "
                "than users served by BS1, so BS2 requests higher "
                "transmit power."
            )

            priority = 0.8

        # ----------------------------------------------------
        # Similar service performance.
        # ----------------------------------------------------

        else:

            proposal = {
                "BS1": MEDIUM_POWER,
                "BS2": MEDIUM_POWER,
            }

            reason = (
                "Both base stations achieved similar previous service "
                "performance, so medium transmit power is maintained."
            )

            priority = 0.6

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
                "BS1": round(bs1_performance, 4),
                "BS2": round(bs2_performance, 4),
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

            proposal = {
                rbgs[0]: "UE1",
                rbgs[1]: "UE2",
                rbgs[2]: "UE3",
                rbgs[3]: "UE4",
            }

            return {
                "agent": "ResourceAgent",
                "proposal": proposal,
                "reason": (
                    "No UE traffic information was available; "
                    "one RBG was assigned to each UE."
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

        first = ranked_users[0]
        second = ranked_users[1]
        third = ranked_users[2]

        proposal = {
            rbgs[0]: first,
            rbgs[1]: first,
            rbgs[2]: second,
            rbgs[3]: third,
        }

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
                f"{first} has the highest buffered traffic and "
                "receives two RBGs; "
                f"{second} and {third} receive one RBG each."
            ),
            "constraint": (
                "Prioritize higher traffic demand using the "
                "available RBG budget."
            ),
            "priority": 0.8,
            "observed_demand": ranked_demand,
        }