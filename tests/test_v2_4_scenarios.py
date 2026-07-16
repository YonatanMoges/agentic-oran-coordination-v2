import copy
import random
import unittest

from config import SCENARIOS
from environment import ORANEnvironment
from agents import ResourceAgent


class TestV24Scenarios(unittest.TestCase):

    def test_all_scenarios_initialize(self):
        for scenario in SCENARIOS:
            env = ORANEnvironment(scenario=scenario)
            self.assertEqual(env.scenario, scenario)
            self.assertEqual(len(env.users), 3)
            self.assertEqual(len(env.rbgs), 4)

    def test_unknown_scenario_is_rejected(self):
        with self.assertRaises(ValueError):
            ORANEnvironment(scenario="unknown")

    def test_good_channel_is_stronger_than_normal(self):
        normal = ORANEnvironment("normal")
        good = ORANEnvironment("good_channel")
        for user in normal.users:
            self.assertGreater(
                good.users[user]["channel_quality"],
                normal.users[user]["channel_quality"],
            )

    def test_poor_channel_is_weaker_than_normal(self):
        normal = ORANEnvironment("normal")
        poor = ORANEnvironment("poor_channel")
        for user in normal.users:
            self.assertLess(
                poor.users[user]["channel_quality"],
                normal.users[user]["channel_quality"],
            )

    def test_high_traffic_has_larger_buffers_and_arrivals(self):
        normal = ORANEnvironment("normal")
        high = ORANEnvironment("high_traffic")
        for user in normal.users:
            self.assertGreater(high.users[user]["buffer"], normal.users[user]["buffer"])
            self.assertGreater(
                high.users[user]["arrival_rate"],
                normal.users[user]["arrival_rate"],
            )

    def test_congested_has_larger_buffers_and_arrivals(self):
        normal = ORANEnvironment("normal")
        congested = ORANEnvironment("congested")
        for user in normal.users:
            self.assertGreater(
                congested.users[user]["buffer"],
                normal.users[user]["buffer"],
            )
            self.assertGreater(
                congested.users[user]["arrival_rate"],
                normal.users[user]["arrival_rate"],
            )

    def test_evaluate_action_remains_non_mutating_in_every_scenario(self):
        agent = ResourceAgent()
        for scenario in SCENARIOS:
            env = ORANEnvironment(scenario=scenario)
            allocation = agent.propose_action(env.get_state())["proposal"]
            before = copy.deepcopy(env.users)
            rng_state = random.getstate()

            env.evaluate_action("medium", allocation)

            self.assertEqual(env.users, before)
            self.assertEqual(random.getstate(), rng_state)


if __name__ == "__main__":
    unittest.main()
