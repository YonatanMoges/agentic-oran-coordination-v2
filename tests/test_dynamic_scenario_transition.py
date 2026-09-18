import unittest

from environment import ORANEnvironment


class TestDynamicScenarioTransition(unittest.TestCase):

    def test_transition_changes_scenario(self):
        env = ORANEnvironment(
            scenario="normal"
        )

        env.transition_scenario(
            "poor_channel"
        )

        self.assertEqual(
            env.scenario,
            "poor_channel",
        )

    def test_poor_channel_reduces_channel_quality(self):
        env = ORANEnvironment(
            scenario="normal"
        )

        before = {
            user: data["channel_quality"]
            for user, data in env.users.items()
        }

        env.transition_scenario(
            "poor_channel"
        )

        for user in env.users:
            self.assertLessEqual(
                env.users[user]["channel_quality"],
                before[user],
            )

    def test_high_traffic_increases_arrival_rate(self):
        env = ORANEnvironment(
            scenario="normal"
        )

        before = {
            user: data["arrival_rate"]
            for user, data in env.users.items()
        }

        env.transition_scenario(
            "high_traffic"
        )

        for user in env.users:
            self.assertGreater(
                env.users[user]["arrival_rate"],
                before[user],
            )

    def test_transition_does_not_reset_previous_throughput(self):
        env = ORANEnvironment(
            scenario="normal"
        )

        env.users["UE1"][
            "previous_throughput"
        ] = 7.5

        env.transition_scenario(
            "congested"
        )

        self.assertEqual(
            env.users["UE1"][
                "previous_throughput"
            ],
            7.5,
        )

    def test_return_to_normal_restores_arrival_scale(self):
        env = ORANEnvironment(
            scenario="normal"
        )

        original = {
            user: data["arrival_rate"]
            for user, data in env.users.items()
        }

        env.transition_scenario(
            "high_traffic"
        )

        env.transition_scenario(
            "normal"
        )

        for user in env.users:
            self.assertAlmostEqual(
                env.users[user][
                    "arrival_rate"
                ],
                original[user],
                places=2,
            )

    def test_unknown_scenario_raises_error(self):
        env = ORANEnvironment(
            scenario="normal"
        )

        with self.assertRaises(
            ValueError
        ):
            env.transition_scenario(
                "invalid_scenario"
            )


if __name__ == "__main__":
    unittest.main()