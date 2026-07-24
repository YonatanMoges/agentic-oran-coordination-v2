import copy
import math
import unittest

from environment import ORANEnvironment


class TestV25DelayFairness(unittest.TestCase):
    def setUp(self):
        self.env = ORANEnvironment(scenario="normal")
        self.allocation = {
            "RBG1": "UE1",
            "RBG2": "UE2",
            "RBG3": "UE3",
            "RBG4": "UE1",
        }

    def test_delay_and_fairness_are_returned(self):
        result = self.env.evaluate_action("medium", self.allocation)
        self.assertIn("avg_delay", result)
        self.assertIn("fairness", result)
        self.assertTrue(math.isfinite(result["avg_delay"]))
        self.assertGreaterEqual(result["avg_delay"], 0.0)
        self.assertGreaterEqual(result["fairness"], 0.0)
        self.assertLessEqual(result["fairness"], 1.0)

    def test_per_user_delay_is_finite_and_non_negative(self):
        result = self.env.evaluate_action("medium", self.allocation)
        for metrics in result["per_user_metrics"].values():
            self.assertIn("delay", metrics)
            self.assertTrue(math.isfinite(metrics["delay"]))
            self.assertGreaterEqual(metrics["delay"], 0.0)

    def test_larger_buffer_increases_delay_when_throughput_is_equal(self):
        small_buffer_env = ORANEnvironment(scenario="normal")
        large_buffer_env = ORANEnvironment(scenario="normal")

        small_buffer_env.users["UE1"]["buffer"] = 20
        large_buffer_env.users["UE1"]["buffer"] = 80

        small = small_buffer_env.evaluate_action("medium", self.allocation)
        large = large_buffer_env.evaluate_action("medium", self.allocation)

        self.assertGreater(
            large["per_user_metrics"]["UE1"]["delay"],
            small["per_user_metrics"]["UE1"]["delay"],
        )

    def test_zero_throughput_does_not_produce_infinite_delay(self):
        for user in self.env.users:
            self.env.users[user]["buffer"] = 0

        result = self.env.evaluate_action("low", self.allocation)

        self.assertEqual(result["throughput"], 0.0)
        self.assertEqual(result["fairness"], 0.0)
        self.assertTrue(math.isfinite(result["avg_delay"]))

    def test_equal_throughputs_produce_perfect_fairness(self):
        throughputs = [10.0, 10.0, 10.0]
        fairness = (
            sum(throughputs) ** 2
            / (len(throughputs) * sum(value ** 2 for value in throughputs))
        )
        self.assertAlmostEqual(fairness, 1.0)

    def test_unequal_throughputs_reduce_fairness(self):
        equal = [10.0, 10.0, 10.0]
        unequal = [25.0, 5.0, 0.0]

        equal_fairness = (
            sum(equal) ** 2
            / (len(equal) * sum(value ** 2 for value in equal))
        )
        unequal_fairness = (
            sum(unequal) ** 2
            / (len(unequal) * sum(value ** 2 for value in unequal))
        )

        self.assertLess(unequal_fairness, equal_fairness)

    def test_evaluate_action_remains_non_mutating(self):
        before = copy.deepcopy(self.env.get_state())
        self.env.evaluate_action("medium", self.allocation)
        after = self.env.get_state()
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
