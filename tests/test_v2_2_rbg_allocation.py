# tests/test_v2_2_rbg_allocation.py

import copy
import random
import unittest
from unittest.mock import patch

from agents import ResourceAgent, allocate_rbgs_by_buffer
from config import RBGS, TRANSMIT_POWER
from environment import ORANEnvironment


class TestV22RBGAllocation(unittest.TestCase):

    def setUp(self):
        self.env = ORANEnvironment(scenario="normal")
        self.agent = ResourceAgent()

    def test_resource_agent_allocates_all_four_rbgs(self):
        state = self.env.get_state()
        message = self.agent.propose_action(state)
        allocation = message["proposal"]

        self.assertEqual(set(allocation.keys()), set(RBGS))
        self.assertEqual(len(allocation), 4)
        for rbg, user in allocation.items():
            self.assertIn(rbg, RBGS)
            self.assertIn(user, self.env.users)

    def test_active_ues_receive_at_least_one_rbg(self):
        users = self.env.users
        allocation = allocate_rbgs_by_buffer(users, RBGS)
        active_users = [user for user in users if users[user]["buffer"] > 0]

        for user in active_users:
            assigned = sum(1 for assigned_user in allocation.values() if assigned_user == user)
            self.assertGreaterEqual(assigned, 1)

    def test_validate_allocation_rejects_unknown_ue_or_rbg(self):
        valid = self.agent.propose_action(self.env.get_state())["proposal"]

        with self.assertRaises(ValueError):
            self.env.validate_allocation({"RBG1": "UE1", "RBG2": "UE2"})

        bad_ue = dict(valid)
        bad_ue["RBG1"] = "UE9"
        with self.assertRaises(ValueError):
            self.env.validate_allocation(bad_ue)

        bad_rbg = dict(valid)
        bad_rbg["RBG9"] = bad_rbg.pop("RBG1")
        with self.assertRaises(ValueError):
            self.env.validate_allocation(bad_rbg)

    def test_evaluate_action_does_not_mutate_state(self):
        allocation = self.agent.propose_action(self.env.get_state())["proposal"]
        before_users = copy.deepcopy(self.env.users)
        rng_state = random.getstate()

        self.env.evaluate_action("medium", allocation)

        self.assertEqual(self.env.users, before_users)
        self.assertEqual(random.getstate(), rng_state)

    def test_step_advances_state_once(self):
        allocation = self.agent.propose_action(self.env.get_state())["proposal"]

        random.seed(7)
        env_manual = ORANEnvironment(scenario="normal")
        result = env_manual.evaluate_action("medium", allocation)
        env_manual.apply_action("medium", allocation, result)
        env_manual.update_network_state()
        manual_state = copy.deepcopy(env_manual.users)

        random.seed(7)
        env_step = ORANEnvironment(scenario="normal")
        env_step.step("medium", allocation)
        step_state = copy.deepcopy(env_step.users)

        self.assertEqual(manual_state, step_state)

    def test_buffers_reduced_before_arrivals(self):
        allocation = self.agent.propose_action(self.env.get_state())["proposal"]
        result = self.env.evaluate_action("high", allocation)
        buffers_before_apply = {
            user: self.env.users[user]["buffer"] for user in self.env.users
        }

        self.env.apply_action("high", allocation, result)

        for user, metrics in result["per_user_metrics"].items():
            expected = max(0, round(buffers_before_apply[user] - metrics["throughput"], 2))
            self.assertEqual(self.env.users[user]["buffer"], expected)
            self.assertEqual(self.env.users[user]["previous_throughput"], metrics["throughput"])

        buffers_after_apply = {
            user: self.env.users[user]["buffer"] for user in self.env.users
        }
        arrival_rates = {
            user: self.env.users[user]["arrival_rate"] for user in self.env.users
        }

        with patch("environment.random.randint", return_value=0):
            self.env.update_network_state()

        for user in self.env.users:
            expected = round(buffers_after_apply[user] + arrival_rates[user], 2)
            self.assertEqual(self.env.users[user]["buffer"], expected)


class TestV23PerRBGKPIs(unittest.TestCase):

    def setUp(self):
        self.env = ORANEnvironment(scenario="normal")

    def _allocation(self, rbg_to_user):
        return {rbg: rbg_to_user.get(rbg, "UE1") for rbg in RBGS}
        
    def test_four_active_rbgs_use_more_energy_than_one_active_rbg(self):
        four_rbg_env = ORANEnvironment(scenario="normal")
        one_rbg_env = ORANEnvironment(scenario="normal")

        # All assigned UEs have positive buffers, so all four RBGs are active.
        four_active = {
            "RBG1": "UE1",
            "RBG2": "UE2",
            "RBG3": "UE3",
            "RBG4": "UE1",
        }

        # Only UE1 has queued traffic, so only RBG1 is active.
        one_active = {
            "RBG1": "UE1",
            "RBG2": "UE2",
            "RBG3": "UE2",
            "RBG4": "UE2",
        }

        one_rbg_env.users["UE2"]["buffer"] = 0
        one_rbg_env.users["UE3"]["buffer"] = 0

        four_result = four_rbg_env.evaluate_action("medium", four_active)
        one_result = one_rbg_env.evaluate_action("medium", one_active)

        self.assertEqual(
            four_result["energy"],
            4 * TRANSMIT_POWER["medium"],
        )
        self.assertEqual(
            one_result["energy"],
            1 * TRANSMIT_POWER["medium"],
        )
        self.assertGreater(
            four_result["energy"],
            one_result["energy"],
        )
        
    def test_higher_power_increases_energy(self):
        allocation = self._allocation(
            {"RBG1": "UE1", "RBG2": "UE2", "RBG3": "UE3", "RBG4": "UE1"}
        )

        low_result = self.env.evaluate_action("low", allocation)
        high_result = self.env.evaluate_action("high", allocation)

        self.assertGreater(high_result["energy"], low_result["energy"])

    def test_per_rbg_throughput_sums_to_user_and_system_totals(self):
        allocation = self._allocation(
            {"RBG1": "UE1", "RBG2": "UE1", "RBG3": "UE2", "RBG4": "UE3"}
        )
        result = self.env.evaluate_action("medium", allocation)

        for user, user_metrics in result["per_user_metrics"].items():
            raw_sum = round(
                sum(
                    result["per_rbg_metrics"][rbg]["throughput"]
                    for rbg, assigned_user in allocation.items()
                    if assigned_user == user
                ),
                2,
            )
            self.assertEqual(user_metrics["raw_throughput"], raw_sum)
            self.assertLessEqual(user_metrics["throughput"], user_metrics["buffer"])

        system_raw = round(
            sum(metrics["throughput"] for metrics in result["per_rbg_metrics"].values()),
            2,
        )
        system_served = round(
            sum(metrics["throughput"] for metrics in result["per_user_metrics"].values()),
            2,
        )
        self.assertEqual(result["throughput"], system_served)
        self.assertLessEqual(system_served, system_raw)

    def test_served_traffic_never_exceeds_ue_buffer(self):
        allocation = self._allocation(
            {"RBG1": "UE1", "RBG2": "UE1", "RBG3": "UE1", "RBG4": "UE1"}
        )
        result = self.env.evaluate_action("high", allocation)

        for user, metrics in result["per_user_metrics"].items():
            self.assertLessEqual(metrics["throughput"], metrics["buffer"])

    def test_evaluate_action_remains_non_mutating(self):
        allocation = self._allocation(
            {"RBG1": "UE1", "RBG2": "UE2", "RBG3": "UE3", "RBG4": "UE1"}
        )
        before = copy.deepcopy(self.env.users)
        rng_state = random.getstate()

        self.env.evaluate_action("high", allocation)

        self.assertEqual(self.env.users, before)
        self.assertEqual(random.getstate(), rng_state)

    def test_invalid_allocations_are_rejected(self):
        with self.assertRaises(ValueError):
            self.env.evaluate_action("medium", {"RBG1": "UE1"})

        bad_allocation = self._allocation({"RBG1": "UE1", "RBG2": "UE2", "RBG3": "UE3", "RBG4": "UE1"})
        bad_allocation["RBG1"] = "UE9"
        with self.assertRaises(ValueError):
            self.env.evaluate_action("medium", bad_allocation)


if __name__ == "__main__":
    unittest.main()
