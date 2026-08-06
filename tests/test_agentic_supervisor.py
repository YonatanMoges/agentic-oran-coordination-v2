import unittest

from agentic_supervisor import (
    AVAILABLE_POLICIES,
    SupervisorValidationError,
    build_supervisor_context,
    create_fallback_decision,
    select_policy,
    validate_supervisor_decision,
)


class TestAgenticSupervisor(unittest.TestCase):

    def build_context(
        self,
        *,
        priority="balanced_qos",
        max_interference=4.0,
        max_energy=8.0,
        max_delay=30.0,
        throughput=15.0,
        interference=2.0,
        energy=4.0,
        delay=20.0,
        fairness=0.9,
        throughput_trend="stable",
        interference_trend="stable",
        energy_trend="stable",
        delay_trend="stable",
        fairness_trend="stable",
        current_policy="original",
        available_policies=None,
    ):
        return build_supervisor_context(
            operator_intent={
                "priority": priority,
                "max_interference": max_interference,
                "max_energy": max_energy,
                "max_delay": max_delay,
            },
            recent_kpis={
                "throughput": throughput,
                "interference": interference,
                "energy": energy,
                "delay": delay,
                "fairness": fairness,
            },
            trends={
                "throughput": throughput_trend,
                "interference": interference_trend,
                "energy": energy_trend,
                "delay": delay_trend,
                "fairness": fairness_trend,
            },
            current_policy=current_policy,
            available_policies=available_policies,
        )

    def test_severe_rising_delay_selects_strong_policy(self):
        context = self.build_context(
            delay=35.0,
            delay_trend="rising",
            interference=2.0,
            energy=4.0,
        )

        decision = select_policy(context)

        self.assertEqual(
            decision["selected_policy"],
            "strong_delay_aware",
        )
        self.assertFalse(decision["used_fallback"])

    def test_moderate_delay_pressure_selects_moderate_policy(self):
        context = self.build_context(
            delay=27.0,
            delay_trend="rising",
        )

        decision = select_policy(context)

        self.assertEqual(
            decision["selected_policy"],
            "moderate_delay_aware",
        )
        self.assertFalse(decision["used_fallback"])

    def test_latency_priority_selects_moderate_policy(self):
        context = self.build_context(
            priority="low_latency",
            delay=15.0,
            delay_trend="stable",
        )

        decision = select_policy(context)

        self.assertEqual(
            decision["selected_policy"],
            "moderate_delay_aware",
        )

    def test_high_interference_selects_original_policy(self):
        context = self.build_context(
            interference=4.5,
            current_policy="strong_delay_aware",
        )

        decision = select_policy(context)

        self.assertEqual(
            decision["selected_policy"],
            "original",
        )

    def test_high_energy_selects_original_policy(self):
        context = self.build_context(
            energy=8.5,
            current_policy="strong_delay_aware",
        )

        decision = select_policy(context)

        self.assertEqual(
            decision["selected_policy"],
            "original",
        )

    def test_rising_interference_near_limit_selects_original(self):
        context = self.build_context(
            interference=3.7,
            interference_trend="rising",
            current_policy="moderate_delay_aware",
        )

        decision = select_policy(context)

        self.assertEqual(
            decision["selected_policy"],
            "original",
        )

    def test_stable_conditions_retain_current_policy(self):
        context = self.build_context(
            current_policy="moderate_delay_aware",
            delay=18.0,
            delay_trend="stable",
        )

        decision = select_policy(context)

        self.assertEqual(
            decision["selected_policy"],
            "moderate_delay_aware",
        )
        self.assertIn(
            "retained",
            decision["reason"].lower(),
        )

    def test_valid_supervisor_decision_is_accepted(self):
        decision = {
            "diagnosis": "Delay is rising.",
            "selected_policy": "moderate_delay_aware",
            "reason": "Moderate delay pressure detected.",
            "confidence": 0.8,
            "review_after_steps": 20,
        }

        is_valid = validate_supervisor_decision(
            decision,
            list(AVAILABLE_POLICIES.keys()),
        )

        self.assertTrue(is_valid)

    def test_invalid_policy_decision_is_rejected(self):
        decision = {
            "diagnosis": "Invalid policy test.",
            "selected_policy": "unrestricted_high_power",
            "reason": "Testing validation.",
            "confidence": 0.8,
            "review_after_steps": 20,
        }

        is_valid = validate_supervisor_decision(
            decision,
            list(AVAILABLE_POLICIES.keys()),
        )

        self.assertFalse(is_valid)

    def test_invalid_confidence_is_rejected(self):
        decision = {
            "diagnosis": "Invalid confidence test.",
            "selected_policy": "original",
            "reason": "Testing validation.",
            "confidence": 1.5,
            "review_after_steps": 20,
        }

        is_valid = validate_supervisor_decision(
            decision,
            list(AVAILABLE_POLICIES.keys()),
        )

        self.assertFalse(is_valid)

    def test_fallback_uses_default_policy(self):
        fallback = create_fallback_decision(
            reason="Invalid LLM response.",
            available_policies=list(
                AVAILABLE_POLICIES.keys()
            ),
        )

        self.assertEqual(
            fallback["selected_policy"],
            "moderate_delay_aware",
        )
        self.assertTrue(fallback["used_fallback"])

    def test_fallback_uses_first_available_policy_when_default_missing(self):
        fallback = create_fallback_decision(
            reason="Default unavailable.",
            available_policies=[
                "original",
                "strong_delay_aware",
            ],
        )

        self.assertEqual(
            fallback["selected_policy"],
            "original",
        )

    def test_unknown_available_policy_raises_error(self):
        with self.assertRaises(
            SupervisorValidationError
        ):
            self.build_context(
                available_policies=[
                    "original",
                    "unknown_policy",
                ]
            )

    def test_current_policy_must_be_available(self):
        with self.assertRaises(
            SupervisorValidationError
        ):
            self.build_context(
                current_policy="strong_delay_aware",
                available_policies=[
                    "original",
                    "moderate_delay_aware",
                ],
            )

    def test_missing_kpi_raises_error(self):
        with self.assertRaises(
            SupervisorValidationError
        ):
            build_supervisor_context(
                operator_intent={
                    "priority": "balanced_qos",
                },
                recent_kpis={
                    "throughput": 15.0,
                    "interference": 2.0,
                    "energy": 4.0,
                    "delay": 20.0,
                },
                trends={
                    "delay": "stable",
                },
                current_policy="original",
            )


if __name__ == "__main__":
    unittest.main()