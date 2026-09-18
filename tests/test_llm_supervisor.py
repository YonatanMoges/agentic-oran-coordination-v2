import json
import unittest
from unittest.mock import MagicMock, patch

from agentic_supervisor import (
    build_supervisor_context,
    validate_decision_against_context,
)

from llm_supervisor import (
    build_llm_prompt,
    select_policy_with_llm,
)


class TestLLMSupervisor(unittest.TestCase):

    def setUp(self):
        self.context = build_supervisor_context(
            operator_intent={
                "priority": "balanced_qos",
                "max_interference": 4.0,
                "max_energy": 8.0,
                "max_delay": 30.0,
            },
            recent_kpis={
                "throughput": 15.0,
                "interference": 2.5,
                "energy": 5.0,
                "delay": 35.0,
                "fairness": 0.89,
            },
            trends={
                "throughput": "falling",
                "interference": "stable",
                "energy": "stable",
                "delay": "rising",
                "fairness": "stable",
            },
            current_policy="original",
        )

    def test_prompt_contains_context(self):
        prompt = build_llm_prompt(
            self.context
        )

        self.assertIn(
            "balanced_qos",
            prompt,
        )

        self.assertIn(
            "35.0",
            prompt,
        )

        self.assertIn(
            "original",
            prompt,
        )

        self.assertIn(
            "moderate_delay_aware",
            prompt,
        )

    @patch(
        "llm_supervisor.get_gemini_client"
    )
    def test_valid_llm_decision(
        self,
        mock_get_client,
    ):
        mock_client = MagicMock()

        mock_response = MagicMock()
        mock_response.text = json.dumps(
            {
                "diagnosis": (
                    "Delay is above the "
                    "operator limit."
                ),
                "selected_policy": (
                    "moderate_delay_aware"
                ),
                "reason": (
                    "Moderate delay awareness "
                    "is appropriate."
                ),
                "confidence": 0.9,
                "review_after_steps": 10,
            }
        )

        mock_client.models.generate_content.return_value = (
            mock_response
        )

        mock_get_client.return_value = (
            mock_client
        )

        decision, metadata = (
            select_policy_with_llm(
                self.context
            )
        )

        self.assertEqual(
            decision["selected_policy"],
            "moderate_delay_aware",
        )

        self.assertFalse(
            decision["used_fallback"]
        )

        self.assertTrue(
            metadata["valid_response"]
        )

        self.assertFalse(
            metadata["used_fallback"]
        )

    @patch(
        "llm_supervisor.get_gemini_client"
    )
    def test_invalid_policy_triggers_fallback(
        self,
        mock_get_client,
    ):
        mock_client = MagicMock()

        mock_response = MagicMock()
        mock_response.text = json.dumps(
            {
                "diagnosis": "Delay is high.",
                "selected_policy": (
                    "invented_policy"
                ),
                "reason": (
                    "Invalid test policy."
                ),
                "confidence": 0.9,
                "review_after_steps": 10,
            }
        )

        mock_client.models.generate_content.return_value = (
            mock_response
        )

        mock_get_client.return_value = (
            mock_client
        )

        decision, metadata = (
            select_policy_with_llm(
                self.context
            )
        )

        self.assertTrue(
            decision["used_fallback"]
        )

        self.assertEqual(
            decision["selected_policy"],
            "moderate_delay_aware",
        )

        self.assertFalse(
            metadata["valid_response"]
        )

        self.assertTrue(
            metadata["used_fallback"]
        )

    @patch(
        "llm_supervisor.get_gemini_client"
    )
    def test_malformed_json_triggers_fallback(
        self,
        mock_get_client,
    ):
        mock_client = MagicMock()

        mock_response = MagicMock()
        mock_response.text = (
            "this is not valid json"
        )

        mock_client.models.generate_content.return_value = (
            mock_response
        )

        mock_get_client.return_value = (
            mock_client
        )

        decision, metadata = (
            select_policy_with_llm(
                self.context
            )
        )

        self.assertTrue(
            decision["used_fallback"]
        )

        self.assertFalse(
            metadata["valid_response"]
        )

        self.assertIsNotNone(
            metadata["error"]
        )

    @patch(
        "llm_supervisor.get_gemini_client"
    )
    def test_api_failure_triggers_fallback(
        self,
        mock_get_client,
    ):
        mock_client = MagicMock()

        mock_client.models.generate_content.side_effect = (
            RuntimeError(
                "Simulated API failure"
            )
        )

        mock_get_client.return_value = (
            mock_client
        )

        decision, metadata = (
            select_policy_with_llm(
                self.context
            )
        )

        self.assertTrue(
            decision["used_fallback"]
        )

        self.assertFalse(
            metadata["valid_response"]
        )

        self.assertIn(
            "Simulated API failure",
            metadata["error"],
        )

    @patch(
        "llm_supervisor.get_gemini_client"
    )
    def test_invalid_confidence_triggers_fallback(
        self,
        mock_get_client,
    ):
        mock_client = MagicMock()

        mock_response = MagicMock()
        mock_response.text = json.dumps(
            {
                "diagnosis": (
                    "Delay is elevated."
                ),
                "selected_policy": (
                    "moderate_delay_aware"
                ),
                "reason": (
                    "Test decision."
                ),
                "confidence": 1.5,
                "review_after_steps": 10,
            }
        )

        mock_client.models.generate_content.return_value = (
            mock_response
        )

        mock_get_client.return_value = (
            mock_client
        )

        decision, metadata = (
            select_policy_with_llm(
                self.context
            )
        )

        self.assertTrue(
            decision["used_fallback"]
        )

        self.assertFalse(
            metadata["valid_response"]
        )

    @patch(
        "llm_supervisor.get_gemini_client"
    )
    def test_metadata_records_latency(
        self,
        mock_get_client,
    ):
        mock_client = MagicMock()

        mock_response = MagicMock()
        mock_response.text = json.dumps(
            {
                "diagnosis": (
                    "Network requires "
                    "delay awareness."
                ),
                "selected_policy": (
                    "moderate_delay_aware"
                ),
                "reason": (
                    "Delay is elevated."
                ),
                "confidence": 0.85,
                "review_after_steps": 10,
            }
        )

        mock_client.models.generate_content.return_value = (
            mock_response
        )

        mock_get_client.return_value = (
            mock_client
        )

        _, metadata = (
            select_policy_with_llm(
                self.context
            )
        )

        self.assertIn(
            "latency_seconds",
            metadata,
        )

        self.assertGreaterEqual(
            metadata["latency_seconds"],
            0.0,
        )

    def test_safe_moderate_decision_accepted(self):
        decision = {
            "diagnosis": "Delay is elevated.",
            "selected_policy": "moderate_delay_aware",
            "reason": "Moderate response is appropriate.",
            "confidence": 0.9,
            "review_after_steps": 10,
        }

        is_safe, _ = (
            validate_decision_against_context(
                decision,
                self.context,
            )
        )

        self.assertTrue(is_safe)


    def test_strong_policy_rejected_at_interference_limit(self):
        context = build_supervisor_context(
            operator_intent={
                "priority": "balanced_qos",
                "max_interference": 4.0,
                "max_energy": 8.0,
                "max_delay": 30.0,
            },
            recent_kpis={
                "throughput": 15.0,
                "interference": 4.0,
                "energy": 6.0,
                "delay": 80.0,
                "fairness": 0.85,
            },
            trends={
                "throughput": "falling",
                "interference": "stable",
                "energy": "stable",
                "delay": "rising",
                "fairness": "falling",
            },
            current_policy="moderate_delay_aware",
        )

        decision = {
            "diagnosis": "Delay is severe.",
            "selected_policy": "strong_delay_aware",
            "reason": "Aggressive delay response.",
            "confidence": 0.9,
            "review_after_steps": 5,
        }

        is_safe, reason = (
            validate_decision_against_context(
                decision,
                context,
            )
        )

        self.assertFalse(is_safe)
        self.assertIn(
            "interference",
            reason,
        )


    def test_strong_policy_rejected_at_energy_limit(self):
        context = build_supervisor_context(
            operator_intent={
                "priority": "balanced_qos",
                "max_interference": 4.0,
                "max_energy": 8.0,
                "max_delay": 30.0,
            },
            recent_kpis={
                "throughput": 15.0,
                "interference": 3.0,
                "energy": 8.0,
                "delay": 80.0,
                "fairness": 0.85,
            },
            trends={
                "throughput": "falling",
                "interference": "stable",
                "energy": "stable",
                "delay": "rising",
                "fairness": "falling",
            },
            current_policy="moderate_delay_aware",
        )

        decision = {
            "diagnosis": "Delay is severe.",
            "selected_policy": "strong_delay_aware",
            "reason": "Aggressive delay response.",
            "confidence": 0.9,
            "review_after_steps": 5,
        }

        is_safe, reason = (
            validate_decision_against_context(
                decision,
                context,
            )
        )

        self.assertFalse(is_safe)
        self.assertIn(
            "energy",
            reason,
        )


    @patch(
        "llm_supervisor.get_gemini_client"
    )
    def test_unsafe_llm_decision_is_rejected_by_safety_layer(
        self,
        mock_get_client,
    ):
        context = build_supervisor_context(
            operator_intent={
                "priority": "balanced_qos",
                "max_interference": 4.0,
                "max_energy": 8.0,
                "max_delay": 30.0,
            },
            recent_kpis={
                "throughput": 15.0,
                "interference": 4.0,
                "energy": 8.0,
                "delay": 83.0,
                "fairness": 0.84,
            },
            trends={
                "throughput": "falling",
                "interference": "stable",
                "energy": "stable",
                "delay": "rising",
                "fairness": "falling",
            },
            current_policy="moderate_delay_aware",
        )

        mock_client = MagicMock()

        mock_response = MagicMock()
        mock_response.text = json.dumps(
            {
                "diagnosis": (
                    "Delay is severely above the "
                    "operator limit."
                ),
                "selected_policy": (
                    "strong_delay_aware"
                ),
                "reason": (
                    "Strong delay awareness is needed."
                ),
                "confidence": 0.9,
                "review_after_steps": 5,
            }
        )

        mock_client.models.generate_content.return_value = (
            mock_response
        )

        mock_get_client.return_value = (
            mock_client
        )

        decision, metadata = (
            select_policy_with_llm(
                context
            )
        )

        # LLM response itself was structurally valid.
        self.assertTrue(
            metadata["valid_response"]
        )

        # But semantic safety validation must reject it.
        self.assertTrue(
            metadata["safety_rejected"]
        )

        self.assertTrue(
            metadata["used_fallback"]
        )

        self.assertTrue(
            decision["used_fallback"]
        )

        # Default bounded fallback should be moderate.
        self.assertEqual(
            decision["selected_policy"],
            "moderate_delay_aware",
        )

        self.assertIn(
            "interference",
            metadata["safety_reason"],
        )

    
    @patch(
        "llm_supervisor.time.sleep"
    )
    @patch(
        "llm_supervisor.get_gemini_client"
    )
    def test_503_retries_then_succeeds(
        self,
        mock_get_client,
        mock_sleep,
    ):
        mock_client = MagicMock()

        successful_response = MagicMock()
        successful_response.text = json.dumps(
            {
                "diagnosis": "Delay is elevated.",
                "selected_policy": "moderate_delay_aware",
                "reason": "Moderate delay awareness is appropriate.",
                "confidence": 0.9,
                "review_after_steps": 10,
            }
        )

        mock_client.models.generate_content.side_effect = [
            RuntimeError(
                "503 UNAVAILABLE temporary high demand"
            ),
            successful_response,
        ]

        mock_get_client.return_value = mock_client

        decision, metadata = (
            select_policy_with_llm(
                self.context
            )
        )

        self.assertFalse(
            decision["used_fallback"]
        )

        self.assertEqual(
            metadata["api_attempts"],
            2,
        )

        self.assertEqual(
            metadata["transient_retry_count"],
            1,
        )

        self.assertEqual(
            metadata["final_api_status"],
            "success",
        )

        mock_sleep.assert_called_once()


    @patch(
        "llm_supervisor.time.sleep"
    )
    @patch(
        "llm_supervisor.get_gemini_client"
    )
    def test_503_retry_exhaustion_triggers_fallback(
        self,
        mock_get_client,
        mock_sleep,
    ):
        mock_client = MagicMock()

        mock_client.models.generate_content.side_effect = [
            RuntimeError(
                "503 UNAVAILABLE temporary high demand"
            ),
            RuntimeError(
                "503 UNAVAILABLE temporary high demand"
            ),
        ]

        mock_get_client.return_value = mock_client

        decision, metadata = (
            select_policy_with_llm(
                self.context
            )
        )

        self.assertTrue(
            decision["used_fallback"]
        )

        self.assertEqual(
            metadata["api_attempts"],
            2,
        )

        self.assertEqual(
            metadata["transient_retry_count"],
            1,
        )

        self.assertEqual(
            metadata["final_api_status"],
            "503_unavailable",
        )

        mock_sleep.assert_called_once()


    @patch(
        "llm_supervisor.time.sleep"
    )
    @patch(
        "llm_supervisor.get_gemini_client"
    )
    def test_non_503_error_does_not_retry(
        self,
        mock_get_client,
        mock_sleep,
    ):
        mock_client = MagicMock()

        mock_client.models.generate_content.side_effect = (
            RuntimeError(
                "401 INVALID API KEY"
            )
        )

        mock_get_client.return_value = mock_client

        decision, metadata = (
            select_policy_with_llm(
                self.context
            )
        )

        self.assertTrue(
            decision["used_fallback"]
        )

        self.assertEqual(
            metadata["api_attempts"],
            1,
        )

        self.assertEqual(
            metadata["transient_retry_count"],
            0,
        )

        self.assertEqual(
            metadata["final_api_status"],
            "error",
        )

        mock_sleep.assert_not_called()
        
if __name__ == "__main__":
    unittest.main()