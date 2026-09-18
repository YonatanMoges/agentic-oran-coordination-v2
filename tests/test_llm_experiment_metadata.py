import unittest
from unittest.mock import patch

from experiments.experiment_13_llm_dynamic_pilot import (
    run_llm_dynamic_mode,
)


class TestLLMExperimentMetadata(unittest.TestCase):

    @patch(
        "experiments.experiment_13_llm_dynamic_pilot.time.sleep"
    )
    @patch(
        "experiments.experiment_13_llm_dynamic_pilot."
        "select_policy_with_llm"
    )
    def test_llm_metadata_preserved_in_experiment_records(
        self,
        mock_select_policy_with_llm,
        mock_sleep,
    ):
        """
        Verify that LLM reliability and safety metadata
        survives the complete dynamic experiment path.
        """

        mock_decision = {
            "diagnosis": (
                "Mocked supervisory diagnosis."
            ),
            "selected_policy": (
                "moderate_delay_aware"
            ),
            "reason": (
                "Mocked safe policy decision."
            ),
            "confidence": 0.9,
            "review_after_steps": 10,
            "used_fallback": False,
        }

        mock_metadata = {
            "provider": "gemini",
            "model": "mock-gemini",
            "latency_seconds": 1.25,
            "valid_response": True,
            "used_fallback": False,
            "safety_rejected": False,
            "safety_reason": None,
            "api_attempts": 2,
            "transient_retry_count": 1,
            "final_api_status": "success",
            "error": None,
        }

        mock_select_policy_with_llm.return_value = (
            mock_decision,
            mock_metadata,
        )

        (
            _,
            _,
            supervisor_records,
        ) = run_llm_dynamic_mode(
            seed=42
        )

        # There should be exactly one supervisory
        # review per scenario phase.
        self.assertEqual(
            len(supervisor_records),
            5,
        )

        # Gemini should therefore have been "called"
        # five times through the mocked interface.
        self.assertEqual(
            mock_select_policy_with_llm.call_count,
            5,
        )

        for record in supervisor_records:

            self.assertIn(
                "safety_rejected",
                record,
            )

            self.assertIn(
                "safety_reason",
                record,
            )

            self.assertIn(
                "api_attempts",
                record,
            )

            self.assertIn(
                "transient_retry_count",
                record,
            )

            self.assertIn(
                "final_api_status",
                record,
            )

            self.assertEqual(
                record["safety_rejected"],
                False,
            )

            self.assertIsNone(
                record["safety_reason"]
            )

            self.assertEqual(
                record["api_attempts"],
                2,
            )

            self.assertEqual(
                record[
                    "transient_retry_count"
                ],
                1,
            )

            self.assertEqual(
                record["final_api_status"],
                "success",
            )


if __name__ == "__main__":
    unittest.main()