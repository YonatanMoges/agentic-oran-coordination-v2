import unittest
from pathlib import Path

from trace_environment import TraceDrivenORANEnvironment


class TestTraceDrivenORANEnvironment(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.path = Path(
            "../external_datasets/oran_original/"
            "users_1_1_2/Trial_5"
        )

    def test_trace_loads_four_users(self):
        env = TraceDrivenORANEnvironment(self.path)

        self.assertEqual(
            set(env.users.keys()),
            {"UE1", "UE2", "UE3", "UE4"},
        )

    def test_slice_mapping_is_preserved(self):
        env = TraceDrivenORANEnvironment(self.path)

        self.assertEqual(env.users["UE1"]["slice_name"], "mMTC")
        self.assertEqual(env.users["UE2"]["slice_name"], "URLLC")
        self.assertEqual(env.users["UE3"]["slice_name"], "eMBB")
        self.assertEqual(env.users["UE4"]["slice_name"], "eMBB")

    def test_trace_metadata(self):
        env = TraceDrivenORANEnvironment(self.path)

        progress = env.get_trace_progress()

        self.assertEqual(progress["current_index"], 0)
        self.assertEqual(progress["total_rows"], 425)
        self.assertTrue(progress["has_next"])

    def test_prb_demand_activates_user_when_buffer_is_zero(self):
        env = TraceDrivenORANEnvironment(self.path)

        # First trace row:
        # UE4 has zero DL buffer but requests 3 PRBs.
        self.assertEqual(
            env.users["UE4"]["raw_dl_buffer_bytes"],
            0.0,
        )

        self.assertEqual(
            env.users["UE4"]["requested_prbs"],
            3.0,
        )

        self.assertGreater(
            env.users["UE4"]["buffer"],
            0.0,
        )

    def test_trace_advances_without_random_update(self):
        env = TraceDrivenORANEnvironment(self.path)

        first_timestamp = env.current_timestamp

        advanced = env.update_network_state()

        self.assertTrue(advanced)
        self.assertEqual(env.current_trace_index, 1)
        self.assertGreater(env.current_timestamp, first_timestamp)

        # Second row contains active URLLC demand.
        self.assertEqual(
            env.users["UE2"]["requested_prbs"],
            144.0,
        )

        self.assertEqual(
            env.users["UE2"]["buffer"],
            144.0,
        )

    def test_channel_quality_uses_measured_cqi(self):
        env = TraceDrivenORANEnvironment(
            self.path,
            channel_scale=2.0,
        )

        self.assertAlmostEqual(
            env.users["UE1"]["channel_quality"],
            env.users["UE1"]["measured_dl_cqi"] * 2.0,
            places=5,
        )

    def test_scaling_parameters_must_be_positive(self):
        with self.assertRaises(ValueError):
            TraceDrivenORANEnvironment(
                self.path,
                buffer_scale=0,
            )

        with self.assertRaises(ValueError):
            TraceDrivenORANEnvironment(
                self.path,
                channel_scale=0,
            )

        with self.assertRaises(ValueError):
            TraceDrivenORANEnvironment(
                self.path,
                prb_demand_scale=0,
            )


if __name__ == "__main__":
    unittest.main()