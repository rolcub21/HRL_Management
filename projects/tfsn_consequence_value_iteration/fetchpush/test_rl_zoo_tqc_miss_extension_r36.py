from __future__ import annotations

import inspect
import unittest

from . import rl_zoo_tqc_miss_extension_r36 as r36


class RLZooTQCMissExtensionR36Tests(unittest.TestCase):
    def test_R35_failure_consumed_no_behavior(self):
        value, _summary, _panel = r36.verify_parent()
        self.assertEqual(value["R35_simulator_resets"], 0)
        self.assertEqual(value["R35_primitive_environment_steps"], 0)
        self.assertFalse(value["R35_behavioral_outcomes_observed"])

    def test_scientific_settings_are_identical_to_R35(self):
        value = r36.protocol()
        self.assertFalse(value["scientific_settings_changed_from_R35"])
        self.assertEqual(value["selected_goal_indices_zero_based"], [5, 6])
        self.assertEqual(value["episodes_per_goal"], 32)
        self.assertEqual(value["reset_seed"], 18_000_001)
        self.assertEqual(value["diagnostic_environment_steps"], 12_800)
        self.assertEqual(value["task_gradient_updates"], 0)

    def test_unpacking_defect_is_fixed(self):
        source = inspect.getsource(r36.evaluate)
        self.assertIn("trajectory_contact, trajectory_action = [], []", source)
        self.assertNotIn("trajectory_contact, trajectory_action = [], [], []", source)

    def test_attempt_marker_follows_preflight(self):
        source = inspect.getsource(r36.evaluate)
        self.assertLess(source.index("load_runtime"), source.index("_create_marker"))
        self.assertLess(source.index("make_env"), source.index("_create_marker"))
        self.assertLess(source.index("executor_instance"), source.index("_create_marker"))
        self.assertLess(
            source.index("trajectory_contact, trajectory_action = [], []"),
            source.index("_create_marker"),
        )

    def test_R34_confirmation_remains_primary_record(self):
        value = r36.protocol()
        self.assertFalse(value["confirmation_result_replaced"])
        self.assertEqual(value["parent_confirmation_result"]["acquired_goals"], 7)
        self.assertEqual(value["parent_confirmation_result"]["goals"], 9)
        self.assertEqual(
            value["claim_level"],
            "posthoc_outcome_selected_extended_budget_diagnostic_only",
        )


if __name__ == "__main__":
    unittest.main()
