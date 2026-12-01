from __future__ import annotations

import inspect
import unittest

from . import rl_zoo_tqc_miss_extension_r35 as r35


class RLZooTQCMissExtensionR35Tests(unittest.TestCase):
    def test_selects_all_and_only_the_two_R34_misses(self):
        value, summary, _panel = r35.verify_parent()
        misses = [
            row["goal_index"] for row in summary["rows"] if not row["acquired"]
        ]
        self.assertEqual(misses, [5, 6])
        self.assertEqual(value["selected_goal_indices_zero_based"], misses)
        self.assertTrue(value["goals_selected_after_R34_outcomes"])

    def test_budget_is_four_times_and_reported_separately(self):
        value = r35.protocol()
        self.assertEqual(value["original_confirmation_episodes_per_goal"], 8)
        self.assertEqual(value["episodes_per_goal"], 32)
        self.assertEqual(value["diagnostic_environment_steps"], 12_800)
        self.assertEqual(value["task_gradient_updates"], 0)
        self.assertEqual(value["executor_training_steps"], 0)
        self.assertEqual(value["consequence_preparation_steps"], 0)
        self.assertEqual(value["primary_environment_step_budget_unchanged"], 4_600_000)
        self.assertTrue(value["diagnostic_interactions_reported_separately"])

    def test_hidden_goals_are_not_oracle_inputs(self):
        value = r35.protocol()
        self.assertEqual(value["oracle_inputs"], [])
        self.assertTrue(value["hidden_goal_visible_to_evaluator"])
        self.assertFalse(value["hidden_goal_visible_to_planner_executor_or_models"])
        source = inspect.getsource(r35.evaluate)
        self.assertIn("TaskFields(planner.sigma, 2)", source)
        self.assertNotIn("SuppliedGoalField", source)

    def test_R34_confirmation_is_not_replaced(self):
        value = r35.protocol()
        self.assertFalse(value["confirmation_result_replaced"])
        self.assertEqual(value["parent_confirmation_result"]["acquired_goals"], 7)
        self.assertEqual(value["parent_confirmation_result"]["goals"], 9)
        self.assertEqual(
            value["claim_level"],
            "posthoc_outcome_selected_extended_budget_diagnostic_only",
        )

    def test_diagnostic_saves_paths_actions_and_catastrophe_metrics(self):
        value = r35.protocol()
        telemetry = value["telemetry"]
        self.assertTrue(all(telemetry.values()))
        source = inspect.getsource(r35.evaluate)
        self.assertIn("achieved_xyz=np.asarray", source)
        self.assertIn("action=np.asarray", source)
        self.assertIn("command_screen_metrics", source)
        self.assertIn("planner_selection", source)


if __name__ == "__main__":
    unittest.main()
