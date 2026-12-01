from __future__ import annotations

import inspect
import json
import unittest

from . import rl_zoo_tqc_transfer_r33 as r33


class RLZooTQCTransferR33Tests(unittest.TestCase):
    def test_transfer_binds_only_the_passing_R32_gate(self):
        value = r33.transfer_protocol()
        binding, record = r33.executor_binding()

        self.assertEqual(
            binding["executor_checkpoint_sha256"],
            "80243e11c5de63738469a3a82028bf5de036e16f276ba7c1c48213b2a04c6fd9",
        )
        self.assertEqual(binding["executor_checkpoint_sha256"], record["checkpoint_sha256"])
        self.assertEqual(binding["executor_training_environment_steps"], 1_000_000)
        self.assertEqual(binding["executor_training_gradient_updates"], 999_900)
        self.assertFalse(
            binding["executor_training_environment_steps_include_development_attempts"]
        )
        self.assertEqual(
            binding["gate_sha256"],
            value["bound_executor"]["R32_gate_sha256"],
        )
        self.assertEqual(
            binding["R31_failed_gate_sha256"],
            value["bound_executor"]["R31_failed_gate_sha256"],
        )

    def test_full_schedule_is_exactly_36000_commands_and_36M_steps(self):
        value = r33.transfer_protocol()
        bootstrap = value["bootstrap_tasks_full"] * value["commands_per_task_full"]
        alignment = (
            2
            * value["alignment_tasks_per_phase_full"]
            * value["commands_per_task_full"]
        )

        self.assertEqual(bootstrap, 24_000)
        self.assertEqual(alignment, 12_000)
        self.assertEqual(bootstrap + alignment, 36_000)
        self.assertEqual(
            value["preparation_commands_full"] * value["fixed_command_duration"],
            3_600_000,
        )
        self.assertEqual(value["task_gradient_updates"], 0)

    def test_result_root_contains_the_completed_preparation(self):
        value = r33.transfer_protocol()
        expected = (
            r33.ROOT
            / "projects/tfsn_consequence_value_iteration/results/fetchpush"
            / value["result_variant"]
        )
        summary_path = expected / "full/preparation_summary.json"
        self.assertTrue(summary_path.is_file())
        summary = json.loads(summary_path.read_text())
        self.assertTrue(summary["ready_for_evaluation"])
        self.assertEqual(summary["rows"], 36_000)
        self.assertEqual(
            summary["rows"] * value["fixed_command_duration"],
            3_600_000,
        )

    def test_frozen_method_constants_match_parent(self):
        value = r33.transfer_protocol()
        self.assertEqual(value["goal_dimension"], 2)
        self.assertEqual(
            value["distance_metric"], "native_euclidean_executor_goal_coordinates"
        )
        self.assertFalse(value["reach_normalized_distance_enabled"])
        self.assertEqual(value["derived_command_horizon"], 2)
        self.assertFalse(value["hidden_goals_accessed_during_preparation"])
        self.assertFalse(value["task_reward_used_during_preparation"])
        self.assertFalse(value["environment_reward_consumed_during_preparation"])
        self.assertFalse(value["confirmation_panel_accessed"])
        self.assertEqual(value["oracle_inputs"], [])

    def test_budget_is_final_executor_plus_preparation_not_development(self):
        value = r33.transfer_protocol()
        self.assertEqual(value["required_final_executor_training_environment_steps_E"], 1_000_000)
        self.assertFalse(
            value["executor_training_environment_steps_include_development_attempts"]
        )
        self.assertEqual(
            value["development_attempt_budget_treatment"],
            "appendix_development_log_not_primary_E",
        )
        self.assertEqual(value["comparison_total_primary_environment_steps"], 4_600_000)
        self.assertEqual(value["mega_fetchpush_primary_environment_steps"], 4_600_000)
        self.assertFalse(value["fetchpush_efficiency_claim_permitted"])

    def test_configure_uses_cpu_checkpoint_without_starting_preparation(self):
        source = inspect.getsource(r33.configure)
        self.assertIn('TQCPushExecutor(record, device="cpu")', source)
        self.assertIn("configure_external_transfer", source)
        self.assertNotIn("prepare(", source)
        self.assertNotIn("evaluate(", source)

    def test_hidden_goal_commands_are_locked_until_complete_preparation(self):
        source = inspect.getsource(r33.main)
        self.assertIn('"freeze-goals"', source)
        self.assertIn('"evaluate"', source)
        self.assertIn("_require_complete_preparation()", source)
        requirement = inspect.getsource(r33._require_complete_preparation)
        self.assertIn("ready_for_hidden_goal_evaluation", requirement)
        self.assertIn("36,000 preparation", requirement)

    def test_budget_report_corrects_historical_all_attempts_field(self):
        r33.configure()
        report = r33._r33_executor_budget_report()
        self.assertFalse(
            report["executor_training_environment_steps_include_all_attempts"]
        )
        self.assertTrue(report["development_attempts_reported_separately"])
        self.assertTrue(report["R31_gate_remains_failed"])
        self.assertEqual(report["checkpoint_adoption_revision"], "R32")
        self.assertEqual(
            report["total_pre_task_training_and_preparation_environment_steps"],
            4_600_000,
        )


if __name__ == "__main__":
    unittest.main()
