from __future__ import annotations

import inspect
import json
import unittest

from . import rl_zoo_tqc_confirmation_r34 as r34


class RLZooTQCConfirmationR34Tests(unittest.TestCase):
    def test_handoff_is_the_passing_fresh_R32_gate_before_R33(self):
        value, checks = r34.verify_handoff()
        gate = json.loads(r34.resolve(value["r32_gate"]).read_text())

        self.assertTrue(all(checks.values()))
        self.assertTrue(gate["passed"])
        self.assertTrue(gate["source_R31_gate_remains_failed"])
        self.assertEqual(
            gate["candidate_counts"],
            {
                "chains": 256,
                "first_success": 255,
                "second_success": 248,
                "catastrophic": 7,
                "lost": 7,
                "stuck": 0,
            },
        )
        chronology = value["executor_acceptance_chronology"]
        self.assertTrue(chronology["r32_protocol_frozen_before_bank_generation"])
        self.assertTrue(chronology["r32_gate_passed_before_r33_protocol_and_preparation"])

    def test_confirmation_is_fresh_matched_and_frozen_before_outcomes(self):
        value = r34.protocol()
        panel = value["confirmation_panel"]

        self.assertEqual(value["goal_count"], 9)
        self.assertEqual(value["episodes_per_goal"], 8)
        self.assertNotEqual(
            value["confirmation_goal_seed"], value["development_goal_seed"]
        )
        self.assertNotEqual(
            value["confirmation_reset_seed"], value["development_reset_seed"]
        )
        self.assertFalse(value["confirmation_outcomes_accessed_at_freeze"])
        self.assertFalse(panel["selection_outcomes_consulted"])
        self.assertFalse(panel["exact_coordinate_overlap_with_development_permitted"])
        self.assertTrue(
            panel["same_panel_for_TF_SN_MEGA_SGM_and_direct_executor"]
        )
        self.assertEqual(panel["evaluation_attempts"], 1)

    def test_supplied_goal_is_diagnostic_and_must_run_first(self):
        value = r34.protocol()
        self.assertEqual(value["supplied_goal_index_zero_based"], 3)
        self.assertEqual(
            value["supplied_goal_interpretation_frozen_before_diagnostic"],
            {
                "any_success": "development_miss_is_search_limited",
                "no_success": (
                    "development_miss_is_consistent_with_local_execution_or_routing_limit"
                ),
            },
        )
        source = inspect.getsource(r34.evaluate_confirmation)
        self.assertLess(
            source.index('if not paths["supplied_goal3"].is_file()'),
            source.index("freeze_confirmation_panel()"),
        )
        self.assertLess(
            source.index("_create_attempt_marker"),
            source.index("transfer.load_runtime"),
        )

    def test_R33_artifacts_and_primary_budget_are_immutable(self):
        value = r34.protocol()
        self.assertFalse(value["method_changed_after_development"])
        self.assertFalse(value["preparation_changed_after_development"])
        self.assertEqual(value["task_gradient_updates"], 0)
        self.assertEqual(value["primary_environment_step_budget"], 4_600_000)
        self.assertEqual(value["mega_matching_primary_environment_steps"], 4_600_000)
        self.assertFalse(value["fetchpush_efficiency_claim_permitted"])
        self.assertEqual(
            value["executor_checkpoint_sha256"],
            "80243e11c5de63738469a3a82028bf5de036e16f276ba7c1c48213b2a04c6fd9",
        )

    def test_runner_has_no_training_or_preparation_path(self):
        main_source = inspect.getsource(r34.main)
        self.assertNotIn('"train"', main_source)
        self.assertNotIn('"prepare"', main_source)
        self.assertIn('"supplied-goal3"', main_source)
        self.assertIn('"evaluate-confirmation"', main_source)


if __name__ == "__main__":
    unittest.main()
