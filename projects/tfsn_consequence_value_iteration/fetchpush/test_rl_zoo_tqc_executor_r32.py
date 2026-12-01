from __future__ import annotations

import inspect
import unittest

from . import rl_zoo_tqc_executor_r32 as r32


class RLZooTQCExecutorR32Tests(unittest.TestCase):
    def test_R31_source_is_hash_pinned_failed_and_recomputed(self):
        value = r32.protocol()
        source = r32.verify_r31_source(value)

        self.assertFalse(source["failed_gate"]["passed"])
        self.assertIsNone(
            source["failed_gate"]["bound_executor_training_environment_steps_E"]
        )
        self.assertEqual(
            source["counts"],
            {
                "chains": 256,
                "first_success": 256,
                "second_success": 255,
                "catastrophic": 2,
                "lost": 2,
                "stuck": 0,
            },
        )
        false_checks = sorted(
            key
            for key, passed in source["failed_gate"]["checks"].items()
            if passed is False
        )
        self.assertEqual(false_checks, ["second_command_no_worse_than_first"])
        self.assertEqual(
            source["record"]["checkpoint_sha256"],
            "80243e11c5de63738469a3a82028bf5de036e16f276ba7c1c48213b2a04c6fd9",
        )

    def test_noninferiority_boundary_allows_12_and_rejects_13(self):
        base_counts = {
            "chains": 256,
            "first_success": 256,
            "second_success": 244,
            "catastrophic": 0,
        }
        checks = r32._integer_threshold_checks(base_counts)
        self.assertTrue(
            checks["second_command_within_five_point_noninferiority_margin"]
        )
        too_large = {**base_counts, "second_success": 243}
        self.assertFalse(
            r32._integer_threshold_checks(too_large)[
                "second_command_within_five_point_noninferiority_margin"
            ]
        )

    def test_R31_observed_one_miss_would_not_fail_corrected_rule(self):
        counts = {
            "chains": 256,
            "first_success": 256,
            "second_success": 255,
            "catastrophic": 2,
        }
        self.assertTrue(all(r32._integer_threshold_checks(counts).values()))

    def test_first_floor_and_catastrophe_ceiling_are_unchanged(self):
        boundary = {
            "chains": 256,
            "first_success": 205,
            "second_success": 193,
            "catastrophic": 25,
        }
        self.assertTrue(all(r32._integer_threshold_checks(boundary).values()))
        first_fail = {**boundary, "first_success": 204, "second_success": 192}
        self.assertFalse(
            r32._integer_threshold_checks(first_fail)[
                "first_command_at_least_four_fifths"
            ]
        )
        catastrophe_fail = {**boundary, "catastrophic": 26}
        checks = r32._integer_threshold_checks(catastrophe_fail)
        self.assertFalse(
            checks["catastrophe_at_most_R31_reference_plus_one_twentieth"]
        )
        self.assertFalse(checks["catastrophe_count_at_most_25"])
        with self.assertRaises(ValueError):
            r32._integer_threshold_checks({**boundary, "chains": 255})

    def test_gate_and_fresh_seeds_are_frozen_before_new_data(self):
        value = r32.protocol()
        gate = value["corrected_gate"]
        fresh = value["fresh_screen_bank"]

        self.assertTrue(gate["frozen_before_R32_bank_generation"])
        self.assertTrue(gate["frozen_before_R32_screen"])
        self.assertTrue(gate["chosen_after_R31_behavior_was_seen"])
        self.assertTrue(
            gate["claim_is_not_untouched_prospective_checkpoint_validation"]
        )
        self.assertEqual(
            gate["second_command_noninferiority_margin_fraction"], [1, 20]
        )
        self.assertEqual(
            gate["second_command_integer_test"], "20 * (S1 - S2) <= 256"
        )
        self.assertEqual(fresh["start_seed_range_inclusive"], [20054001, 20054256])
        self.assertEqual(fresh["goal_seed_range_inclusive"], [20055001, 20055512])
        self.assertGreater(fresh["start_seed"], 20052512)
        self.assertEqual(fresh["simulator_resets"], 768)
        self.assertEqual(fresh["primitive_environment_steps"], 0)

    def test_R32_has_no_training_path_or_scripted_rerun(self):
        value = r32.protocol()
        main_source = inspect.getsource(r32.main)
        prepare_source = inspect.getsource(r32.prepare)
        screen_source = inspect.getsource(r32.screen_candidate)

        self.assertNotIn('"train"', main_source)
        self.assertNotIn("screen_positive_control", main_source)
        self.assertNotIn("train(", prepare_source)
        self.assertNotIn("screen_candidate", prepare_source)
        self.assertIn("TQCPushExecutor(record, device=\"cpu\")", screen_source)
        self.assertEqual(
            value["screen_execution"]["checkpoint_training_or_finetuning_steps"],
            0,
        )
        self.assertFalse(
            value["screen_execution"]["scripted_positive_control_rerun"]
        )

    def test_budget_binds_source_training_only_on_R32_pass(self):
        value = r32.protocol()
        budget = value["budget_semantics"]
        handoff = value["tfsn_handoff_if_passed"]

        self.assertIsNone(budget["primary_E_before_R32_gate"])
        self.assertEqual(budget["R32_executor_training_environment_steps"], 0)
        self.assertEqual(
            budget["source_checkpoint_training_environment_steps"], 1_000_000
        )
        self.assertEqual(budget["primary_E_if_R32_gate_passes"], 1_000_000)
        self.assertIsNone(budget["primary_E_if_R32_gate_fails"])
        self.assertTrue(budget["R31_gate_remains_failed_in_both_cases"])
        self.assertTrue(handoff["method_revision"].endswith("_r33"))
        self.assertEqual(handoff["preparation_commands"], 36_000)
        self.assertEqual(handoff["preparation_environment_steps"], 3_600_000)
        self.assertEqual(handoff["task_time_gradient_updates"], 0)
        self.assertEqual(handoff["mega_fetchpush_primary_environment_steps"], 4_600_000)
        self.assertFalse(handoff["fetchpush_efficiency_claim_permitted"])

    def test_gate_verifier_recomputes_raw_rows_and_checks(self):
        source = inspect.getsource(r32.verify_candidate_gate)
        self.assertIn("_count_screen(screen)", source)
        self.assertIn("_candidate_gate_checks(", source)
        self.assertIn('gate.get("candidate_counts") == counts', source)
        self.assertIn('gate.get("candidate_rates") == _candidate_rates(counts)', source)
        self.assertIn('gate.get("checks") == recomputed', source)
        self.assertIn("binding_recomputed", source)


if __name__ == "__main__":
    unittest.main()
