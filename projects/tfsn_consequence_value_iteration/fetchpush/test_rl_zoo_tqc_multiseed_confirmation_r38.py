from __future__ import annotations

import inspect
import unittest

from . import rl_zoo_tqc_multiseed_confirmation_r38 as r38


class RLZooTQCMultiseedConfirmationR38Tests(unittest.TestCase):
    def test_protocol_freezes_fresh_paired_three_seed_confirmation(self):
        value = r38.protocol()

        self.assertEqual(value["preparation_seeds"], [0, 1, 2])
        self.assertEqual(value["replication_unit"], "TF_SN_preparation_seed")
        self.assertEqual(value["goal_count"], 9)
        self.assertEqual(value["episodes_per_goal"], 8)
        self.assertEqual(value["evaluation_environment_steps_per_preparation_seed"], 14_400)
        self.assertEqual(value["evaluation_environment_steps_all_preparation_seeds"], 43_200)
        self.assertTrue(value["confirmation_panel"]["same_goals_and_reset_rows_for_all_preparation_seeds"])
        self.assertFalse(value["confirmation_panel"]["selection_outcomes_consulted"])
        self.assertTrue(value["previous_evidence_known_at_freeze"]["excluded_from_R38_aggregate"])

    def test_aggregation_and_stopping_rules_are_predeclared(self):
        value = r38.protocol()

        self.assertEqual(
            value["estimands"]["headline"],
            "equal_seed_mean_final_acquisition_rate",
        )
        self.assertEqual(
            value["estimands"]["aggregation"],
            "arithmetic_mean_of_seed_level_estimands_with_equal_weight_per_preparation_seed",
        )
        self.assertFalse(value["estimands"]["confidence_intervals_or_hypothesis_tests"])
        self.assertEqual(value["evaluation_attempts_per_preparation_seed"], 1)
        self.assertTrue(value["all_prespecified_seeds_required"])
        self.assertFalse(value["early_stopping_permitted"])
        self.assertFalse(value["seed_exclusion_or_replacement_permitted"])
        self.assertFalse(value["automatic_rerun_permitted"])

    def test_handoff_pins_three_independent_preparations(self):
        report = r38.verify_handoff()

        self.assertTrue(report["passed"])
        self.assertTrue(report["three_distinct_artifacts_per_type"])
        self.assertEqual(set(report["preparations"]), {"0", "1", "2"})

    def test_r37_validation_accounting_is_corrected_without_continuation(self):
        value = r38.protocol()
        correction = value["R37_execution_validation_accounting_correction"]
        report = r38._verify_accounting_correction(value)

        self.assertEqual(correction["realized_bootstrap_validation_environment_steps"], 700)
        self.assertEqual(correction["realized_total_validation_environment_steps_per_new_seed"], 1_500)
        self.assertFalse(correction["additional_validation_authorized"])
        self.assertEqual(correction["primary_preparation_environment_steps_per_seed_unchanged"], 3_600_000)
        self.assertEqual(report["realized_total_per_new_seed"], 1_500)
        self.assertFalse(report["additional_validation_required"])

    def test_seed_estimands_use_cumulative_acquisition(self):
        rows = [
            {
                "first_contact_episode": 0,
                "successes": [True, False, True, True, True, True, True, True],
                "acquired": True,
                "conditional_return": 6 / 7,
            },
            {
                "first_contact_episode": 4,
                "successes": [False, False, False, False, True, False, True, True],
                "acquired": True,
                "conditional_return": 2 / 3,
            },
            {
                "first_contact_episode": None,
                "successes": [False] * 8,
                "acquired": False,
                "conditional_return": None,
            },
        ]

        estimands = r38._seed_estimands(rows, 8)

        self.assertAlmostEqual(estimands["acquisition_at_1"], 1 / 3)
        self.assertAlmostEqual(estimands["acquisition_at_5"], 2 / 3)
        self.assertAlmostEqual(estimands["acquisition_at_8"], 2 / 3)
        self.assertEqual(estimands["final_acquired_goals"], 2)
        self.assertAlmostEqual(estimands["final_acquisition_rate"], 2 / 3)
        self.assertEqual(estimands["conditional_return_contributing_goals"], 2)

    def test_runner_is_evaluation_only_and_marks_attempt_before_runtime_load(self):
        main_source = inspect.getsource(r38.main)
        evaluation_source = inspect.getsource(r38.evaluate_seed)

        self.assertNotIn('"train"', main_source)
        self.assertNotIn('"prepare"', main_source)
        self.assertLess(
            evaluation_source.index("_create_attempt_marker"),
            evaluation_source.index("transfer.load_runtime"),
        )
        self.assertIn("hidden_goal_accessed_by_planner_executor_or_models", evaluation_source)


if __name__ == "__main__":
    unittest.main()
