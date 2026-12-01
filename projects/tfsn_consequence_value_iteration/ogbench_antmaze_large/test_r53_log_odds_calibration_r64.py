#!/usr/bin/env python3
"""Static tests for the frozen R64 calibration counterfactual."""

from __future__ import annotations

import unittest

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    r53_log_odds_calibration_r64 as r64,
)


class R53LogOddsCalibrationR64Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = r64.load_protocol()

    def test_R63_global_branch_is_frozen(self):
        result = self.protocol["R63_result"]
        self.assertEqual(
            result["predeclared_branch"],
            "global_miscalibration_calibrate_from_preparation",
        )
        self.assertFalse(result["same_scale_support"])

    def test_calibration_has_one_global_parameter(self):
        calibration = self.protocol["calibration"]
        self.assertEqual(calibration["family"], "single_log_odds_intercept")
        self.assertFalse(calibration["feature_or_command_specific_parameters"])
        self.assertFalse(calibration["native_rows_used_to_fit"])
        self.assertFalse(calibration["R59_rows_used_to_fit"])

    def test_log_odds_map_is_monotone(self):
        probability = np.asarray([0.0, 0.01, 0.1, 0.5, 1.0])
        calibrated = r64.calibrate_probability(probability, 2.0)
        self.assertTrue(np.all(np.diff(calibrated) >= 0.0))
        self.assertEqual(float(calibrated[0]), 0.0)
        self.assertEqual(float(calibrated[-1]), 1.0)

    def test_intercept_matches_observed_count(self):
        probability = np.asarray([0.05, 0.1, 0.2, 0.3])
        label = np.asarray([False, False, True, True])
        fit = r64.fit_log_odds_intercept(probability, label)
        calibrated = r64.calibrate_probability(probability, fit["alpha"])
        self.assertAlmostEqual(float(calibrated.sum()), 2.0, places=10)

    def test_mass_calibration_preserves_identity_and_unsupported(self):
        live = np.asarray([[[0.3, 0.5]], [[0.1, 0.6]]])
        dead = np.asarray([[0.1], [0.2]])
        unsupported = np.asarray([[0.1], [0.1]])
        calibrated_live, calibrated_dead = r64.calibrate_live_distribution(
            live, dead, unsupported, 2.0
        )
        total = calibrated_live.sum(axis=-1) + calibrated_dead + unsupported
        self.assertTrue(np.allclose(total, 1.0))
        self.assertTrue(np.all(calibrated_dead >= dead))

    def test_gate_matches_R59_seven_of_eight_reference(self):
        gate = self.protocol["predeclared_gate"]
        self.assertIn("7_of_8", gate["reference"])
        self.assertIn("at_least_7_of_8", gate["pass"])
        self.assertTrue(gate["success_rate_is_not_estimated"])

    def test_counterfactual_does_not_change_deployed_planner(self):
        self.assertFalse(self.protocol["model_parameters_changed"])
        self.assertFalse(self.protocol["planner_choices_changed"])
        self.assertFalse(self.protocol["rollouts_performed"])
        self.assertFalse(self.protocol["task_reward_used"])


if __name__ == "__main__":
    unittest.main()
