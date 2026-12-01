#!/usr/bin/env python3
"""Static tests for the frozen R63 calibration-source diagnostic."""

from __future__ import annotations

import unittest

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    r53_heldout_calibration_r63 as r63,
)


class R53HeldoutCalibrationR63Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = r63.load_protocol()

    def test_exact_R53_readout_is_unchanged(self):
        readout = self.protocol["R53_readout"]
        self.assertEqual(readout["integration"], "identical_to_R53")
        self.assertFalse(readout["parameters_changed"])
        self.assertFalse(self.protocol["model_parameters_changed"])

    def test_population_is_R47_group_disjoint_validation(self):
        population = self.protocol["population"]
        self.assertEqual(
            population["expected_commands_before_upright_start_filter"], 3600
        )
        self.assertIn("group_disjoint_validation", population["source"])
        self.assertEqual(len(population["phases"]), 3)
        self.assertFalse(population["native_task_commands_loaded"])

    def test_branch_is_frozen_before_predictions(self):
        branch = self.protocol["predeclared_branch"]
        self.assertIn("lower_bound_strictly_above_1", branch["global_miscalibration"])
        self.assertIn("interval_contains_1", branch["selection_specific"])
        self.assertIn("split_ensemble", branch["next_if_selection_specific"])
        self.assertIn("nine_R59_root_decisions", branch["next_if_global"])

    def test_global_branch(self):
        result = r63.classify_branch([1.2, 2.4], 1.9)
        self.assertTrue(result["global_miscalibration"])
        self.assertTrue(result["same_scale_support"])
        self.assertEqual(
            result["predeclared_reading"],
            "global_miscalibration_calibrate_from_preparation",
        )

    def test_selection_specific_branch(self):
        result = r63.classify_branch([0.8, 1.2], 1.9)
        self.assertFalse(result["global_miscalibration"])
        self.assertTrue(result["selection_specific"])
        self.assertEqual(
            result["predeclared_reading"],
            "selection_specific_use_split_ensemble_cross_fitting",
        )

    def test_inconclusive_branch(self):
        result = r63.classify_branch([0.8, 2.1], 1.9)
        self.assertEqual(
            result["predeclared_reading"],
            "inconclusive_do_not_change_router",
        )

    def test_group_bootstrap_is_deterministic(self):
        score = np.asarray([0.01, 0.02, 0.03, 0.04])
        label = np.asarray([False, True, False, True])
        group = np.asarray([1, 1, 2, 2])
        first = r63.grouped_ratio_bootstrap(score, label, group, 100, 63_000)
        second = r63.grouped_ratio_bootstrap(score, label, group, 100, 63_000)
        self.assertEqual(first, second)
        self.assertEqual(first["task_groups"], 2)

    def test_no_router_or_rollout_change(self):
        self.assertFalse(self.protocol["router_changed"])
        self.assertFalse(self.protocol["training_performed"])
        self.assertFalse(self.protocol["rollouts_performed"])
        self.assertFalse(self.protocol["task_reward_used"])


if __name__ == "__main__":
    unittest.main()
