#!/usr/bin/env python3
"""Static tests for the R61 generic dead-outcome head."""

from __future__ import annotations

import unittest

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    dead_outcome_head_r61 as r61,
)


class DeadOutcomeHeadR61Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = r61.load_protocol()

    def test_protocol_is_offline_and_reward_free(self):
        self.assertFalse(self.protocol["router_changed"])
        self.assertFalse(self.protocol["rollouts_performed"])
        self.assertFalse(self.protocol["task_reward_used"])
        self.assertFalse(
            self.protocol["training_population"]["native_task_rows_used_for_training"]
        )

    def test_label_is_generic_and_censored(self):
        outcome = self.protocol["dead_outcome"]
        self.assertFalse(outcome["orientation_or_torso_rule_used"])
        self.assertIn("next_command", outcome["label"])
        self.assertTrue(outcome["last_command"].startswith("censored"))
        self.assertGreater(outcome["rho_min_m"], 0.0)

    def test_feature_contract(self):
        states = np.zeros((2, 29), np.float32)
        states[:, :2] = [[1.0, 2.0], [3.0, 4.0]]
        commands = np.asarray([[2.0, 4.0], [1.0, 1.0]], np.float32)
        value = r61.features(states, commands)
        self.assertEqual(value.shape, (2, 34))
        np.testing.assert_array_equal(value[:, 29:31], commands)
        np.testing.assert_array_equal(
            value[:, 31:33], commands - states[:, :2]
        )
        np.testing.assert_array_equal(value[:, 33], [3.0, 5.0])

    def test_grouped_split_is_disjoint_and_complete(self):
        group = np.tile(np.arange(20), 3)
        source = np.repeat(np.arange(3), 20)
        train, validation, test, record = r61.grouped_split(
            group, source, 61000
        )
        self.assertFalse(set(train) & set(validation))
        self.assertFalse(set(train) & set(test))
        self.assertFalse(set(validation) & set(test))
        self.assertEqual(
            set(np.concatenate((train, validation, test))), set(range(60))
        )
        self.assertEqual(set(record), {
            "training_groups", "validation_groups", "test_groups"
        })

    def test_rank_auc(self):
        self.assertEqual(r61.rank_auc([0.0, 1.0], [False, True]), 1.0)
        self.assertEqual(r61.rank_auc([1.0, 0.0], [False, True]), 0.0)
        self.assertEqual(r61.rank_auc([0.5, 0.5], [False, True]), 0.5)

    def test_gate_is_strictly_predeclared(self):
        rule = self.protocol["offline_gate"]["adopt_if"]
        self.assertIn("strictly_lower_absolute_calibration_error", rule)
        self.assertIn("strictly_higher_rank_AUC", rule)
        self.assertEqual(
            self.protocol["offline_gate"]["failed_gate"],
            "do_not_integrate_the_head_into_the_router",
        )


if __name__ == "__main__":
    unittest.main()
