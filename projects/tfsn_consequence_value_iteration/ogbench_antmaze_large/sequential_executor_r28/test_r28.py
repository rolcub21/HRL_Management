from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np

from ..sequential_executor_r27.core import compose_action
from .core import exact_hindsight_residual


HERE = Path(__file__).resolve().parent


class R28ContractsTest(unittest.TestCase):
    def setUp(self):
        self.protocol = json.loads((HERE / "protocol.json").read_text())

    def test_exact_hindsight_residual_reconstructs_extreme_actions(self):
        executed = np.asarray([[1.0] * 8, [-1.0] * 8], np.float32)
        base = np.asarray([[-1.0] * 8, [1.0] * 8], np.float32)
        residual, error = exact_hindsight_residual(executed, base)
        self.assertEqual(float(np.max(np.abs(residual))), 2.0)
        self.assertEqual(error, 0.0)
        np.testing.assert_array_equal(compose_action(base, residual), executed)

    def test_residual_range_is_derived_not_tuned(self):
        learner = self.protocol["learner"]
        self.assertEqual(learner["residual_action_range"], [-2.0, 2.0])
        self.assertIn("difference_of_any_two_actions", learner["residual_range_derivation"])

    def test_hindsight_action_rule_is_explicit(self):
        bank = self.protocol["feasible_goal_bank"]
        self.assertEqual(
            bank["hindsight_action"],
            "executed_action_minus_frozen_CRL_base_action_for_the_relabeled_goal",
        )
        self.assertEqual(
            bank["hindsight_action_reconstruction"],
            "asserted_exact_for_every_replay_transition",
        )

    def test_no_environment_specific_geometry(self):
        bank = self.protocol["feasible_goal_bank"]
        self.assertFalse(bank["maze_geometry_used"])
        self.assertIsNone(bank["distance_cutoff"])
        self.assertIsNone(bank["candidate_cap"])


if __name__ == "__main__":
    unittest.main()
