from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from .core import (
    RecordedTransitionBank,
    actual_stage_targets,
    boundary_reward,
    compose_action,
    stage_for_checkpoint,
)


HERE = Path(__file__).resolve().parent


class R27ContractsTest(unittest.TestCase):
    def setUp(self):
        self.protocol = json.loads((HERE / "protocol.json").read_text())

    def test_curriculum_is_frozen(self):
        self.assertEqual(
            self.protocol["curriculum"]["sequence_lengths_commands"],
            [2, 4, 8, 10, 20],
        )
        self.assertEqual(stage_for_checkpoint(self.protocol, 1500000), (2, 8))
        self.assertEqual(
            actual_stage_targets(self.protocol),
            [502400, 1008000, 1520000, 2032000, 2544000],
        )

    def test_boundary_reward(self):
        self.assertEqual(boundary_reward([0, 0], [0.3, 0], 0.3), 1.0)
        self.assertEqual(boundary_reward([0, 0], [0.31, 0], 0.3), 0.0)

    def test_action_composition_clips(self):
        actual = compose_action(np.full((2, 8), 0.8), np.full((2, 8), 0.5))
        np.testing.assert_array_equal(actual, np.ones((2, 8), np.float32))

    def test_crl_loss_incompatibility_is_declared(self):
        self.assertIn(
            "new_SAC_residual",
            self.protocol["declared_deviations"][0],
        )

    def test_no_environment_specific_geometry(self):
        self.assertFalse(self.protocol["feasible_goal_bank"]["maze_geometry_used"])
        self.assertIsNone(self.protocol["feasible_goal_bank"]["distance_cutoff"])
        self.assertIsNone(self.protocol["feasible_goal_bank"]["candidate_cap"])

    def test_recorded_bank_uses_exact_nearest_source_and_online_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            artifact = Path(temporary) / "bank.npz"
            sources = np.zeros((2, 29), np.float32)
            sources[1, 0] = 2.0
            np.savez_compressed(
                artifact,
                source_observation=sources,
                target_xy=np.asarray([[1.0, 0.0], [3.0, 0.0]], np.float32),
                reset_xy=np.zeros((1, 2), np.float32),
                source_mean=np.zeros(29, np.float32),
                source_scale=np.ones(29, np.float32),
            )
            bank = RecordedTransitionBank(artifact, online_capacity=2)
            query = np.zeros((1, 29), np.float32)
            np.testing.assert_array_equal(bank.sample_many(query), [[1.0, 0.0]])
            online_source = query.copy()
            online_source[0, 0] = 0.25
            bank.add_many(online_source, [[9.0, 0.0]])
            query[0, 0] = 0.3
            np.testing.assert_array_equal(bank.sample_many(query), [[9.0, 0.0]])


if __name__ == "__main__":
    unittest.main()
