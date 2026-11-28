from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .learned_executor import (
    LearnedPushExecutor,
    command_screen_metrics,
    frozen_gate_checks,
    maximum_pairwise_displacement,
    training_attempt_summary,
)


class LearnedExecutorScreenTests(unittest.TestCase):
    def test_maximum_pairwise_displacement_uses_full_window(self):
        points = np.asarray(
            [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [-0.01, 0.0, 0.0]]
        )
        self.assertAlmostEqual(maximum_pairwise_displacement(points), 0.02)

    def test_success_and_lost_block_are_independent(self):
        goal = np.asarray([1.0, 1.0, 0.42])
        achieved = np.repeat(goal[None], 100, axis=0)
        achieved[50, 2] = 0.30
        result = command_screen_metrics(
            achieved,
            np.zeros(100, dtype=bool),
            goal,
            success_radius=0.05,
            lost_drop=0.05,
            contact_window=10,
            maximum_stuck_motion=0.01,
        )
        self.assertTrue(result["success"])
        self.assertTrue(result["lost_block"])
        self.assertFalse(result["stuck_against_gripper"])

    def test_stuck_requires_failure_contact_and_low_motion(self):
        goal = np.asarray([1.0, 1.0, 0.42])
        achieved = np.repeat(np.asarray([[1.2, 1.2, 0.42]]), 100, axis=0)
        contacts = np.zeros(100, dtype=bool)
        contacts[-10:] = True
        result = command_screen_metrics(
            achieved,
            contacts,
            goal,
            success_radius=0.05,
            lost_drop=0.05,
            contact_window=10,
            maximum_stuck_motion=0.01,
        )
        self.assertFalse(result["success"])
        self.assertTrue(result["stuck_against_gripper"])

        achieved[-1, 0] += 0.02
        moving = command_screen_metrics(
            achieved,
            contacts,
            goal,
            success_radius=0.05,
            lost_drop=0.05,
            contact_window=10,
            maximum_stuck_motion=0.01,
        )
        self.assertFalse(moving["stuck_against_gripper"])

    def test_frozen_gate_requires_absolute_and_chained_control(self):
        config = {
            "minimum_first_command_contact_rate": 0.80,
            "maximum_catastrophic_chain_rate": 0.05,
            "screen_environment_steps": 51_200,
        }
        passing = frozen_gate_checks(
            first_rate=0.80,
            second_rate=0.80,
            catastrophic_rate=0.05,
            screen_steps=51_200,
            training_steps=3_000_000,
            config=config,
        )
        self.assertTrue(all(passing.values()))
        self.assertFalse(frozen_gate_checks(
            first_rate=0.90,
            second_rate=0.89,
            catastrophic_rate=0.0,
            screen_steps=51_200,
            training_steps=3_000_000,
            config=config,
        )["second_command_contact_rate_no_worse_than_first"])
        self.assertFalse(frozen_gate_checks(
            first_rate=0.79,
            second_rate=0.79,
            catastrophic_rate=0.0,
            screen_steps=51_200,
            training_steps=3_000_000,
            config=config,
        )["first_command_contact_rate_at_least_absolute_floor"])

    def test_two_dimensional_target_uses_frozen_goal_plane(self):
        executor = LearnedPushExecutor.__new__(LearnedPushExecutor)
        executor.goal_plane_z_m = 0.42
        executor.target = np.zeros(3, dtype=np.float32)
        executor.set_target(None, np.asarray([1.1, 1.2]))
        np.testing.assert_allclose(executor.target, [1.1, 1.2, 0.42])
        executor.set_target(None, np.asarray([1.3, 1.4, 0.43]))
        np.testing.assert_allclose(executor.target, [1.3, 1.4, 0.43])

    def test_all_training_attempt_steps_are_summed(self):
        with TemporaryDirectory() as directory:
            attempts = Path(directory) / "attempts"
            attempts.mkdir()
            for index, values in enumerate(((123, 100), (3_000_000, 2_990_000)), 1):
                counter = np.memmap(
                    attempts / f"attempt_{index:04d}_counter.bin",
                    dtype=np.int64,
                    mode="w+",
                    shape=(2,),
                )
                counter[:] = values
                counter.flush()
                del counter
            report = training_attempt_summary({"attempts": attempts})
            self.assertEqual(report["attempt_count"], 2)
            self.assertEqual(
                report["executor_training_environment_steps"], 3_000_123
            )
            self.assertEqual(
                report["executor_training_gradient_batches"], 2_990_100
            )


if __name__ == "__main__":
    unittest.main()
