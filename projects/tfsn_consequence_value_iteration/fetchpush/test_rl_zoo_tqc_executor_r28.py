from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from .rl_zoo_tqc_executor_r28 import (
    SuccessLatchedScriptedPushExecutor,
    protocol,
)
from .rl_zoo_tqc_transfer_r29 import transfer_protocol


class _Inner:
    def __init__(self) -> None:
        self.targets = []
        self.actions = 0

    def set_target(self, _view, target) -> None:
        self.targets.append(np.asarray(target).copy())

    def act(self, _view) -> np.ndarray:
        self.actions += 1
        return np.ones(4, dtype=np.float32)


class RLZooTQCExecutorR28Tests(unittest.TestCase):
    def test_protocol_uses_fresh_seeds_and_unchanged_candidate_gate(self):
        value = protocol()
        self.assertEqual(value["executor_training"]["training_seed"], 20_040_001)
        self.assertEqual(value["chained_screen"]["start_seed"], 20_041_001)
        self.assertEqual(value["chained_screen"]["goal_seed"], 20_042_001)
        self.assertEqual(
            value["chained_screen"]["candidate_gate"],
            {
                "minimum_first_command_goal_success_rate": 0.8,
                "minimum_second_to_first_success_rate_ratio": 1.0,
                "maximum_catastrophic_chain_rate": 0.05,
            },
        )
        self.assertFalse(value["chained_screen"]["candidate_success_latched"])

    def test_control_latches_to_zero_and_resets_only_for_next_target(self):
        controller = SuccessLatchedScriptedPushExecutor.__new__(
            SuccessLatchedScriptedPushExecutor
        )
        controller.inner = _Inner()
        controller.success_radius_m = 0.05
        controller.target = np.zeros(3, dtype=np.float64)
        controller.latched = False
        target = np.asarray([1.0, 2.0, 0.4])
        far = SimpleNamespace(achieved_goal=np.asarray([0.8, 2.0, 0.4]))
        near = SimpleNamespace(achieved_goal=np.asarray([1.03, 2.0, 0.4]))

        controller.set_target(far, target)
        np.testing.assert_array_equal(controller.act(far), np.ones(4))
        np.testing.assert_array_equal(controller.act(near), np.zeros(4))
        np.testing.assert_array_equal(controller.act(far), np.zeros(4))
        self.assertEqual(controller.inner.actions, 1)

        controller.set_target(far, target + np.asarray([0.1, 0.0, 0.0]))
        self.assertFalse(controller.latched)
        np.testing.assert_array_equal(controller.act(far), np.ones(4))
        self.assertEqual(controller.inner.actions, 2)

    def test_transfer_keeps_full_preparation_and_budget(self):
        value = transfer_protocol()
        self.assertEqual(value["preparation_commands_full"], 36_000)
        self.assertEqual(value["fixed_command_duration"], 100)
        self.assertEqual(value["task_gradient_updates"], 0)
        self.assertEqual(value["comparison_total_primary_environment_steps"], 4_600_000)
        self.assertFalse(value["fetchpush_efficiency_claim_permitted"])


if __name__ == "__main__":
    unittest.main()
