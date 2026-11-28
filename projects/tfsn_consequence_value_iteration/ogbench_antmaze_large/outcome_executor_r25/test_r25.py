from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np

from .train import (
    CommandTrace,
    add_trace_to_replay,
    potential,
    potential_shaping_rewards,
)


class FakeReplay:
    def __init__(self) -> None:
        self.rows = []

    def add(self, *row) -> None:
        self.rows.append(row)


class FakeModel:
    def __init__(self) -> None:
        self.replay_buffer = FakeReplay()


def native(x: float, y: float) -> np.ndarray:
    value = np.zeros(29, np.float32)
    value[:2] = [x, y]
    return value


class R25ContractTest(unittest.TestCase):
    def test_potential_uses_goal_error_in_sigma_units(self):
        self.assertEqual(potential(native(3.0, 4.0), np.zeros(2), 1.0), -5.0)
        self.assertEqual(potential(native(3.0, 4.0), np.zeros(2), 0.5), -10.0)

    def test_discounted_shaping_return_telescopes_to_fixed_start_offset(self):
        gamma = 0.991
        target = np.asarray([4.0, 0.0])
        before_a = [native(0.0, 0.0), native(1.0, 0.0), native(2.0, 0.0)]
        after_a = [native(1.0, 0.0), native(2.0, 0.0), native(3.0, 0.0)]
        before_b = [native(0.0, 0.0), native(-2.0, 1.0), native(8.0, -3.0)]
        after_b = [native(-2.0, 1.0), native(8.0, -3.0), native(-5.0, 7.0)]
        returns = []
        for before, after in ((before_a, after_a), (before_b, after_b)):
            reward = potential_shaping_rewards(
                before, after, target, sigma=0.5, gamma=gamma
            )
            returns.append(float(np.dot(gamma ** np.arange(len(reward)), reward)))
        expected = -potential(before_a[0], target, sigma=0.5)
        self.assertAlmostEqual(returns[0], expected, places=10)
        self.assertAlmostEqual(returns[1], expected, places=10)

    def test_terminal_successor_potential_is_zero_not_physical_endpoint(self):
        target = np.asarray([1.0, 0.0])
        reward = potential_shaping_rewards(
            [native(0.0, 0.0)],
            [native(100.0, 0.0)],
            target,
            sigma=0.5,
            gamma=0.991,
        )
        self.assertEqual(float(reward[0]), 2.0)

    def test_writer_adds_shaping_but_keeps_R24_terminal_outcomes(self):
        trace = CommandTrace(
            source=native(0.0, 0.0),
            target=np.asarray([2.0, 0.0], np.float32),
            native_before=[native(0.0, 0.0), native(0.5, 0.0)],
            native_after=[native(0.5, 0.0), native(1.0, 0.0)],
            replay_action=[np.zeros(8, np.float32) for _ in range(2)],
            endpoint=np.asarray([1.0, 0.0], np.float32),
            endpoint_error=1.0,
            displacement=1.0,
        )
        model = FakeModel()
        outcome = add_trace_to_replay(
            model,
            trace,
            sigma=1.0,
            next_displacement=2.0,
            command_steps=2,
            gamma=0.991,
        )
        self.assertEqual(outcome, (1.0, 1.0, 1.0))
        self.assertEqual(len(model.replay_buffer.rows), 4)
        original_reward = [float(row[3][0]) for row in model.replay_buffer.rows[:2]]
        hindsight_reward = [float(row[3][0]) for row in model.replay_buffer.rows[2:]]
        original_shape = potential_shaping_rewards(
            trace.native_before,
            trace.native_after,
            trace.target,
            1.0,
            0.991,
        )
        hindsight_shape = potential_shaping_rewards(
            trace.native_before,
            trace.native_after,
            trace.endpoint,
            1.0,
            0.991,
        )
        np.testing.assert_allclose(
            original_reward, original_shape + [0.0, 1.0], rtol=1e-6
        )
        np.testing.assert_allclose(
            hindsight_reward, hindsight_shape + [0.0, 1.0], rtol=1e-6
        )
        self.assertEqual(
            [bool(row[4][0]) for row in model.replay_buffer.rows],
            [False, True, False, True],
        )

    def test_protocol_uses_one_discount_and_no_shaping_multiplier(self):
        path = Path(__file__).with_name("protocol.json")
        protocol = json.loads(path.read_text())
        shaping = protocol["potential_based_shaping"]
        self.assertEqual(shaping["discount"], protocol["sac_configuration"]["gamma"])
        self.assertIsNone(shaping["scale_multiplier"])
        self.assertEqual(shaping["terminal_successor_potential"], 0.0)


if __name__ == "__main__":
    unittest.main()
