from __future__ import annotations

import unittest

import numpy as np

from .core import EmpiricalReachBank, actual_checkpoint_steps, command_outcome, policy_observation
from .calibrate_sigma import select_landing_component
from .prepare_bank import derive_bank
from .train import CommandTrace, add_trace_to_replay


class FakeReplay:
    def __init__(self) -> None:
        self.rows = []

    def add(self, *row) -> None:
        self.rows.append(row)


class FakeModel:
    def __init__(self) -> None:
        self.replay_buffer = FakeReplay()


class R24ContractTest(unittest.TestCase):
    def test_landing_mode_is_component_nearest_zero(self):
        estimate = select_landing_component(
            np.asarray([[4.0, 0.0], [0.1, -0.2], [-3.0, 1.0]]),
            np.asarray([[2.0, 2.0], [0.4, 0.6], [1.0, 1.0]]),
        )
        self.assertEqual(estimate["selected_component_index"], 1)
        self.assertAlmostEqual(
            estimate["selected_radial_scale_m"],
            np.sqrt(0.5 * (0.4**2 + 0.6**2)),
        )

    def test_exact_distance_tie_has_predeclared_total_order(self):
        estimate = select_landing_component(
            np.asarray([[1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0]]),
            np.ones((3, 2)),
        )
        # Equal norms are ordered by x, then y, then the original index.
        self.assertEqual(estimate["selected_component_index"], 1)

    def test_policy_observation_preserves_native_and_adds_relative_goal_and_time(self):
        native = np.arange(29, dtype=np.float32)
        result = policy_observation(native, np.asarray([4.0, 5.0]), 25, 100)
        np.testing.assert_array_equal(result[:29], native)
        np.testing.assert_allclose(result[29:31], [4.0, 4.0])
        self.assertEqual(float(result[31]), 0.25)

    def test_outcome_uses_closed_arrival_and_strict_mobility(self):
        self.assertEqual(command_outcome(0.3, 0.3, 0.3), (1.0, 0.0, 0.0))
        self.assertEqual(command_outcome(0.3, 0.3001, 0.3), (1.0, 1.0, 1.0))
        self.assertEqual(command_outcome(0.3001, 1.0, 0.3), (0.0, 1.0, 0.0))

    def test_gate_checkpoint_is_next_complete_physical_batch(self):
        self.assertEqual(actual_checkpoint_steps(500_000, 16, 1000), 512_000)
        self.assertEqual(actual_checkpoint_steps(1_000_000, 16, 1000), 1_008_000)
        self.assertEqual(actual_checkpoint_steps(2_000_000, 16, 1000), 2_000_000)
        self.assertEqual(actual_checkpoint_steps(5_000_000, 16, 1000), 5_008_000)

    def test_training_bank_contains_every_exact_in_trajectory_pair(self):
        observations = np.zeros((7, 29), np.float32)
        observations[:, 0] = np.arange(7)
        terminal = np.asarray([False, False, True, False, False, False, True])
        bank = derive_bank(observations, terminal)
        self.assertEqual(bank["source_observation"].shape, (0, 29))
        self.assertEqual(bank["target_xy"].shape, (0, 2))
        np.testing.assert_array_equal(bank["reset_xy"][:, 0], [0, 3])

    def test_reach_sampler_suppresses_noop_continuously(self):
        sources = np.zeros((2, 29), np.float32)
        sources[1, 1] = 1.0
        targets = np.asarray([[0.0, 0.0], [1.0, 1.0]], np.float32)
        bank = EmpiricalReachBank(sources, targets, sigma=0.2, capacity=3)
        probability = bank.probabilities(np.zeros(29, np.float32))
        self.assertEqual(float(probability[0]), 0.0)
        self.assertEqual(float(probability[1]), 1.0)
        bank.add(np.zeros(29, np.float32), np.asarray([0.5, 0.0]))
        self.assertEqual(bank.size, 3)
        self.assertGreater(float(bank.probabilities(np.zeros(29))[2]), 0.0)

    def test_previously_moving_pair_cannot_become_current_noop(self):
        sources = np.zeros((2, 29), np.float32)
        sources[0, 0] = -1.0
        targets = np.asarray([[0.0, 0.0], [1.0, 0.0]], np.float32)
        bank = EmpiricalReachBank(sources, targets, sigma=0.2)
        probability = bank.probabilities(np.zeros(29, np.float32))
        self.assertEqual(float(probability[0]), 0.0)
        self.assertEqual(float(probability[1]), 1.0)

    def test_delayed_label_is_written_only_at_command_terminal_for_both_copies(self):
        zero = np.zeros(29, np.float32)
        native_before = [zero.copy() for _ in range(3)]
        native_after = [zero.copy() for _ in range(3)]
        native_after[-1][:2] = [1.0, 0.0]
        trace = CommandTrace(
            source=zero.copy(),
            target=np.asarray([2.0, 0.0], np.float32),
            native_before=native_before,
            native_after=native_after,
            replay_action=[np.zeros(8, np.float32) for _ in range(3)],
            endpoint=np.asarray([1.0, 0.0], np.float32),
            endpoint_error=1.0,
            displacement=1.0,
        )
        model = FakeModel()
        self.assertEqual(
            add_trace_to_replay(model, trace, sigma=1.0, next_displacement=2.0, command_steps=3),
            (1.0, 1.0, 1.0),
        )
        self.assertEqual(len(model.replay_buffer.rows), 6)
        rewards = [float(row[3][0]) for row in model.replay_buffer.rows]
        dones = [bool(row[4][0]) for row in model.replay_buffer.rows]
        self.assertEqual(rewards, [0.0, 0.0, 1.0, 0.0, 0.0, 1.0])
        self.assertEqual(dones, [False, False, True, False, False, True])

    def test_initial_random_command_has_only_its_hindsight_copy(self):
        zero = np.zeros(29, np.float32)
        trace = CommandTrace(
            source=zero.copy(),
            target=np.zeros(2, np.float32),
            native_before=[zero.copy() for _ in range(2)],
            native_after=[zero.copy() for _ in range(2)],
            replay_action=[np.zeros(8, np.float32) for _ in range(2)],
            endpoint=np.asarray([0.4, 0.0], np.float32),
            endpoint_error=0.4,
            displacement=0.4,
            original_target_valid=False,
        )
        model = FakeModel()
        add_trace_to_replay(
            model, trace, sigma=0.2, next_displacement=0.4, command_steps=2
        )
        self.assertEqual(len(model.replay_buffer.rows), 2)
        self.assertEqual(float(model.replay_buffer.rows[-1][3][0]), 1.0)


if __name__ == "__main__":
    unittest.main()
