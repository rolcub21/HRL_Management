import unittest
from types import SimpleNamespace

import numpy as np
import torch

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    r55_double_estimation_target_r67 as r67,
)


class R55DoubleEstimationTargetR67Test(unittest.TestCase):
    def test_selector_and_evaluator_are_separate(self):
        # At node zero, member 0 selects action 0 (.9 > .8), but member 1
        # evaluates that action at .1.  Reversing the pair selects action 1
        # under member 1 (.7 > .1), which member 0 evaluates at .8.
        solver = SimpleNamespace(
            bridge_index=torch.tensor([
                [[[0], [1]], [[0], [1]]],
                [[[0], [1]], [[0], [1]]],
            ], dtype=torch.long),
            bridge_mass=torch.tensor([
                [[[1.0], [1.0]], [[1.0], [1.0]]],
                [[[1.0 / 9.0], [0.875]], [[1.0 / 9.0], [0.875]]],
            ], dtype=torch.float32),
            recorded_index=torch.empty((2, 0, 1), dtype=torch.long),
            recorded_mass=torch.empty((2, 0, 1), dtype=torch.float32),
            recorded_source=torch.empty((0,), dtype=torch.long),
            recorded_endpoint=torch.empty((0,), dtype=torch.long),
            recorded_endpoint_alive=torch.empty((0,), dtype=torch.float32),
            recorded_reliability=torch.empty((0,), dtype=torch.float32),
        )
        solver._endpoint_value = lambda contact, previous, index: (
            contact[index] + (1.0 - contact[index]) * previous[index]
        )
        contact = torch.tensor([0.9, 0.8], dtype=torch.float32)
        previous = torch.zeros(2, dtype=torch.float32)
        forward = r67.cross_evaluated_layer(
            solver, contact, previous, selector=0, evaluator=1
        )
        reverse = r67.cross_evaluated_layer(
            solver, contact, previous, selector=1, evaluator=0
        )
        self.assertAlmostEqual(float(forward[0]), 0.1, places=6)
        self.assertAlmostEqual(float(reverse[0]), 0.8, places=6)

    def test_exact_selector_tie_uses_conservative_evaluator_value(self):
        solver = SimpleNamespace(
            bridge_index=torch.tensor([
                [[[0], [0]]],
                [[[0], [1]]],
            ], dtype=torch.long),
            bridge_mass=torch.tensor([
                [[[1.0], [1.0]]],
                [[[1.0], [1.0]]],
            ], dtype=torch.float32),
            recorded_index=torch.empty((2, 0, 1), dtype=torch.long),
            recorded_mass=torch.empty((2, 0, 1), dtype=torch.float32),
            recorded_source=torch.empty((0,), dtype=torch.long),
            recorded_endpoint=torch.empty((0,), dtype=torch.long),
            recorded_endpoint_alive=torch.empty((0,), dtype=torch.float32),
            recorded_reliability=torch.empty((0,), dtype=torch.float32),
        )
        solver._endpoint_value = lambda contact, previous, index: (
            contact[index] + (1.0 - contact[index]) * previous[index]
        )
        value = r67.cross_evaluated_layer(
            solver,
            torch.tensor([0.8, 0.2], dtype=torch.float32),
            torch.zeros(2),
            selector=0,
            evaluator=1,
        )
        self.assertAlmostEqual(float(value[0]), 0.2, places=6)

    def test_direct_match_reports_proximity_and_suffix(self):
        direct = {
            "task_id": np.asarray([7, 7, 7], np.int16),
            "episode": np.asarray([2, 2, 2], np.int8),
            "command_index": np.asarray([0, 1, 2], np.int8),
            "start_state": np.asarray([
                [0.0, 0.0], [1.1, 1.0], [2.0, 2.0]
            ], np.float32),
            "actual_target_progress_m": np.asarray([1.0, 2.0, 3.0]),
            "actual_endpoint_target_distance_m": np.asarray([3.0, 2.0, 0.0]),
            "actual_endpoint_alive": np.asarray([True, True, True]),
            "actual_any_point_contact": np.asarray([False, False, True]),
        }
        root = np.zeros(29, np.float32)
        root[:2] = [1.0, 1.0]
        row = r67.direct_target_match(
            0, root, 0.6, 0.5, 7, 2, direct
        )
        self.assertTrue(row["proximity_eligible"])
        self.assertEqual(row["matched_direct_command_index"], 1)
        self.assertTrue(row["direct_target_suffix_success"])
        self.assertAlmostEqual(
            row["suffix_success_minus_predicted_target_value"], 0.4
        )

    def test_predeclared_double_reading(self):
        self.assertEqual(
            r67.double_reading(8, 7),
            "double_estimation_sufficient_for_saved_pairwise_comparisons",
        )
        self.assertEqual(
            r67.double_reading(6, 3),
            "double_estimation_contributes_but_is_not_sufficient",
        )
        self.assertEqual(
            r67.double_reading(5, 5),
            "double_estimation_not_supported",
        )


if __name__ == "__main__":
    unittest.main()
