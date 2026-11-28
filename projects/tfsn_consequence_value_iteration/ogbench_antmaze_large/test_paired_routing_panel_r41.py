from __future__ import annotations

import unittest

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    paired_routing_panel_r41 as r41,
)


class FakeGeometry:
    def route_metrics(self, start, goal):
        distance = float(np.linalg.norm(np.asarray(goal) - np.asarray(start)))
        turns = int((int(start[0]) + int(goal[0])) % 7)
        return distance, turns


class PairedRoutingPanelR41Tests(unittest.TestCase):
    def test_frozen_protocol_has_eight_cells_and_two_tests(self):
        protocol = r41.load_protocol()
        self.assertEqual(protocol["panel"]["tasks"], 40)
        self.assertEqual(protocol["panel"]["episodes_per_task"], 4)
        self.assertEqual(len(protocol["inference"]["confirmatory_family"]), 2)

    def test_stratified_draw_is_deterministic_disjoint_and_balanced(self):
        observations = np.zeros((500, 29), np.float32)
        observations[:, 0] = np.arange(500, dtype=np.float32)
        observations[:, 1] = np.arange(500, dtype=np.float32) % 13
        kwargs = dict(
            seed=41,
            candidate_pairs=100,
            length_groups=4,
            tasks_per_cell=3,
        )
        first, first_groups = r41.select_stratified_pairs(
            observations, {0, 1, 2}, FakeGeometry(), **kwargs
        )
        second, second_groups = r41.select_stratified_pairs(
            observations, {0, 1, 2}, FakeGeometry(), **kwargs
        )
        self.assertEqual(first, second)
        self.assertEqual(first_groups, second_groups)
        selected = [
            index
            for row in first
            for index in (
                row["start_validation_index"], row["goal_validation_index"]
            )
        ]
        self.assertEqual(len(first), 24)
        self.assertEqual(len(selected), len(set(selected)))
        self.assertFalse(set(selected) & {0, 1, 2})
        cells = {}
        for row in first:
            key = (row["length_group"], row["turn_stratum"])
            cells[key] = cells.get(key, 0) + 1
        self.assertEqual(len(cells), 8)
        self.assertEqual(set(cells.values()), {3})

    def test_exact_mcnemar_and_holm_are_predeclared_forms(self):
        routed = np.asarray([True] * 8 + [False] * 2)
        direct = np.asarray([False] * 8 + [False] * 2)
        test = r41.exact_mcnemar(routed, direct)
        self.assertEqual(test["R40_only"], 8)
        self.assertEqual(test["direct_XY_only"], 0)
        self.assertAlmostEqual(test["exact_two_sided_p_value"], 0.0078125)
        family = {
            "overall": test,
            "hard_q4": {**test, "exact_two_sided_p_value": 0.04},
        }
        adjusted = r41.holm_bonferroni(family, 0.05)
        self.assertTrue(adjusted["overall"]["Holm_rejected"])
        self.assertTrue(adjusted["hard_q4"]["Holm_rejected"])

    def test_zero_discordance_is_not_significant(self):
        outcome = np.asarray([True, False, True, False])
        test = r41.exact_mcnemar(outcome, outcome)
        self.assertEqual(test["discordant_pairs"], 0)
        self.assertEqual(test["exact_two_sided_p_value"], 1.0)


if __name__ == "__main__":
    unittest.main()
