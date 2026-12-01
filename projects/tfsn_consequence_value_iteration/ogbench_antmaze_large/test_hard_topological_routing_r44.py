#!/usr/bin/env python3

from __future__ import annotations

import unittest

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    hard_topological_routing_r44 as r44,
)


class HardTopologicalRoutingR44Test(unittest.TestCase):
    def test_terminal_cells_are_dead_ends_or_orthogonal_corners(self):
        maze = np.asarray([
            [1, 1, 1, 1, 1, 1],
            [1, 0, 0, 0, 0, 1],
            [1, 0, 1, 1, 0, 1],
            [1, 0, 0, 1, 0, 1],
            [1, 1, 0, 1, 0, 1],
            [1, 1, 1, 1, 1, 1],
        ], np.int8)
        rows = r44.terminal_cells(maze)
        kinds = {tuple(row["ij"]): row["topology"] for row in rows}
        self.assertEqual(kinds[(3, 1)], "corner")
        self.assertEqual(kinds[(4, 2)], "dead_end")
        self.assertEqual(kinds[(4, 4)], "dead_end")
        self.assertNotIn((1, 2), kinds)

    def test_protocol_freezes_bidirectional_hard_panel(self):
        protocol = r44.load_protocol()
        self.assertEqual(protocol["panel"]["base_routes"], 20)
        self.assertEqual(protocol["panel"]["directions_per_base_route"], 2)
        self.assertEqual(protocol["panel"]["tasks"], 40)
        self.assertFalse(protocol["panel"]["native_ogbench_task_rows_loaded"])
        self.assertFalse(
            protocol["panel"]["native_ogbench_task_coordinates_loaded"]
        )
        self.assertFalse(protocol["panel"]["sealed_hidden_goal_panel_loaded"])
        self.assertIn(
            "detour_gap", protocol["panel"]["selection_rule"]
        )

    def test_development_gate_is_paired_win_count(self):
        protocol = r44.load_protocol()
        self.assertEqual(
            protocol["inference"]["development_gate"],
            "R40_only_paired_successes_at_least_direct_XY_only_paired_successes_over_all_160_episodes",
        )


if __name__ == "__main__":
    unittest.main()
