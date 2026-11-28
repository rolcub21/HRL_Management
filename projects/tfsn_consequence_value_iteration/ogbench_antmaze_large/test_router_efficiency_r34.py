from types import SimpleNamespace
import unittest

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.router_efficiency_r34 import (
    MazeVisibilityGeodesic,
    annotate_commands,
    summarize_commands,
)


class RouterEfficiencyR34Test(unittest.TestCase):
    def geometry(self):
        # Outer boundary plus a central obstacle separating the straight line.
        maze = np.ones((5, 5), np.int8)
        maze[1:4, 1:4] = 0
        maze[2, 2] = 1
        return SimpleNamespace(
            maze_map=maze,
            _maze_unit=2.0,
            _offset_x=0.0,
            _offset_y=0.0,
        )

    def test_visibility_geodesic_routes_around_wall(self):
        metric = MazeVisibilityGeodesic(self.geometry())
        source = np.asarray([2.0, 4.0])
        goal = np.asarray([6.0, 4.0])
        distance = float(metric.distance(source[None], goal)[0])
        self.assertGreater(distance, float(np.linalg.norm(source - goal)))
        reverse = float(metric.distance(goal[None], source)[0])
        self.assertAlmostEqual(distance, reverse, places=9)

    def test_annotation_and_summary_are_signed(self):
        metric = MazeVisibilityGeodesic(self.geometry())
        commands = [{
            "primitive_steps": 100,
            "start_xy": [2.0, 4.0],
            "endpoint_xy": [2.0, 6.0],
            "endpoint_displacement_m": 2.0,
            "link_arrived_at_sigma": False,
            "selected_command_distance": 4.0,
        }]
        rows = annotate_commands(commands, metric, np.asarray([6.0, 4.0]), 0.1)
        summary = summarize_commands(rows, tfsn=True)
        self.assertGreater(rows[0]["signed_geodesic_progress_m"], 0.0)
        self.assertEqual(summary["commands"], 1)
        self.assertEqual(summary["recorded_link_arrival_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
