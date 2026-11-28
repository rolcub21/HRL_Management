from __future__ import annotations

import unittest

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    long_route_paired_r37 as r37,
)


class EuclideanGeodesic:
    def distance(self, points, goal):
        points = np.atleast_2d(np.asarray(points, np.float64))
        goal = np.asarray(goal, np.float64).reshape(2)
        return np.linalg.norm(points - goal[None], axis=1)


class TestLongRoutePairedR37(unittest.TestCase):
    def test_frozen_protocol_loads(self):
        protocol = r37.load_protocol()
        self.assertEqual(protocol["panel"]["tasks"], 5)
        self.assertEqual(
            protocol["execution"]["online_correction_scope"],
            "reset_every_physical_episode",
        )

    def test_panel_selection_is_deterministic_disjoint_and_long_ranked(self):
        observations = np.zeros((80, 29), np.float32)
        observations[:, 0] = np.arange(80, dtype=np.float32)
        observations[:, 1] = np.arange(80, dtype=np.float32) % 7
        kwargs = dict(
            seed=37,
            candidate_pairs=20,
            euclidean_shortlist=8,
            tasks=4,
        )
        first = r37.select_long_route_pairs(
            observations, {0, 1, 2}, EuclideanGeodesic(), **kwargs
        )
        second = r37.select_long_route_pairs(
            observations, {0, 1, 2}, EuclideanGeodesic(), **kwargs
        )
        self.assertEqual(first, second)
        selected = [
            index
            for row in first
            for index in (
                row["start_validation_index"], row["goal_validation_index"]
            )
        ]
        self.assertEqual(len(selected), len(set(selected)))
        self.assertFalse(set(selected) & {0, 1, 2})
        distances = [row["geometry_only_maze_geodesic_m"] for row in first]
        self.assertEqual(distances, sorted(distances, reverse=True))

    def test_progress_annotation_is_signed_and_step_normalized(self):
        commands = [
            {
                "start_xy": [0.0, 0.0],
                "endpoint_xy": [2.0, 0.0],
                "primitive_steps": 100,
            },
            {
                "start_xy": [2.0, 0.0],
                "endpoint_xy": [1.0, 0.0],
                "primitive_steps": 50,
            },
        ]
        result = r37.annotate_progress(
            commands, EuclideanGeodesic(), np.asarray([4.0, 0.0])
        )
        self.assertAlmostEqual(result["signed_geodesic_progress_m"], 1.0)
        self.assertAlmostEqual(
            result["geodesic_progress_per_100_steps_m"], 2.0 / 3.0
        )
        self.assertAlmostEqual(result["negative_progress_command_fraction"], 0.5)

    def test_controller_summary_counts_paired_episodes(self):
        rows = [{
            "task_id": 0,
            "episodes": [
                {
                    "r36": {
                        "success": True,
                        "minimum_distance_m": 0.1,
                        "geodesic_progress_per_100_steps_m": 2.0,
                        "commands": [{"signed_geodesic_progress_m": 1.0}],
                    }
                },
                {
                    "r36": {
                        "success": False,
                        "minimum_distance_m": 1.1,
                        "geodesic_progress_per_100_steps_m": 1.0,
                        "commands": [{"signed_geodesic_progress_m": -1.0}],
                    }
                },
            ],
        }]
        summary = r37.controller_summary(rows, "r36")
        self.assertEqual(summary["episodes"], 2)
        self.assertEqual(summary["success_rate"], 0.5)
        self.assertEqual(summary["mean_geodesic_progress_per_100_steps_m"], 1.5)
        self.assertEqual(summary["negative_progress_command_fraction"], 0.5)


if __name__ == "__main__":
    unittest.main()
