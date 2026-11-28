from __future__ import annotations

import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    first_arrival_router_r36 as r36,
)


HERE = Path(__file__).resolve().parent


class FirstArrivalBackupTest(unittest.TestCase):
    def test_backup_is_bounded_union_not_sum(self):
        value = r36.first_arrival_backup(
            np.asarray([0.2], np.float32),
            np.asarray([0.5], np.float32),
        )
        self.assertAlmostEqual(float(value[0]), 0.6, places=6)
        self.assertLess(float(value[0]), 0.2 + 0.5)

    def test_repeated_soft_contact_does_not_add_linearly(self):
        first = r36.first_arrival_backup(
            np.asarray([0.2], np.float32),
            np.asarray([0.0], np.float32),
        )
        second = r36.first_arrival_backup(
            np.asarray([0.2], np.float32), first
        )
        self.assertAlmostEqual(float(second[0]), 0.36, places=6)
        self.assertLess(float(second[0]), 0.4)

    def test_graph_backup_matches_hub_failure_continuation(self):
        graph = SimpleNamespace(
            node_count=2,
            source_index=np.asarray([0, 1], np.int32),
            endpoint_index=np.asarray([1, 1], np.int32),
            edge_reliability=np.asarray([0.5, 1.0], np.float32),
        )
        targets = np.asarray([[0], [1]], np.int32)
        weights = np.zeros((2, 1), np.float32)
        field = np.asarray([0.0, 1.0], np.float32)
        values, coverage = r36.first_arrival_graph_values(
            graph, targets, weights, field, horizon=2
        )
        self.assertAlmostEqual(float(values[1, 0]), 0.5, places=6)
        self.assertAlmostEqual(float(values[2, 0]), 0.75, places=6)
        self.assertLessEqual(float(values.max()), 1.0)
        self.assertLessEqual(coverage[-1]["maximum"], 1.0)


class R36ProtocolTest(unittest.TestCase):
    def setUp(self):
        self.protocol = json.loads(
            (HERE / "FIRST_ARRIVAL_ROUTER_PROTOCOL_R36.json").read_text()
        )

    def test_only_backup_changes(self):
        self.assertEqual(
            self.protocol["changed_component"], "routing_Bellman_backup_only"
        )
        unchanged = self.protocol["unchanged_components"]
        self.assertEqual(
            unchanged["candidate_commands"],
            "R29_exact_recorded_and_model_bridge_candidates",
        )
        self.assertEqual(unchanged["maze_geometry_planner_role"], "none")

    def test_horizon_is_formula_derived(self):
        execution = self.protocol["execution"]
        self.assertEqual(
            execution["commands_per_episode"],
            execution["primitive_steps_per_episode"]
            // execution["fixed_command_duration"],
        )

    def test_native_panel_status_is_explicit(self):
        self.assertTrue(
            self.protocol["native_evaluation_panel_accessed_before_revision"]
        )
        self.assertFalse(self.protocol["native_task_rows_loaded_by_r36"])


if __name__ == "__main__":
    unittest.main()
