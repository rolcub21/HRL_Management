#!/usr/bin/env python3
"""Static contract tests for the R42 native R40 evaluation."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    native_r40_seed0_r42 as implementation,
)


class NativeR40Seed0R42Test(unittest.TestCase):
    def test_frozen_native_panel_contract(self):
        protocol = implementation.load_protocol()
        self.assertEqual(protocol["panel"]["task_ids"], [1, 2, 3, 4, 5])
        self.assertEqual(protocol["panel"]["episodes_per_task"], 50)
        self.assertEqual(protocol["environment"]["primitive_steps_per_episode"], 1000)
        self.assertEqual(protocol["environment"]["command_duration_primitive_steps"], 100)
        self.assertFalse(protocol["evaluation_independence"]["cross_episode_learning"])
        self.assertTrue(protocol["native_task_rows_already_accessed_before_R42"])
        self.assertFalse(protocol["sealed_hidden_goal_panel_loaded_by_R42"])

    def test_reset_seed_matches_native_panel_rule(self):
        self.assertEqual(implementation.reset_seed(31_000_000, 0, 0), 31_000_000)
        self.assertEqual(implementation.reset_seed(31_000_000, 1, 7), 31_100_010)

    def test_success_censors_incomplete_transition(self):
        planner = SimpleNamespace(
            pending_start=object(),
            pending_command=object(),
            pending_destination=object(),
        )
        implementation.censor_interrupted_command(planner)
        self.assertIsNone(planner.pending_start)
        self.assertIsNone(planner.pending_command)
        self.assertIsNone(planner.pending_destination)


if __name__ == "__main__":
    unittest.main()
