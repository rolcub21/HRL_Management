#!/usr/bin/env python3
"""Static contract tests for the frozen R47-on-R44 routing gate."""

from __future__ import annotations

import unittest

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    routing_aligned_gate_r48 as r48,
)


class RoutingAlignedGateR48Test(unittest.TestCase):
    def test_protocol_freezes_the_existing_hard_panel(self):
        protocol = r48.load_protocol()
        self.assertEqual(protocol["panel"]["tasks"], 40)
        self.assertEqual(protocol["panel"]["episodes_per_task"], 4)
        self.assertEqual(protocol["panel"]["paired_episodes"], 160)
        self.assertTrue(protocol["execution"]["paired_reset_seeds"])
        self.assertEqual(
            protocol["execution"]["online_correction_scope"],
            "reset_every_physical_episode",
        )

    def test_tail_threshold_and_gate_were_fixed_before_evaluation(self):
        protocol = r48.load_protocol()
        self.assertEqual(
            protocol["diagnostic"]["extreme_bridge_weight_threshold"], 0.9
        )
        self.assertTrue(protocol["inference"]["fixed_before_outcomes"])
        self.assertTrue(
            protocol["inference"]["direct_replay_must_match_R44"]
        )
        self.assertEqual(
            protocol["inference"]["development_gate"],
            "R47_R40_only_paired_successes_at_least_direct_XY_only_"
            "paired_successes_over_all_160_episodes",
        )

    def test_tail_summary_counts_extreme_and_repeated_bridges(self):
        ordinary = {
            "graph_greedy_continuation": {
                "action_kind": "recorded",
                "extreme_wall_crossing_bridge": False,
                "source_node": 1,
                "destination_node": 2,
                "straight_segment_crosses_wall": False,
            },
            "selected_destination_is_extreme_wall_crossing_bridge": False,
        }
        extreme = {
            "graph_greedy_continuation": {
                "action_kind": "model_bridge",
                "extreme_wall_crossing_bridge": True,
                "source_node": 3,
                "destination_node": 4,
                "straight_segment_crosses_wall": True,
            },
            "selected_destination_is_extreme_wall_crossing_bridge": True,
        }
        episodes = [
            {"R40": {"tail_diagnostic": [ordinary, extreme, extreme]}},
            {"R40": {"tail_diagnostic": [ordinary]}},
        ]
        summary = r48.tail_summary(episodes)
        self.assertEqual(summary["commands"], 4)
        self.assertEqual(summary["graph_greedy_model_bridge_commands"], 2)
        self.assertEqual(
            summary["graph_greedy_extreme_wall_crossing_bridge_commands"], 2
        )
        self.assertEqual(
            summary[
                "live_selected_destination_extreme_wall_crossing_bridge_commands"
            ],
            2,
        )
        self.assertEqual(
            summary["episodes_with_repeated_same_extreme_wall_crossing_bridge"],
            1,
        )


if __name__ == "__main__":
    unittest.main()
