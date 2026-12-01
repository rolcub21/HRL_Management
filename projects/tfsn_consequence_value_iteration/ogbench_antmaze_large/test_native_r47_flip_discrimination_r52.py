#!/usr/bin/env python3
"""Static tests for the R52 unconditioned flip-risk audit."""

from __future__ import annotations

import unittest

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    native_r47_flip_discrimination_r52 as r52,
)


class NativeR47FlipDiscriminationR52Test(unittest.TestCase):
    def test_protocol_freezes_unconditioned_populations(self):
        protocol, _r49, tasks = r52.load_contract()
        self.assertEqual(sum(len(row["episodes"]) for row in tasks), 250)
        self.assertIn("all_1559", protocol["population"])
        self.assertIn("start_state_is_upright", protocol["primary_population"])
        self.assertIn("no_posthoc_threshold", protocol["discrimination"])

    def test_rank_auc_is_one_for_perfect_order_and_half_for_ties(self):
        self.assertEqual(
            r52.rank_auc(np.asarray([0.1, 0.2, 0.8, 0.9]),
                         np.asarray([0, 0, 1, 1])),
            1.0,
        )
        self.assertEqual(
            r52.rank_auc(np.ones(4), np.asarray([0, 0, 1, 1])),
            0.5,
        )

    def test_population_summary_reports_calibration_and_member_zeros(self):
        score = np.asarray([0.1, 0.2, 0.8, 0.9])
        members = np.stack((score, score), axis=1)
        members[0, 0] = 0.0
        result = r52.population_summary(
            members.mean(axis=1), members, np.asarray([0, 0, 1, 1])
        )
        self.assertEqual(result["commands"], 4)
        self.assertEqual(result["observed_inversions"], 2)
        self.assertEqual(
            result["commands_with_any_member_at_float32_epsilon_or_below"], 1
        )
        self.assertEqual(len(result["calibration_bins"]), 4)


if __name__ == "__main__":
    unittest.main()
