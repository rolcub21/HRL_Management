#!/usr/bin/env python3
"""Static contract tests for the posthoc R49 seed-0 failure audit."""

from __future__ import annotations

import unittest

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    native_r47_failure_audit_r50 as r50,
)


def episode(success: bool, inversion: float, minimum: float) -> dict:
    return {
        "success": success,
        "minimum_goal_distance_m": minimum,
        "selected_command_landing_calibration": {
            "observed_inversion_rate": inversion,
        },
    }


class NativeR47FailureAuditR50Test(unittest.TestCase):
    def test_protocol_is_posthoc_seed0_only(self):
        protocol = r50.load_protocol()
        self.assertEqual(protocol["preparation_seed"], 0)
        self.assertEqual(protocol["expected_episodes"], 250)
        self.assertEqual(protocol["expected_successes"], 214)
        self.assertEqual(protocol["expected_failures"], 36)
        self.assertTrue(
            protocol["interpretation_constraints"][
                "inversion_affected_is_not_a_causal_label"
            ]
        )
        self.assertTrue(
            protocol["interpretation_constraints"]["no_new_evaluation"]
        )

    def test_failure_partitions_are_mutually_exclusive(self):
        self.assertIsNone(r50.classify_failure(
            episode(True, 0.0, 0.4), landing_sigma=1.4,
            success_radius=0.5,
        ))
        self.assertEqual(
            r50.classify_failure(
                episode(False, 0.1, 0.7), landing_sigma=1.4,
                success_radius=0.5,
            ),
            "inversion_affected",
        )
        self.assertEqual(
            r50.classify_failure(
                episode(False, 0.0, 0.7), landing_sigma=1.4,
                success_radius=0.5,
            ),
            "precision_near_miss_without_observed_inversion",
        )
        self.assertEqual(
            r50.classify_failure(
                episode(False, 0.0, 3.0), landing_sigma=1.4,
                success_radius=0.5,
            ),
            "far_route_failure_without_observed_inversion",
        )

    def test_starting_value_auc_has_probability_semantics(self):
        successes = [{"starting_value": 0.9}, {"starting_value": 0.7}]
        failures = [{"starting_value": 0.8}, {"starting_value": 0.6}]
        self.assertAlmostEqual(r50.score_auc(successes, failures), 0.75)


if __name__ == "__main__":
    unittest.main()
