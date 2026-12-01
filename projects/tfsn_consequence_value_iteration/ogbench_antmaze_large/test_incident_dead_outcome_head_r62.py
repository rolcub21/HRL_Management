#!/usr/bin/env python3
"""Static tests for the R62 incident-death head."""

from __future__ import annotations

import unittest

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    incident_dead_outcome_head_r62 as r62,
)


class IncidentDeadOutcomeHeadR62Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = r62.load_protocol()

    def test_only_change_is_live_start_censoring(self):
        self.assertTrue(
            self.protocol["single_change_from_R61"].startswith("censor_rows")
        )
        self.assertEqual(
            self.protocol["training_population"]["split_seed"], 61000
        )

    def test_live_start_is_generic_progress_evidence(self):
        outcome = self.protocol["incident_dead_outcome"]
        self.assertIn("rho_min", outcome["live_start_evidence"])
        self.assertFalse(outcome["orientation_or_torso_rule_used"])
        self.assertTrue(
            outcome["current_command_at_or_below_rho_min"].startswith("censored")
        )

    def test_external_gate_is_exactly_R61_population(self):
        gate = self.protocol["offline_gate"]
        self.assertIn("exact_same_1172", gate["external_population"])
        self.assertIn("exact_same_next_command", gate["external_label"])
        self.assertEqual(len(gate["four_primary_numbers"]), 4)

    def test_tie_keeps_R53(self):
        gate = self.protocol["offline_gate"]
        self.assertTrue(gate["tie_policy"].startswith("a_tie_does_not_pass"))
        self.assertEqual(
            gate["failed_gate"], "do_not_integrate_the_head_into_the_router"
        )

    def test_training_is_reward_free_and_router_unchanged(self):
        self.assertFalse(self.protocol["task_reward_used"])
        self.assertFalse(self.protocol["router_changed"])
        self.assertFalse(self.protocol["rollouts_performed"])
        self.assertFalse(
            self.protocol["training_population"]["native_task_rows_used_for_training"]
        )


if __name__ == "__main__":
    unittest.main()
