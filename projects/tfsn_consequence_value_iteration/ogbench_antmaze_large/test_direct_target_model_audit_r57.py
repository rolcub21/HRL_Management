#!/usr/bin/env python3

import json
import unittest

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    direct_target_model_audit_r57 as r57,
)


class DirectTargetModelAuditR57Test(unittest.TestCase):
    def test_protocol_freezes_direct_target_population(self):
        protocol = json.loads(r57.PROTOCOL.read_text())
        self.assertEqual(protocol["panel"]["tasks"], 40)
        self.assertEqual(protocol["panel"]["episodes_per_task"], 4)
        self.assertEqual(protocol["execution"]["commands_per_episode"], 10)
        self.assertEqual(protocol["execution"]["fixed_command_duration"], 100)
        self.assertIn("every_exact_final_target_command", protocol["command_population"])
        self.assertIsNone(protocol["acceptance_gate"])

    def test_distribution_ignores_nonfinite_values(self):
        value = r57.distribution(np.asarray([1.0, 2.0, np.nan]))
        self.assertEqual(value["count"], 2)
        self.assertEqual(value["mean"], 1.5)

    def test_correlation_requires_variation(self):
        self.assertIsNone(r57.correlation(np.ones(3), np.arange(3)))
        self.assertAlmostEqual(
            r57.correlation(np.arange(3), np.arange(3)), 1.0
        )

    def test_original_direct_outcomes_uses_episode_keys(self):
        summary = {
            "rows": [{
                "task_id": 2,
                "episodes": [{
                    "episode": 3,
                    "direct_XY": {"success": True},
                }],
            }]
        }
        self.assertEqual(r57.original_direct_outcomes(summary), {(2, 3): True})


if __name__ == "__main__":
    unittest.main()
