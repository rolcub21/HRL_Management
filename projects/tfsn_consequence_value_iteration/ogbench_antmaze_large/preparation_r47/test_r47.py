from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.contract import (
    load_preparation_contract,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r47 import (
    bootstrap_stochastic,
)


HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SEED0 = HERE / "PREPARATION_ROUTING_ALIGNED_PROTOCOL_R47.json"
MULTI = HERE / "PREPARATION_ROUTING_ALIGNED_MULTISEED_PROTOCOL_R47.json"


class RoutingAlignedPreparationTest(unittest.TestCase):
    def test_budget_is_reallocated_not_increased(self):
        for seed, path in ((0, SEED0), (1, MULTI), (2, MULTI)):
            protocol = load_preparation_contract(path, seed)
            budget = protocol["preparation_budget"]
            self.assertEqual(budget["commands"], 36_000)
            self.assertEqual(
                sum(
                    budget[name]["commands"]
                    for name in (
                        "bootstrap", "aligned_acquisition", "aligned_return"
                    )
                ),
                36_000,
            )
            self.assertIn("R40_stochastic", budget[
                "aligned_acquisition"
            ]["behavior"])
            self.assertIn("R40_stochastic", budget[
                "aligned_return"
            ]["behavior"])

    def test_R46_basis_is_pinned_and_decisive(self):
        protocol = json.loads(SEED0.read_text())
        basis = protocol["diagnostic_basis"]
        report_path = ROOT / basis["report"]
        report = json.loads(report_path.read_text())
        diagnostic = report["first_inversion_diagnostic"]
        self.assertEqual(report["episodes_replayed"], 14)
        self.assertTrue(report["all_replays_match_R44_commands_and_endpoints"])
        self.assertEqual(
            diagnostic[
                "during_or_immediately_after_command_wall_crossing_count"
            ],
            13,
        )

    def test_collection_never_uses_geometry_or_reward(self):
        protocol = json.loads(SEED0.read_text())
        self.assertFalse(protocol["alignment_controller"][
            "geometry_visible_to_controller"
        ])
        self.assertFalse(protocol["alignment_controller"][
            "task_reward_visible_to_controller"
        ])
        self.assertFalse(protocol["task_reward_used"])

    def test_absence_facts_are_positive_passing_checks(self):
        checks = bootstrap_stochastic._audit_checks(np.ones((3, 7)))
        self.assertTrue(all(checks.values()))
        self.assertIn("native_task_rows_are_absent", checks)
        self.assertIn("sealed_hidden_goal_panel_is_absent", checks)
        self.assertIn("task_reward_is_unused", checks)

        broken = bootstrap_stochastic._audit_checks(np.zeros((1, 1)))
        self.assertFalse(broken["all_probability_mass_accounted"])


if __name__ == "__main__":
    unittest.main()
