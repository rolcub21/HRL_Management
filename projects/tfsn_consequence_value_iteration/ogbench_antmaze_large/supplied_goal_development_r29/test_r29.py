from __future__ import annotations

import json
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent


class R29ProtocolTest(unittest.TestCase):
    def setUp(self):
        self.protocol = json.loads((HERE / "protocol.json").read_text())

    def test_horizon_is_derived(self):
        execution = self.protocol["execution"]
        self.assertEqual(
            execution["commands_per_episode"],
            execution["primitive_steps_per_episode"]
            // execution["fixed_command_duration"],
        )

    def test_panel_has_no_distance_filter(self):
        panel = self.protocol["panel"]
        self.assertIn("no_rejection_or_distance_filter", panel["selection_rule"])
        self.assertFalse(panel["native_ogbench_evaluation_goals_loaded"])

    def test_supplied_goal_correction_scope_is_exact(self):
        correction = self.protocol["online_correction"]
        self.assertEqual(
            correction["hub_route_level"],
            "inactive_because_supplied_goal_evaluation_has_no_acquisition_hub_selection",
        )
        self.assertEqual(
            correction["return_route_level"], "not_part_of_frozen_R74"
        )

    def test_latent_radius_is_not_claimed(self):
        names = {
            row["name"] for row in self.protocol["declared_deviations"]
        }
        self.assertIn("latent_radius_revision_pending", names)
        self.assertFalse(
            self.protocol["execution"]["success_radius_read_by_planner"]
        )


if __name__ == "__main__":
    unittest.main()
