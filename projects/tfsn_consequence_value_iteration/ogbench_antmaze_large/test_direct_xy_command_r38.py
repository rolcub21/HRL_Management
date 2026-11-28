from __future__ import annotations

import unittest

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    direct_xy_command_r38 as r38,
)


class TestDirectXYCommandR38(unittest.TestCase):
    def test_protocol_loads_with_planner_and_full_goal_disabled(self):
        protocol = r38.load_protocol()
        self.assertFalse(protocol["controller"]["planner_used"])
        self.assertFalse(
            protocol["controller"]["full_validation_goal_observation_used"]
        )

    def test_predeclared_reading(self):
        self.assertEqual(
            r38.diagnostic_reading(0.80, 0.44, 0.88), "routing_dominant"
        )
        self.assertEqual(
            r38.diagnostic_reading(0.50, 0.44, 0.88),
            "synthetic_XY_goal_interface_dominant",
        )
        self.assertEqual(
            r38.diagnostic_reading(0.66, 0.44, 0.88),
            "inconclusive_equal_distance",
        )


if __name__ == "__main__":
    unittest.main()
