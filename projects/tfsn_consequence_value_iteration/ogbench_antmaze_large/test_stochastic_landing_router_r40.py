import unittest

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    stochastic_landing_router_r40 as r40,
)


class ExplicitUnsupportedR40Tests(unittest.TestCase):
    def test_only_r39_negligibility_check_may_fail(self):
        report = {
            "passed": False,
            "checks": {
                "all_probability_mass_accounted": True,
                "computationally_truncated_mass_is_negligible": False,
                "inverted_mass_is_separate_from_computational_truncation": True,
                "native_task_rows_loaded": False,
                "sealed_hidden_goal_panel_loaded": False,
            },
        }
        checks = r40._validate_r39_failure(report)
        self.assertTrue(all(checks.values()))

    def test_another_r39_failure_cannot_be_adopted(self):
        report = {
            "passed": False,
            "checks": {
                "all_probability_mass_accounted": False,
                "computationally_truncated_mass_is_negligible": False,
                "native_task_rows_loaded": False,
                "sealed_hidden_goal_panel_loaded": False,
            },
        }
        checks = r40._validate_r39_failure(report)
        self.assertFalse(checks["all_other_R39_transition_checks_passed"])
        self.assertFalse(checks["all_probability_mass_was_accounted"])

    def test_protocol_declares_conservative_not_true_zero(self):
        protocol = r40.load_protocol()
        self.assertEqual(
            protocol["unsupported_endpoint_semantics"],
            "explicit_absorbing_zero_value_state_conservative_not_true",
        )
        self.assertFalse(protocol["renormalize_represented_mass"])


if __name__ == "__main__":
    unittest.main()
