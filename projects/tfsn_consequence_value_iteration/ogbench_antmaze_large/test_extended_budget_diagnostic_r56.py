import unittest

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    extended_budget_diagnostic_r56 as r56,
)


def controller(success, steps):
    return {
        "success": bool(success),
        "primitive_steps_to_goal": steps,
    }


class ExtendedBudgetDiagnosticR56Test(unittest.TestCase):
    def test_protocol_is_nonbenchmark_twenty_command_diagnostic(self):
        protocol = r56.load_protocol()
        execution = protocol["execution"]
        self.assertEqual(execution["commands_per_episode"], 20)
        self.assertEqual(execution["fixed_command_duration"], 100)
        self.assertEqual(execution["primitive_steps_per_episode"], 2000)
        self.assertFalse(execution["canonical_benchmark_budget"])

    def test_success_by_ten_uses_primitive_contact_step(self):
        self.assertTrue(r56._by_ten(controller(True, 1000)))
        self.assertFalse(r56._by_ten(controller(True, 1001)))
        self.assertFalse(r56._by_ten(controller(False, None)))

    def test_group_summary_counts_only_original_failure_conversions(self):
        rows = [
            ((0, 0), {
                "R40": controller(True, 1500),
                "direct_XY": controller(True, 900),
            }),
            ((0, 1), {
                "R40": controller(True, 800),
                "direct_XY": controller(False, None),
            }),
            ((0, 2), {
                "R40": controller(False, None),
                "direct_XY": controller(True, 1200),
            }),
        ]
        original = {
            (0, 0): (False, True),
            (0, 1): (True, False),
            (0, 2): (False, False),
        }
        summary = r56._group_summary(rows, original)
        self.assertEqual(summary["R56_successes_by_command_10"], 1)
        self.assertEqual(summary["R56_successes_by_command_20"], 2)
        self.assertEqual(summary["original_R55_failure_conversions"], 1)
        self.assertEqual(summary["converted_episode_keys"], [[0, 0]])


if __name__ == "__main__":
    unittest.main()
