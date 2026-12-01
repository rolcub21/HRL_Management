from __future__ import annotations

import unittest

from . import audit_r38_reporting_freeze as reporting


class R38ReportingFreezeTests(unittest.TestCase):
    def test_frozen_results_and_reporting_semantics(self):
        report = reporting.audit()

        self.assertTrue(report["passed"])
        self.assertAlmostEqual(report["frozen_headline_mean"], 7 / 9)
        self.assertAlmostEqual(report["conditional_return_mean"], 0.9812925170068029)
        self.assertAlmostEqual(report["acquisition_window_success_mean"], 0.5462962962962963)
        self.assertFalse(report["acquisition_window_success_is_capacity"])


if __name__ == "__main__":
    unittest.main()
