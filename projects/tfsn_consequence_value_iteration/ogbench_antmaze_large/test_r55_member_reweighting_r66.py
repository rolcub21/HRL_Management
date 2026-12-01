import math
import unittest

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.r55_member_reweighting_r66 import (
    diagonal_mixture_log_density,
    diagnostic_reading,
    effective_members,
    normalized_member_weights,
)


class R66MemberReweightingTest(unittest.TestCase):
    def test_single_standard_gaussian_density(self):
        value = diagonal_mixture_log_density(
            np.asarray([1.0]),
            np.asarray([[0.0, 0.0]]),
            np.asarray([[1.0, 1.0]]),
            np.asarray([0.0, 0.0]),
        )
        self.assertAlmostEqual(value, -math.log(2.0 * math.pi), places=12)

    def test_no_evidence_is_uniform(self):
        weight = normalized_member_weights(
            np.empty((0, 3)), tempered=True, members=3
        )
        np.testing.assert_array_equal(weight, np.full(3, 1.0 / 3.0))
        self.assertAlmostEqual(effective_members(weight), 3.0)

    def test_tempering_counts_history_once(self):
        row = np.asarray([[0.0, -1.0, -2.0], [0.0, -1.0, -2.0]])
        tempered = normalized_member_weights(row, tempered=True)
        single = normalized_member_weights(row[:1], tempered=False)
        exact = normalized_member_weights(row, tempered=False)
        np.testing.assert_allclose(tempered, single, rtol=0.0, atol=1e-15)
        self.assertGreater(exact[0], tempered[0])

    def test_reading_uses_predeclared_five_root_counts(self):
        strong = [{
            "tempered_reduces_gap": index < 4,
            "tempered_evidence_induced_pairwise_reversal": index < 4,
            "uniform_mean": {"selected_minus_target_gap": 1.0},
        } for index in range(5)]
        self.assertEqual(
            diagnostic_reading(strong),
            "strong_support_for_prior_landing_member_reweighting",
        )
        unsupported = [{
            "tempered_reduces_gap": False,
            "tempered_evidence_induced_pairwise_reversal": False,
            "uniform_mean": {"selected_minus_target_gap": 1.0},
        } for _ in range(5)]
        self.assertEqual(
            diagnostic_reading(unsupported),
            "prior_landing_member_reweighting_not_supported",
        )


if __name__ == "__main__":
    unittest.main()
