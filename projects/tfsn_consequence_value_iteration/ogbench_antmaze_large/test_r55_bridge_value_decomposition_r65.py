import unittest

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    r55_bridge_lineage_r60 as r60,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    r55_bridge_value_decomposition_r65 as r65,
)


class BridgeValueDecompositionR65Test(unittest.TestCase):
    def test_batched_kernel_matches_r60_scalar(self):
        starts = np.asarray([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0]])
        commands = np.asarray([[1.0, 1.0], [2.0, 0.0], [0.0, 1.0]])
        source = np.asarray([[0.1, 0.2], [0.8, 0.1]])
        requested = np.asarray([[1.1, 0.9], [1.9, 0.1]])
        outcome = np.asarray([0.2, 0.7, 0.4])
        prior = np.asarray([[0.8, 0.6, 0.7], [0.3, 0.4, 0.5]])
        pessimistic, empirical, support = r65.stable_kernel_posterior_batch(
            source, requested, starts, commands, outcome, prior, 0.75
        )
        for row in range(len(source)):
            logw, distance = r60.consequence_kernel_log_weight(
                starts, commands, source[row], requested[row], 0.75
            )
            expected = r60.kernel_calibration_summary(
                logw, distance, outcome,
                np.zeros(len(outcome)), np.zeros(len(outcome)), prior[row],
            )
            self.assertAlmostEqual(
                float(pessimistic[row]),
                expected["posterior_pessimistic_Q"], places=12,
            )
            self.assertAlmostEqual(
                float(empirical[row]),
                expected["raw_kernel_weighted_realized_Q"], places=12,
            )
            self.assertAlmostEqual(
                float(support[row]), expected["kernel_support"], places=12,
            )

    def test_candidate_score_replaces_sparse_values_and_online_endpoint(self):
        artifact = {
            "component_live_mass": np.asarray([[[
                [[0.5, 0.25]], [[0.5, 0.25]], [[0.5, 0.25]]
            ]]], np.float32).reshape(1, 1, 3, 2),
            "component_contact_field": np.zeros((1, 1, 3, 2), np.float32),
            "component_alias_node": np.asarray(
                [[[[2, 3], [2, 3], [2, 3]]]], np.int32
            ),
            "component_continuation_value": np.full(
                (1, 1, 3, 2, 1), 0.4, np.float32
            ),
            "candidate_corrected_immediate": np.zeros((1, 3), np.float32),
        }
        report = {"first_flip": {"continuation_source": {
            "online_evidence": [{
                "similarity_by_candidate": [1.0],
                "aliased_node": 2,
                "represented": True,
                "alive": True,
                "contact_field": 0.0,
                "continuation_value": {"full_graph": 0.4},
            }]
        }}}
        score, member, coverage = r65.candidate_score(
            0, 0, 0, 0, {2: 0.8}, artifact, report
        )
        # Prior: .5*.8 + .25*.4 = .5; online observation=.8; divide by 2.
        self.assertAlmostEqual(score, 0.65, places=7)
        np.testing.assert_allclose(member, np.full(3, 0.65), atol=1e-7)
        np.testing.assert_allclose(coverage, np.full(3, 2.0 / 3.0))

    def test_predeclared_reading(self):
        self.assertEqual(
            r65.diagnostic_reading(7, 7),
            "first_continuation_action_landing_error_is_sufficient",
        )
        self.assertEqual(
            r65.diagnostic_reading(2, 7),
            "bridge_landing_error_is_sufficient_only_after_recursive_compounding",
        )
        self.assertEqual(
            r65.diagnostic_reading(2, 4),
            "bridge_landing_error_contributes_but_is_not_sufficient",
        )
        self.assertEqual(
            r65.diagnostic_reading(0, 0),
            "bridge_landing_correction_does_not_explain_waypoint_preference",
        )


if __name__ == "__main__":
    unittest.main()
