import unittest

import numpy as np
import torch

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    r55_all_bridge_reselection_r68 as r68,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    r55_bridge_value_decomposition_r65 as r65,
)


class R68KernelTest(unittest.TestCase):
    def test_exact_kernel_matches_r65_no_cutoff_posterior(self):
        rng = np.random.default_rng(6801)
        source = rng.normal(size=(7, 2))
        command = rng.normal(size=(7, 2))
        starts = rng.normal(size=(19, 2))
        commands = rng.normal(size=(19, 2))
        outcome = rng.uniform(size=19)
        prior = rng.uniform(size=(7, 3))
        sigma = 1.37
        expected, empirical, support = r65.stable_kernel_posterior_batch(
            source, command, starts, commands, outcome, prior, sigma
        )
        action = torch.as_tensor(
            np.concatenate((source, command), axis=1) / sigma,
            dtype=torch.float64,
        )
        evidence = torch.as_tensor(
            np.concatenate((starts, commands), axis=1) / sigma,
            dtype=torch.float64,
        )
        posterior, actual_support = r68.kernel_prior_one(
            action,
            evidence,
            torch.as_tensor(outcome[:, None], dtype=torch.float64),
            torch.as_tensor(prior.T[None], dtype=torch.float64),
        )
        actual = posterior[0].amin(dim=0).detach().numpy()
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(
            actual_support.detach().numpy(), support, rtol=1e-11, atol=1e-12
        )
        self.assertTrue(np.isfinite(empirical).all())

    def test_predeclared_reading(self):
        self.assertEqual(
            r68.diagnostic_reading(8, 7, 0.0),
            "endpoint_bias_sufficient",
        )
        self.assertEqual(
            r68.diagnostic_reading(6, 4, 0.2),
            "endpoint_bias_contributes",
        )
        self.assertEqual(
            r68.diagnostic_reading(5, 2, 0.5),
            "pervasive_weak_support_after_reselection",
        )
        self.assertEqual(
            r68.diagnostic_reading(4, 1, 0.2),
            "endpoint_bias_not_sufficient",
        )


if __name__ == "__main__":
    unittest.main()
