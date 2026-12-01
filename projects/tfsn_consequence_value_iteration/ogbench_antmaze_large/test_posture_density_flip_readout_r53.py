import unittest

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    posture_density_flip_readout_r53 as r53,
)


class PostureDensityFlipReadoutR53Test(unittest.TestCase):
    def test_sobol_is_deterministic_and_finite(self):
        first = r53.sobol_standard_normal(4096)
        second = r53.sobol_standard_normal(4096)
        self.assertEqual(first.shape, (4096, 4))
        self.assertTrue(np.isfinite(first).all())
        np.testing.assert_array_equal(first, second)

    def test_symmetric_isotropic_quaternion_is_half_inverted(self):
        normal = r53.sobol_standard_normal(4096)
        probability = r53.gaussian_inversion_probability(
            np.zeros((1, 4), np.float32),
            np.ones((1, 4), np.float32),
            normal,
            1,
        )
        self.assertAlmostEqual(float(probability[0]), 0.5, delta=0.02)

    def test_upright_and_inverted_concentrated_components(self):
        normal = r53.sobol_standard_normal(4096)
        mean = np.asarray([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        std = np.full((2, 4), 0.01, np.float32)
        probability = r53.gaussian_inversion_probability(
            mean, std, normal, 2
        )
        self.assertLess(float(probability[0]), 1e-3)
        self.assertGreater(float(probability[1]), 1.0 - 1e-3)

    def test_probability_rejects_nonpositive_scale(self):
        with self.assertRaises(ValueError):
            r53.gaussian_inversion_probability(
                np.zeros((1, 4), np.float32),
                np.zeros((1, 4), np.float32),
                r53.sobol_standard_normal(4096),
                1,
            )


if __name__ == "__main__":
    unittest.main()
