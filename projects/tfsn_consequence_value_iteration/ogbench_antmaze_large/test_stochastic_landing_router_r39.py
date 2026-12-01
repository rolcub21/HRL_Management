import unittest

import numpy as np

from projects.tfsn_consequence_value_iteration.shared.stochastic_landing_backup import (
    LandingAlias,
    TorchStochasticFirstArrival,
    ant_posture_alive_probability_density,
    diagonal_gaussian_quaternion_inversion_probability,
    endpoint_posterior_expectation,
    quaternion_uprightness,
)


class StochasticLandingBackupTests(unittest.TestCase):
    def test_density_readout_integrates_inverted_probability_mass(self):
        mean = np.asarray([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ])
        std = np.full_like(mean, 0.01)
        dead = diagonal_gaussian_quaternion_inversion_probability(
            mean, std, points=32
        )
        self.assertLess(float(dead[0]), 0.01)
        self.assertGreater(float(dead[1]), 0.99)

    def test_density_readout_preserves_posture_mixture_mass(self):
        weight = np.asarray([[[0.25, 0.75]]], np.float32)
        mean = np.zeros((1, 1, 2, 5), np.float32)
        mean[0, 0, 0, 1] = 1.0
        mean[0, 0, 1, 2] = 1.0
        std = np.full_like(mean, 0.01)
        alive = ant_posture_alive_probability_density(
            weight, mean, std, points=32
        )
        self.assertAlmostEqual(float(alive[0, 0]), 0.25, places=5)

    def test_density_readout_is_half_for_isotropic_zero_mean_quaternion(self):
        mean = np.zeros((1, 4), np.float32)
        std = np.ones((1, 4), np.float32)
        dead = diagonal_gaussian_quaternion_inversion_probability(
            mean, std, points=32
        )
        self.assertAlmostEqual(float(dead[0]), 0.5, delta=0.1)

    def test_quaternion_inversion_is_absorbing_definition(self):
        upright = np.asarray([1.0, 0.0, 0.0, 0.0])
        upside_down = np.asarray([0.0, 1.0, 0.0, 0.0])
        self.assertGreater(quaternion_uprightness(upright), 0.0)
        self.assertLessEqual(quaternion_uprightness(upside_down), 0.0)

    def test_alias_drops_only_outside_declared_radius(self):
        alias = LandingAlias([[0.0, 0.0], [2.0, 0.0]], radius=0.5)
        index, valid = alias.query([[0.1, 0.0], [1.0, 0.0], [2.2, 0.0]])
        np.testing.assert_array_equal(index, [0, 0, 1])
        np.testing.assert_array_equal(valid, [True, False, True])

    def test_online_endpoint_evidence_preserves_forward_landing_value(self):
        prior = np.asarray([[0.2, 0.4]], np.float32)
        similarity = np.asarray([[1.0]], np.float32)
        corrected = endpoint_posterior_expectation(
            prior, similarity, np.asarray([0.9]), prior_weight=1.0
        )
        np.testing.assert_allclose(corrected, [[0.55, 0.65]])

    def test_solver_distinguishes_forward_and_backward_misses(self):
        # One node, two bridge actions, two outcomes each.  Action 0 lands on
        # the high-value forward node; action 1 lands backward.  Neither is a
        # nominated-destination Bernoulli in this representation.
        bridge_index = np.asarray([[[[1, 1], [0, 0]], [[1, 1], [1, 1]]]])
        bridge_mass = np.asarray([[[[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]]]], np.float32)
        recorded_index = np.zeros((1, 0, 2), np.int32)
        recorded_mass = np.zeros((1, 0, 2), np.float32)
        solver = TorchStochasticFirstArrival(
            bridge_index,
            bridge_mass,
            recorded_index,
            recorded_mass,
            np.empty(0, np.int32),
            np.empty(0, np.int32),
            np.empty(0, np.float32),
            np.empty(0, np.float32),
            "cpu",
        )
        values = solver.solve(np.asarray([0.0, 1.0]), horizon=1)
        self.assertAlmostEqual(float(values[1, 0]), 1.0)

    def test_missing_mass_has_zero_value_without_renormalization(self):
        bridge_index = np.asarray([[[[1, 0]], [[1, 1]]]])
        bridge_mass = np.asarray(
            [[[[0.25, 0.0]], [[1.0, 0.0]]]], np.float32
        )
        solver = TorchStochasticFirstArrival(
            bridge_index,
            bridge_mass,
            np.zeros((1, 0, 2), np.int32),
            np.zeros((1, 0, 2), np.float32),
            np.empty(0, np.int32),
            np.empty(0, np.int32),
            np.empty(0, np.float32),
            np.empty(0, np.float32),
            "cpu",
        )
        values = solver.solve(np.asarray([0.0, 1.0]), horizon=1)
        self.assertAlmostEqual(float(values[1, 0]), 0.25)

    def test_target_field_wrapper_is_same_solver(self):
        bridge_index = np.asarray([[[[1]], [[1]]]])
        bridge_mass = np.ones_like(bridge_index, dtype=np.float32)
        solver = TorchStochasticFirstArrival(
            bridge_index,
            bridge_mass,
            np.zeros((1, 0, 1), np.int32),
            np.zeros((1, 0, 1), np.float32),
            np.empty(0, np.int32),
            np.empty(0, np.int32),
            np.empty(0, np.float32),
            np.empty(0, np.float32),
            "cpu",
        )
        field = np.asarray([[0.0, 1.0]], np.float32)
        value = solver.solve_target_fields(field, horizon=1, current_node=0)
        self.assertAlmostEqual(float(value[0]), 1.0)


if __name__ == "__main__":
    unittest.main()
