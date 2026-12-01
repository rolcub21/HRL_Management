import unittest

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    hidden_r40_development_r43 as r43,
)


class R43Test(unittest.TestCase):
    def test_contract(self):
        self.assertEqual(r43.contract()["method_revision"], r43.METHOD_REVISION)

    def test_coverage_bound_retains_exact_argmax(self):
        coverage = np.asarray([0.9, 0.8, 0.2, 0.1])
        reach = np.asarray([0.1, 0.9, 1.0, 1.0])
        order = np.argsort(-coverage, kind="stable")
        best = -1.0
        selected = -1
        evaluated = []
        for index in order:
            if best >= coverage[index]:
                break
            score = coverage[index] * reach[index]
            evaluated.append(int(index))
            if score > best:
                best = float(score)
                selected = int(index)
        self.assertEqual(selected, int(np.argmax(coverage * reach)))
        self.assertEqual(evaluated, [0, 1])

    def test_route_posterior_preserves_probability_bounds(self):
        corrected = r43.r72.correct_hub_route_probability(
            np.asarray([0.3, 0.8]),
            np.asarray([10.0, 0.0]),
            np.asarray([0.0, 0.0]),
        )
        self.assertTrue(np.all(corrected >= 0.0))
        self.assertTrue(np.all(corrected <= 1.0))


if __name__ == "__main__":
    unittest.main()
