import unittest

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    crossfit_bridge_router_r70 as r70,
)


class CrossFitBridgeRouterR70Tests(unittest.TestCase):
    def test_grouped_three_fold_assignment_is_disjoint_and_exhaustive(self):
        protocol, _pinned = r70.load_protocol()
        task_id, source_id = r70.row_groups()
        outer, inner = r70.make_fold_assignment(task_id, source_id, protocol)
        self.assertEqual(len(task_id), 36000)
        self.assertEqual(
            [int(np.sum(source_id == source)) for source in range(3)],
            [24000, 6000, 6000],
        )
        self.assertEqual(set(np.unique(outer).tolist()), {0, 1, 2})
        for group in np.unique(task_id):
            self.assertEqual(len(np.unique(outer[task_id == group])), 1)
        for member in range(3):
            correction = outer == member
            validation = inner[member]
            training = ~(correction | validation)
            self.assertFalse(np.any(correction & validation))
            self.assertFalse(np.any(correction & training))
            self.assertFalse(np.any(validation & training))
            self.assertEqual(
                int(correction.sum() + validation.sum() + training.sum()),
                36000,
            )
            self.assertGreater(int(correction.sum()), 11000)
            self.assertLess(int(correction.sum()), 13000)

    def test_paired_counts_and_frozen_six_episode_gate(self):
        episodes = []
        for crossfit, baseline in (
            [(True, False)] * 8
            + [(False, True)] * 2
            + [(True, True)] * 3
            + [(False, False)]
        ):
            episodes.append({
                "R70_crossfit": {"success": crossfit},
                "R55": {"success": baseline},
            })
        row = r70._paired_counts(episodes)
        self.assertEqual(row["R70_crossfit_only"], 8)
        self.assertEqual(row["R55_only"], 2)
        self.assertEqual(
            row["R70_crossfit_only"] - row["R55_only"], 6
        )
        protocol, _pinned = r70.load_protocol()
        self.assertEqual(
            protocol["hard_panel_gate"]["primary_gate"],
            "crossfit_only_minus_R55_only_is_at_least_6_of_160_episodes",
        )


if __name__ == "__main__":
    unittest.main()
