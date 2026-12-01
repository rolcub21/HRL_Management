import unittest

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    target_candidate_router_r55 as r55,
)


def candidate(selected=False, executed=False, score=0.4, base=0.5):
    return {
        "available": True,
        "selected": bool(selected),
        "executed_command_equals_target": bool(executed),
        "target_candidate_score": float(score),
        "target_candidate_score_minus_R54": float(score - base),
        "target_command_distance_m": 7.0,
        "target_candidate_live_mass": 0.8,
        "target_candidate_online_support_mass": 0.0,
        "target_candidate_unsupported_mass_mean": 0.01,
    }


class TargetCandidateRouterR55Test(unittest.TestCase):
    def test_protocol_freezes_one_uncut_candidate(self):
        protocol = r55.load_protocol()
        target = protocol["target_candidate"]
        self.assertIsNone(target["distance_cutoff"])
        self.assertIsNone(target["model_support_cutoff"])
        self.assertIsNone(target["shortlist"])
        self.assertEqual(
            target["selection"],
            "strictly_greater_score_than_the_R54_winner",
        )

    def test_summary_separates_selection_from_equal_execution(self):
        rows = [{
            "task_id": 7,
            "episodes": [
                {
                    "episode": 2,
                    "R40": {
                        "success": True,
                        "target_candidate_rows": [
                            candidate(selected=True, executed=True, score=0.6),
                            candidate(selected=False, executed=True, score=0.5),
                        ],
                    },
                    "direct_XY": {"success": True},
                },
                {
                    "episode": 3,
                    "R40": {
                        "success": False,
                        "target_candidate_rows": [candidate()],
                    },
                    "direct_XY": {"success": False},
                },
            ],
        }]
        summary = r55.target_candidate_summary(rows, {(7, 2)})
        self.assertEqual(summary["overall"]["selected_decisions"], 1)
        self.assertEqual(
            summary["overall"]["executed_command_equals_target_decisions"], 2
        )
        prior = summary["prior_R54_direct_only"]
        self.assertEqual(prior["episodes"], 1)
        self.assertEqual(prior["selected_decisions"], 1)
        self.assertEqual(prior["R55_successes"], 1)

    def test_R55_R54_pairing_is_exact(self):
        rows = [{
            "task_id": 0,
            "episodes": [
                {"episode": 0, "R40": {"success": True}},
                {"episode": 1, "R40": {"success": False}},
                {"episode": 2, "R40": {"success": True}},
            ],
        }]
        prior = {
            (0, 0): (False, True),
            (0, 1): (True, True),
            (0, 2): (True, False),
        }
        summary = r55._R55_vs_R54(rows, prior)
        self.assertEqual(summary["R55_only"], 1)
        self.assertEqual(summary["R54_only"], 1)
        self.assertEqual(summary["both_success"], 1)
        self.assertEqual(summary["both_fail"], 0)


if __name__ == "__main__":
    unittest.main()
