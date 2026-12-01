#!/usr/bin/env python3
"""Static tests for the R51 first-flip candidate replay."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    r47_first_flip_candidate_replay_r51 as r51,
)


class FirstFlipCandidateReplayR51Test(unittest.TestCase):
    def test_protocol_freezes_diagnostic_before_replay(self):
        protocol, _r49, _loaded, selected = r51.load_contract()
        self.assertEqual(len(selected), 30)
        self.assertEqual(protocol["preparation_seed"], 0)
        self.assertIn("before_the_replay", protocol["rule_freeze_timing"])
        self.assertTrue(protocol["interpretation"]["no_method_or_performance_revision"])
        self.assertIn(
            "disagreements_are_measured_and_reported",
            protocol["replay_acceptance"]["direct_crl"],
        )

    def test_safer_similar_rule_uses_ensemble_separation(self):
        candidate = {
            "pessimistic_q": np.asarray([0.80, 0.76, 0.79]),
            "member_q": np.asarray([
                [0.80, 0.90, 0.84],
                [0.76, 0.82, 0.78],
                [0.79, 0.85, 0.81],
            ]),
            "member_risk": np.asarray([
                [0.30, 0.35, 0.33],
                [0.10, 0.20, 0.15],
                [0.31, 0.34, 0.32],
            ]),
        }
        result = r51.candidate_decision(candidate, 0)
        self.assertAlmostEqual(result["similar_value_floor"], 0.70)
        self.assertTrue(
            result["clearly_safer_similar_value_candidate_available"]
        )
        self.assertEqual(
            result["best_clearly_safer_similar_value_candidate"][
                "candidate_index"
            ],
            1,
        )

    def test_risk_overlap_is_not_called_clearly_safer(self):
        candidate = {
            "pessimistic_q": np.asarray([0.80, 0.79]),
            "member_q": np.asarray([[0.80, 0.85], [0.79, 0.84]]),
            "member_risk": np.asarray([[0.20, 0.30], [0.19, 0.25]]),
        }
        result = r51.candidate_decision(candidate, 0)
        self.assertFalse(
            result["clearly_safer_similar_value_candidate_available"]
        )

    def test_all_deployed_candidate_families_are_named(self):
        self.assertEqual(
            [r51.CandidateRiskPlanner._candidate_kind(index) for index in range(4)],
            [
                "model_bridge",
                "recorded_edge",
                "alias_advance",
                "online_positive_evidence",
            ],
        )
        with self.assertRaises(RuntimeError):
            r51.CandidateRiskPlanner._candidate_kind(4)

    def test_selected_identity_ignores_presentation_kind_and_uses_score(self):
        candidate = {
            "commands": np.asarray([[1.0, 2.0], [1.0, 2.0], [3.0, 4.0]]),
            "pessimistic_q": np.asarray([0.4, 0.8, 0.9]),
            "kind": np.asarray(["alias_advance", "online_positive_evidence", "recorded_edge"]),
        }
        self.assertEqual(
            r51.selected_candidate_index(candidate, np.asarray([1.0, 2.0]), 0.79),
            1,
        )

    def test_direct_replay_summary_keeps_reproducibility_disagreements(self):
        rows = [
            {
                "current_replay_failure": True,
                "current_replay_matches_R32_outcome": True,
                "current_replay_matches_R32_minimum_goal_distance": False,
                "inverted": True,
            },
            {
                "current_replay_failure": False,
                "current_replay_matches_R32_outcome": False,
                "current_replay_matches_R32_minimum_goal_distance": False,
                "inverted": False,
            },
        ]
        summary = r51.summarize_direct_replay(rows)
        self.assertEqual(summary["current_replay_successes"], 1)
        self.assertEqual(summary["current_outcome_disagreements_from_R32"], 1)
        self.assertEqual(
            summary["inversion_fraction_conditional_on_current_replay_failure"],
            1.0,
        )

    def test_completed_tfsn_phase_round_trips_before_direct_replay(self):
        rows = [{
            "native_task_id": index % 5 + 1,
            "episode": index,
            "replay_matches_R49_commands_and_endpoints": True,
            "first_flip": {"command_index": 1},
        } for index in range(30)]
        snapshots = [{
            "commands": np.asarray([[1.0, 2.0]], np.float32),
            "destinations": np.asarray([[1.0, 2.0]], np.float32),
            "kind": np.asarray(["recorded_edge"]),
            "pessimistic_q": np.asarray([0.5], np.float32),
            "member_q": np.asarray([[0.5, 0.6]], np.float32),
            "member_risk": np.asarray([[0.2, 0.3]], np.float32),
            "selected_index": 0,
        } for _ in rows]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            protocol = root / "protocol.json"
            protocol.write_text("{}\n")
            candidates = root / "candidates.npz"
            phase = root / "tfsn_phase.json"
            r51.save_candidate_artifact(candidates, rows, snapshots)
            r51.save_tfsn_phase(phase, protocol, candidates, rows)
            loaded = r51.load_tfsn_phase(phase, protocol, candidates)
        self.assertEqual(len(loaded), 30)
        self.assertEqual(loaded[29]["episode"], 29)


if __name__ == "__main__":
    unittest.main()
