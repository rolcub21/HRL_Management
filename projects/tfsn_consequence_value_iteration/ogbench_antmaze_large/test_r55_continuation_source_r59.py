#!/usr/bin/env python3
"""Static contract tests for the R59 continuation-source diagnostic."""

from __future__ import annotations

import ast
import hashlib
import json
import unittest
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = HERE / "R55_CONTINUATION_SOURCE_PROTOCOL_R59.json"
SCRIPT = HERE / "r55_continuation_source_r59.py"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class R55ContinuationSourceR59Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = json.loads(PROTOCOL.read_text())

    def test_revision_is_diagnostic_only_and_cannot_change_the_method(self):
        protocol = self.protocol
        self.assertEqual(
            protocol["protocol_id"],
            "tfsn_ogbench_antmaze_large_r55_continuation_source_r59",
        )
        self.assertEqual(protocol["protocol_id"], protocol["audit_revision"])
        self.assertIn("diagnostic_only", protocol["claim_level"])
        self.assertIsNone(protocol["acceptance_gate"])
        self.assertFalse(protocol["model_parameters_changed"])
        self.assertFalse(protocol["planner_choices_changed"])
        self.assertFalse(protocol["training_performed"])
        self.assertFalse(protocol["native_task_rows_loaded"])
        self.assertFalse(protocol["native_task_coordinates_loaded"])
        self.assertFalse(protocol["sealed_hidden_goal_panel_loaded"])
        self.assertFalse(protocol["task_reward_used"])
        self.assertFalse(protocol["environment_reward_consumed"])
        self.assertEqual(protocol["task_gradient_updates"], 0)

    def test_population_preserves_all_nine_R58_cases_and_negative_control(self):
        all_cases = [
            (7, 2),
            (12, 1),
            (14, 2),
            (15, 0),
            (20, 2),
            (22, 3),
            (30, 0),
            (30, 2),
            (33, 3),
        ]
        primary = [case for case in all_cases if case != (30, 0)]
        self.assertEqual(
            [tuple(row) for row in self.protocol["selected_episode_keys"]],
            all_cases,
        )
        self.assertEqual(
            [
                tuple(row)
                for row in self.protocol[
                    "primary_continuation_dominant_episode_keys"
                ]
            ],
            primary,
        )
        self.assertEqual(
            [tuple(row) for row in self.protocol["negative_control_episode_keys"]],
            [(30, 0)],
        )
        self.assertIn("outcome_conditioned", self.protocol["population_role"])

    def test_pinned_R58_artifact_confirms_eight_primary_and_one_control(self):
        item = self.protocol["pinned_inputs"]["R58_decision_artifact"]
        path = ROOT / item["path"]
        with np.load(path, allow_pickle=False) as stored:
            keys = list(zip(
                stored["task_id"].astype(int).tolist(),
                stored["episode"].astype(int).tolist(),
            ))
            dominant = np.asarray(stored["continuation_dominant"], bool)
            offsets = np.asarray(stored["episode_offsets"], np.int64)
            selected = np.asarray(stored["candidate_selected"], bool)
            target = np.asarray(stored["candidate_exact_target"], bool)
        expected = [tuple(row) for row in self.protocol["selected_episode_keys"]]
        self.assertEqual(keys, expected)
        self.assertEqual(int(dominant.sum()), 8)
        self.assertFalse(bool(dominant[keys.index((30, 0))]))
        self.assertEqual(offsets.shape, (10,))
        for begin, stop in zip(offsets[:-1], offsets[1:]):
            self.assertEqual(int(selected[begin:stop].sum()), 1)
            self.assertEqual(int(target[begin:stop].sum()), 1)

    def test_recorded_only_table_freezes_the_exact_recorded_edge_semantics(self):
        table = self.protocol["recorded_only_table"]
        self.assertEqual(table["base"], "R_rec_0(i)=0")
        self.assertIn("recorded_edges_only", table["action_population"])
        self.assertIn("all_model_bridge_actions_are_excluded", table[
            "action_population"
        ])
        recursion = table["recursion"]
        for required in (
            "max_over_recorded_edges",
            "min_over_members",
            "reliability_e",
            "F(endpoint_e)",
            "R_rec_h_minus_1(endpoint_e)",
            "(1-reliability_e)",
            "sum_over_landing_components",
            "R_rec_h_minus_1(j_mek)",
        ):
            self.assertIn(required, recursion)
        self.assertEqual(table["missing_source_value"], 0.0)
        self.assertEqual(table["dead_and_unsupported_mass"], "absorbing_zero_value")
        self.assertFalse(table["online_evidence_in_future_table"])

    def test_target_recursive_table_freezes_the_exact_structural_recursion(self):
        table = self.protocol["target_recursive_table"]
        self.assertEqual(table["base"], "W_0(i)=0")
        self.assertIn("bridge_plus_recorded", table["full_graph_backup"])
        self.assertIn("G_h(i)", table["full_graph_backup"])
        self.assertIn("min_over_members", table["target_action"])
        self.assertIn("sum_over_landing_components", table["target_action"])
        self.assertIn("W_h_minus_1(j_mik)", table["target_action"])
        self.assertEqual(table["recursion"], "W_h(i)=max(G_h(i),T_h(i))")
        self.assertIn("exact_current_goal_xy", table["target_command"])
        self.assertFalse(table["online_evidence_in_future_table"])
        self.assertTrue(table["no_distance_support_or_shortlist_cutoff"])

    def test_online_evidence_is_current_decision_only(self):
        rescoring = self.protocol["current_decision_rescoring"]
        self.assertIn("exact_current_R55_online_endpoint_posterior", rescoring[
            "online_posterior"
        ])
        self.assertEqual(rescoring["future_online_evidence"], "none_in_V_R_rec_or_W")
        self.assertFalse(rescoring["choice_execution"])
        self.assertEqual(
            rescoring["tables"],
            ["deployed_full_V", "recorded_only_R_rec", "target_recursive_W"],
        )

    def test_deployed_identity_and_counterfactual_order_checks_are_frozen(self):
        acceptance = self.protocol["acceptance"]
        self.assertTrue(acceptance["R58_exact_replay_acceptance_is_repeated"])
        self.assertTrue(acceptance["deployed_full_table_matches_runtime_values"])
        self.assertTrue(acceptance[
            "component_contributions_sum_to_each_prior_continuation_term"
        ])
        self.assertTrue(acceptance[
            "current_online_posterior_rescoring_reproduces_R58_deployed_corrected_terms"
        ])
        self.assertTrue(acceptance[
            "target_recursive_is_not_below_its_same_step_full_graph_backup"
        ])
        self.assertTrue(acceptance["deployed_full_is_not_below_recorded_only"])
        self.assertIn("abort_the_entire_diagnostic", acceptance["mismatch_policy"])
        self.assertIn("never_keep_a_partial", acceptance["mismatch_policy"])

    def test_every_spatial_component_is_reported_without_a_cutoff(self):
        trace = self.protocol["landing_component_source_trace"]
        self.assertEqual(
            trace["spatial_components_per_member"],
            "all_five_frozen_R54_components",
        )
        self.assertEqual(trace["ensemble_members"], "all")
        self.assertIsNone(trace["top_k"])
        self.assertIsNone(trace["mass_cutoff"])
        self.assertIn(
            "continuation_contribution_under_each_table",
            trace["reported_per_component"],
        )
        self.assertIn(
            "every_positive_similarity_endpoint_point_mass",
            trace["reported_current_online_evidence"],
        )
        self.assertFalse(trace["target_counterfactual_execution"])

    def test_predeclared_readings_have_no_posthoc_threshold(self):
        readings = self.protocol["predeclared_readings"]
        self.assertIn("strictly_smaller", readings[
            "target_recursion_gap_reduction"
        ])
        self.assertIn("at_most_zero", readings["target_recursion_reversal"])
        self.assertIn("strictly_smaller", readings[
            "bridge_removal_gap_reduction"
        ])
        self.assertIn("at_most_zero", readings["bridge_removal_reversal"])
        self.assertIn("task_30_episode_0", readings["negative_control_role"])
        self.assertIn("not_executed_policy_counterfactuals", readings[
            "causal_limit"
        ])

    def test_all_pinned_hashes_match_current_inputs(self):
        for item in self.protocol["pinned_inputs"].values():
            path = ROOT / item["path"]
            self.assertTrue(path.is_file(), str(path))
            self.assertEqual(sha256(path), item["sha256"], str(path))

    def test_report_is_withheld_until_all_acceptance_checks_pass(self):
        outputs = self.protocol["outputs"]
        self.assertEqual(outputs["preflight"], "preflight.json")
        self.assertEqual(outputs["report"], "report.json")
        self.assertEqual(outputs["decision_artifact"], "continuation_sources.npz")
        self.assertTrue(outputs["report_written_only_after_all_acceptance_checks"])

    def test_replay_reuses_the_exact_R58_family_batched_model_outcomes(self):
        source = SCRIPT.read_text()
        self.assertIn("def _model_member_outcomes", source)
        self.assertIn("_r59_capture_active", source)
        self.assertIn("_r59_exact_family_batched_outcomes", source)
        self.assertIn(
            "R59 captured member call boundaries changed across the ensemble",
            source,
        )
        self.assertIn(
            "R59 captured commands differ from the R58 snapshot",
            source,
        )

    def test_script_parser_matches_the_declared_runner_interface(self):
        self.assertTrue(SCRIPT.is_file(), str(SCRIPT))
        tree = ast.parse(SCRIPT.read_text(), filename=str(SCRIPT))
        parser_node = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "parser"
        )
        declared = {
            call.args[0].value
            for call in ast.walk(parser_node)
            if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "add_argument"
            and call.args
            and isinstance(call.args[0], ast.Constant)
            and isinstance(call.args[0].value, str)
        }
        self.assertEqual(declared, {
            "command",
            "--protocol",
            "--r58-protocol",
            "--r58-report",
            "--r58-artifact",
            "--r55-protocol",
            "--r44-protocol",
            "--preparation",
            "--preparation-protocol",
            "--preparation-seed",
            "--executor-freeze",
            "--train-dataset",
            "--validation-dataset",
            "--panel",
            "--output",
            "--device",
        })


if __name__ == "__main__":
    unittest.main()
