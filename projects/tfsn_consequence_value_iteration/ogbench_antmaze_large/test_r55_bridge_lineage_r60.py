#!/usr/bin/env python3
"""Static contract tests for the R60 bridge-lineage diagnostic."""

from __future__ import annotations

import ast
import hashlib
import json
import unittest
from pathlib import Path

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    r55_bridge_lineage_r60 as r60,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = HERE / "R55_BRIDGE_LINEAGE_PROTOCOL_R60.json"
SCRIPT = HERE / "r55_bridge_lineage_r60.py"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class R55BridgeLineageR60Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = json.loads(PROTOCOL.read_text())

    def test_revision_is_diagnostic_only_and_cannot_change_the_method(self):
        protocol = self.protocol
        self.assertEqual(
            protocol["protocol_id"],
            "tfsn_ogbench_antmaze_large_r55_bridge_lineage_r60",
        )
        self.assertEqual(protocol["protocol_id"], protocol["audit_revision"])
        self.assertIn("diagnostic_only", protocol["claim_level"])
        self.assertIsNone(protocol["acceptance_gate"])
        self.assertFalse(protocol["model_parameters_changed"])
        self.assertFalse(protocol["planner_choices_changed"])
        self.assertFalse(protocol["training_performed"])
        self.assertFalse(protocol["rollouts_performed"])
        self.assertFalse(protocol["native_task_rows_loaded"])
        self.assertFalse(protocol["native_task_coordinates_loaded"])
        self.assertFalse(protocol["sealed_hidden_goal_panel_loaded"])
        self.assertFalse(protocol["task_reward_used"])
        self.assertFalse(protocol["environment_reward_consumed"])
        self.assertEqual(protocol["task_gradient_updates"], 0)

    def test_population_is_the_same_eight_primary_cases_and_one_control(self):
        expected = [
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
        selected = [tuple(row) for row in self.protocol["selected_episode_keys"]]
        primary = [
            tuple(row)
            for row in self.protocol["primary_continuation_dominant_episode_keys"]
        ]
        control = [
            tuple(row) for row in self.protocol["negative_control_episode_keys"]
        ]
        self.assertEqual(selected, expected)
        self.assertEqual(control, [(30, 0)])
        self.assertEqual(primary, [row for row in expected if row != (30, 0)])
        self.assertEqual(set(primary) | set(control), set(selected))

    def test_primary_lineage_uses_only_exact_limiting_member_ties(self):
        lineage = self.protocol["maximizing_lineage"]
        self.assertIn("exact_limiting-member_tie", lineage["root"])
        self.assertIn("every_exact_limiting-member_tie", lineage["recursion"])
        self.assertIn("action_minimum", lineage["primary_member_semantics"])
        self.assertIn("descriptive", lineage["all_member_successors"])
        self.assertIn("never_called_the_pessimistic_lineage", lineage[
            "all_member_successors"
        ])
        self.assertIn("retain_all", lineage["ties"])
        self.assertIsNone(lineage["mass_or_top_k_cutoff"])

    def test_lineage_preserves_exact_action_semantics_without_a_tie_policy(self):
        lineage = self.protocol["maximizing_lineage"]
        self.assertIn("bitwise_identical_float32_command_xy", lineage[
            "bridge_duplicate_equivalence"
        ])
        self.assertIn("must_be_bitwise_identical", lineage[
            "bridge_duplicate_equivalence"
        ])
        self.assertIn("not_collapsed", lineage["recorded_edge_equivalence"])
        self.assertIn("do_not_assign_a_probability", lineage["ties"])
        self.assertIn("not_a_deployed_tie_rule", lineage["canonical_trace"])
        self.assertIn("absorbing_zero", lineage["dead_and_unsupported_mass"])

    def test_external_bank_is_independent_seed1_alignment_only(self):
        protocol = self.protocol
        evidence = protocol["external_evidence"]
        self.assertEqual(protocol["preparation_seed_under_diagnosis"], 0)
        self.assertEqual(protocol["external_evidence_preparation_seed"], 1)
        self.assertEqual(protocol["excluded_preparation_seeds"], [{
            "seed": 2,
            "reason": "collection_incomplete_at_protocol_freeze",
        }])
        self.assertIn("6000_seed1_acquisition", evidence["rows"])
        self.assertIn("6000_seed1_return", evidence["rows"])
        self.assertIn("absent_from_seed0", evidence["independence"])
        self.assertEqual(evidence["phases_reported"], [
            "acquisition", "return", "pooled",
        ])
        self.assertFalse(self.protocol["internal_seed0_crosscheck"]["enabled"])

    def test_external_kernel_is_two_factor_consequence_input_not_deployed_link(self):
        evidence = self.protocol["external_evidence"]
        kernel = evidence["calibration_kernel"]
        self.assertIn("phi(start)-phi(source)", kernel)
        self.assertIn("executed_command-command", kernel)
        self.assertNotIn("destination", kernel)
        self.assertIn("consequence-model_input_kernel", evidence["kernel_role"])
        self.assertIn("not_the_deployed_three-factor", evidence["kernel_role"])
        self.assertIn("do_not_record_the_pending_intended_destination", evidence[
            "kernel_role"
        ])
        self.assertIn("no_new_bandwidth_is_fit", evidence["sigma"])
        self.assertEqual(evidence["model_prior_weight"], 1.0)
        self.assertTrue(evidence["no_support_cutoff"])

    def test_external_outcome_and_posterior_keep_first_arrival_semantics(self):
        evidence = self.protocol["external_evidence"]
        outcome = evidence["outcome_valuation"]
        self.assertIn("inverted_by_R54_quaternion_criterion", outcome)
        self.assertIn("unaliased_endpoint_has_value_zero", outcome)
        self.assertIn("F(j)+(1-F(j))*V_(h-1)(j)", outcome)
        self.assertIn("alive_aliased", evidence["mass_accounting"])
        self.assertIn("dead", evidence["mass_accounting"])
        self.assertIn("alive_unaliased", evidence["mass_accounting"])
        self.assertIn("Q_model_m+sum_n_K_n*y_n", evidence["posterior"])
        self.assertIn("1+sum_n_K_n", evidence["posterior"])
        self.assertIn("all_nine_cases", evidence["reported_aggregates"])
        self.assertIn("eight_primary_cases", evidence["reported_aggregates"])
        self.assertIn("one_predeclared_negative_control", evidence[
            "reported_aggregates"
        ])
        self.assertIn("each_of_the_nine_predeclared_task-episode_roots", evidence[
            "reported_aggregates"
        ])
        self.assertIn("not_a_sufficiency_threshold", evidence[
            "support_relative_to_prior_interpretation"
        ])

    def test_seed1_manifests_pin_all_12000_rows_and_every_part_hash(self):
        final_audit = json.loads((ROOT / self.protocol["pinned_inputs"][
            "seed1_final_specification_audit"
        ]["path"]).read_text())
        self.assertTrue(final_audit["passed"])
        self.assertEqual(final_audit["preparation_seed"], 1)
        total = 0
        for name, phase in (
            ("seed1_acquisition_manifest", "acquisition"),
            ("seed1_return_manifest", "return"),
        ):
            item = self.protocol["pinned_inputs"][name]
            path = ROOT / item["path"]
            manifest = json.loads(path.read_text())
            self.assertEqual(manifest["phase"], phase)
            self.assertEqual(manifest["preparation_seed"], 1)
            self.assertEqual(manifest["commands"], 6000)
            self.assertEqual(len(manifest["parts"]), 80)
            self.assertFalse(manifest["task_reward_used"])
            self.assertFalse(manifest["hidden_goals_used"])
            self.assertEqual(
                manifest["executor_checkpoint_sha256"],
                final_audit["executor_checkpoint_sha256"],
            )
            total += int(manifest["commands"])
            for part in manifest["parts"]:
                shard = path.parent / part["file"]
                self.assertTrue(shard.is_file(), str(shard))
                self.assertEqual(sha256(shard), part["sha256"], str(shard))
        self.assertEqual(total, 12000)

    def test_external_shards_do_not_claim_an_unrecorded_destination_field(self):
        for name in ("seed1_acquisition_manifest", "seed1_return_manifest"):
            item = self.protocol["pinned_inputs"][name]
            manifest_path = ROOT / item["path"]
            manifest = json.loads(manifest_path.read_text())
            first = manifest_path.parent / manifest["parts"][0]["file"]
            with np.load(first, allow_pickle=False) as stored:
                self.assertIn("commands", stored.files)
                self.assertNotIn("pending_destination", stored.files)
                self.assertNotIn("pending_destinations", stored.files)

    def test_all_protocol_pins_and_method_reference_match(self):
        reference = ROOT / self.protocol["method_reference"]
        self.assertTrue(reference.is_file(), str(reference))
        self.assertEqual(sha256(reference), self.protocol[
            "method_reference_sha256"
        ])
        for item in self.protocol["pinned_inputs"].values():
            path = ROOT / item["path"]
            self.assertTrue(path.is_file(), str(path))
            self.assertEqual(sha256(path), item["sha256"], str(path))

    def test_acceptance_is_technical_only_and_writes_declared_outputs(self):
        acceptance = self.protocol["acceptance"]
        self.assertTrue(acceptance["R59_population_and_table_order_match"])
        self.assertTrue(acceptance["full_graph_component_identity_is_bitwise"])
        self.assertTrue(acceptance[
            "maximizing_action_Q_recovers_each_saved_full_value_bitwise"
        ])
        self.assertTrue(acceptance["duplicate_bridge_equivalence_is_exact"])
        self.assertTrue(acceptance["seed1_manifests_and_every_part_hash_match"])
        self.assertTrue(acceptance["seed1_rows_total_12000"])
        self.assertTrue(acceptance["no_performance_gate"])
        outputs = self.protocol["outputs"]
        self.assertEqual(outputs["preflight"], "preflight.json")
        self.assertEqual(outputs["report"], "report.json")
        self.assertEqual(outputs["artifact"], "bridge_lineage_and_calibration.npz")

    def test_two_factor_kernel_matches_its_declared_equation(self):
        log_weight, squared = r60.consequence_kernel_log_weight(
            starts_xy=np.asarray([[0.0, 0.0], [2.0, 0.0]]),
            executed_commands=np.asarray([[1.0, 0.0], [1.0, 2.0]]),
            source_xy=np.asarray([0.0, 0.0]),
            command_xy=np.asarray([1.0, 0.0]),
            sigma=2.0,
        )
        np.testing.assert_allclose(squared, [0.0, 2.0])
        np.testing.assert_allclose(log_weight, [0.0, -1.0])
        with self.assertRaises(ValueError):
            r60.consequence_kernel_log_weight(
                np.zeros((1, 2)), np.zeros((1, 2)),
                np.zeros(2), np.zeros(2), 0.0,
            )

    def test_calibration_summary_keeps_all_mass_and_prior_one(self):
        summary = r60.kernel_calibration_summary(
            log_weight=np.log(np.asarray([1.0, 0.5])),
            squared_distance=np.asarray([0.0, 1.0]),
            outcome_value=np.asarray([1.0, 0.0]),
            observed_dead=np.asarray([0.0, 1.0]),
            observed_alive_unaliased=np.asarray([0.0, 0.0]),
            model_q_member=np.asarray([0.2, 0.4, 0.6]),
        )
        self.assertAlmostEqual(summary["kernel_support"], 1.5)
        self.assertAlmostEqual(summary["raw_kernel_weighted_realized_Q"], 2 / 3)
        self.assertAlmostEqual(summary["kernel_weighted_dead_mass"], 1 / 3)
        self.assertAlmostEqual(summary["kernel_weighted_alive_aliased_mass"], 2 / 3)
        self.assertAlmostEqual(summary["mass_accounting_sum"], 1.0)
        self.assertEqual(summary["positive_float64_kernel_rows"], 2)
        self.assertAlmostEqual(summary["maximum_kernel_weight"], 1.0)
        expected = (np.asarray([0.2, 0.4, 0.6]) + 1.0) / 2.5
        np.testing.assert_allclose(summary["posterior_member_Q"], expected)
        self.assertAlmostEqual(summary["posterior_pessimistic_Q"], expected.min())

    def test_calibration_aggregate_is_prior_relative_and_joint(self):
        def context(support, external_q, model_q, posterior_q):
            row = {
                "kernel_support": support,
                "log_kernel_support": np.log(support),
                "maximum_kernel_weight": min(1.0, support),
                "positive_float64_kernel_rows": 7,
                "effective_sample_size": 3.0,
                "nearest_standardized_kernel_distance": 0.5,
                "model_minus_external_Q": model_q - external_q,
                "kernel_weighted_dead_mass": 0.1,
                "kernel_weighted_alive_unaliased_mass": 0.2,
                "posterior_pessimistic_Q": posterior_q,
                "model_pessimistic_Q": model_q,
            }
            return {"external": {phase: dict(row) for phase in r60.PHASES}}

        summary = r60.summarize_calibration([
            context(2.0, 0.2, 0.8, 0.5),
            context(0.5, 0.9, 0.7, 0.75),
            context(1.0, 0.9, 0.7, 0.8),
        ])
        for phase in r60.PHASES:
            joint = summary["phases"][phase][
                "kernel_mass_relative_to_model_as_one_prior"
            ]
            self.assertEqual(joint["S_at_least_1"], 2)
            self.assertEqual(joint["S_below_1"], 1)
            self.assertEqual(
                joint[
                    "among_S_at_least_1_model_minus_external_Q_positive"
                ],
                1,
            )
            self.assertEqual(
                joint[
                    "among_S_at_least_1_posterior_pessimistic_Q_below_model"
                ],
                1,
            )

        by_case = r60.summarize_calibration_by_case([
            {
                "case": 0,
                "task_id": 7,
                "episode": 2,
                "primary_continuation_dominant": True,
            }
        ], [dict(context(2.0, 0.2, 0.8, 0.5), **{
            "case": 0,
            "canonical_trace_action": True,
        })])
        row = by_case["case_00_task_07_episode_02"]
        self.assertEqual(
            row["all_exact_limiting_member_bridge_contexts"][
                "bridge_contexts"
            ],
            1,
        )
        self.assertEqual(
            row["canonical_representative_trace"]["bridge_contexts"], 1
        )

    def test_bridge_equivalence_uses_exact_float32_command_bytes(self):
        commands = np.asarray([
            [1.0, 2.0],
            [3.0, 4.0],
            [1.0, 2.0],
        ], np.float32)
        groups = r60.group_equivalent_bridge_columns(
            commands, np.asarray([2, 1, 0]),
        )
        self.assertEqual(sorted(groups), [[0, 2], [1]])

    def test_script_exists_and_contract_loads(self):
        self.assertTrue(SCRIPT.is_file(), str(SCRIPT))
        protocol, pinned = r60.load_contract(PROTOCOL)
        self.assertEqual(protocol["protocol_id"], self.protocol["protocol_id"])
        self.assertEqual(set(pinned), set(self.protocol["pinned_inputs"]))

    def test_parser_matches_the_runner_interface(self):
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
            "--preparation",
            "--preparation-protocol",
            "--output",
            "--device",
        })
        parser = r60.parser()
        self.assertEqual(parser.parse_args(["audit"]).command, "audit")
        self.assertEqual(parser.parse_args(["run"]).command, "run")


if __name__ == "__main__":
    unittest.main()
