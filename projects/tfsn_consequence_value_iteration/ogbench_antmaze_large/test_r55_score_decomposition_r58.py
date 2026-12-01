#!/usr/bin/env python3
"""Static contract tests for the R58 R55 score-decomposition replay."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import unittest
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = HERE / "R55_SCORE_DECOMPOSITION_PROTOCOL_R58.json"
SCRIPT = HERE / "r55_score_decomposition_r58.py"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class R55ScoreDecompositionR58Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = json.loads(PROTOCOL.read_text())
        cls.script_source = SCRIPT.read_text()
        cls.script_tree = ast.parse(cls.script_source, filename=str(SCRIPT))

    @classmethod
    def _class_method(cls, class_name: str, method_name: str) -> ast.FunctionDef:
        class_node = next(
            node for node in cls.script_tree.body
            if isinstance(node, ast.ClassDef) and node.name == class_name
        )
        return next(
            node for node in class_node.body
            if isinstance(node, ast.FunctionDef) and node.name == method_name
        )

    @classmethod
    def _top_level_function(cls, name: str) -> ast.FunctionDef:
        return next(
            node for node in cls.script_tree.body
            if isinstance(node, ast.FunctionDef) and node.name == name
        )

    @staticmethod
    def _isolated_callable(node: ast.FunctionDef, **namespace):
        function = copy.deepcopy(node)
        function.decorator_list = []
        module = ast.fix_missing_locations(ast.Module(
            body=[function], type_ignores=[]
        ))
        values = dict(namespace)
        exec(compile(module, str(SCRIPT), "exec"), values)
        return values[function.name]

    def test_parser_accepts_every_runner_declared_argument(self):
        parser_node = self._top_level_function("parser")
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
        self.assertEqual(
            declared,
            {
                "command",
                "--protocol",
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
            },
        )

    def test_candidate_decomposition_does_not_repeat_parent_scoring(self):
        family = self._class_method("ScoreDecompositionPlanner", "_family_value")
        model_calls = [
            node for node in ast.walk(family)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "_model_member_outcomes"
        ]
        self.assertEqual(len(model_calls), 1)

        candidate = self._class_method(
            "ScoreDecompositionPlanner", "_candidate_value"
        )
        acquisition_branch = next(
            node for node in candidate.body
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.Attribute)
            and node.test.attr == "acquisition_active"
        )
        allowed_super_calls = {
            id(node) for node in ast.walk(acquisition_branch)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "super"
        }
        all_super_calls = {
            id(node) for node in ast.walk(candidate)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "super"
        }
        self.assertEqual(all_super_calls - allowed_super_calls, set())

        for method_name in ("_candidate_value", "_exact_target_candidate_value"):
            method = self._class_method("ScoreDecompositionPlanner", method_name)
            called_attributes = {
                node.func.attr for node in ast.walk(method)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
            }
            self.assertIn("_family_value", called_attributes)
            self.assertNotIn("_model_member_outcomes", called_attributes)
        exact_target = self._class_method(
            "ScoreDecompositionPlanner", "_exact_target_candidate_value"
        )
        self.assertFalse(any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "super"
            for node in ast.walk(exact_target)
        ))

    def test_all_frozen_r55_candidate_families_are_mapped_and_accepted(self):
        kind_node = self._class_method(
            "ScoreDecompositionPlanner", "_candidate_kind"
        )
        candidate_kind = self._isolated_callable(kind_node)
        expected = (
            "model_bridge",
            "recorded_edge",
            "alias_advance",
            "online_positive_evidence",
        )
        self.assertEqual(tuple(candidate_kind(index) for index in range(4)), expected)
        for invalid in (-1, 4):
            with self.assertRaises(RuntimeError):
                candidate_kind(invalid)

        choose = self._class_method("ScoreDecompositionPlanner", "choose")
        family_comparison = next(
            node for node in ast.walk(choose)
            if isinstance(node, ast.Compare)
            and isinstance(node.left, ast.Name)
            and node.left.id == "families"
            and any(isinstance(operator, ast.NotIn) for operator in node.ops)
        )
        accepted = ast.literal_eval(family_comparison.comparators[0])
        self.assertEqual(
            accepted,
            (
                list(expected[:3]),
                list(expected),
            ),
        )

    def test_selected_identity_ignores_presentation_kind_and_rejects_ambiguity(self):
        choose = self._class_method("ScoreDecompositionPlanner", "choose")
        diagnostic_keys = {
            node.slice.value
            for node in ast.walk(choose)
            if isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id == "diagnostic"
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        }
        self.assertNotIn("selected_kind", diagnostic_keys)
        self.assertTrue({
            "selected_score",
            "selected_connection_weight",
            "selected_link_destination_xy",
        }.issubset(diagnostic_keys))
        messages = {
            node.value for node in ast.walk(choose)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        }
        self.assertTrue(any(
            "multiple candidates with differing" in message
            for message in messages
        ))
        self.assertTrue(any(
            "exact saved score" in message for message in messages
        ))

    def test_no_flip_artifact_has_valid_empty_arrays(self):
        captured = {}

        class R39Stub:
            @staticmethod
            def atomic_npz(_path, **arrays):
                captured.update(arrays)

        save = self._isolated_callable(
            self._top_level_function("_save_artifact"),
            np=np,
            Path=Path,
            r39=R39Stub,
        )
        rows = [
            {
                "task_id": task,
                "episode": episode,
                "reset_seed": 1000 + task,
                "first_flip": None,
            }
            for task, episode in ((7, 2), (12, 1))
        ]
        save(Path("unused.npz"), rows, [], ensemble_members=3)
        self.assertEqual(captured["episode_offsets"].tolist(), [0])
        self.assertEqual(captured["task_id"].shape, (0,))
        self.assertEqual(captured["decision_state_29d"].shape, (0, 29))
        self.assertEqual(captured["candidate_command_xy"].shape, (0, 2))
        self.assertEqual(captured["candidate_member_Q"].shape, (0, 3))
        self.assertEqual(captured["selected_member_immediate"].shape, (0, 3))
        self.assertEqual(captured["target_member_unsupported"].shape, (0, 3))

    def test_population_is_the_nine_frozen_collapse_episode_keys(self):
        expected = {
            (7, 2),
            (12, 1),
            (14, 2),
            (15, 0),
            (20, 2),
            (22, 3),
            (30, 0),
            (30, 2),
            (33, 3),
        }
        actual = {
            tuple(int(value) for value in row)
            for row in self.protocol["selected_episode_keys"]
        }
        self.assertEqual(actual, expected)
        self.assertEqual(len(self.protocol["selected_episode_keys"]), 9)
        self.assertIn("outcome_conditioned", self.protocol["population_role"])

    def test_any_replay_mismatch_aborts_attribution(self):
        replay = self.protocol["replay_acceptance"]
        self.assertIn("abort_the_entire_diagnostic", replay["mismatch_policy"])
        self.assertIn("never_keep_a_partial", replay["mismatch_policy"])
        self.assertIn("exact_float32", replay["comparison"])
        self.assertIn("each_endpoint_xy", replay["required_matches"])
        self.assertIn("each_selected_score", replay["required_matches"])
        self.assertTrue(
            self.protocol["outputs"][
                "report_written_only_after_replay_acceptance"
            ]
        )

    def test_first_flip_rule_is_primitive_and_predecision(self):
        rule = self.protocol["first_flip_producing_command_rule"]
        self.assertIn("earliest_primitive_state", rule["command"])
        self.assertIn("immediately_preceding_primitive_state", rule["command"])
        self.assertIn("physical_start_state", rule["decision"])
        self.assertIn("before_any_primitive_step", rule["decision"])
        self.assertIn(
            "no_observed_flip",
            self.protocol["replay_acceptance"]["missing_first_flip_policy"],
        )

    def test_symmetric_decomposition_exactly_adds_to_score_gap(self):
        immediate_target = np.asarray([0.08, 0.10, 0.11])
        continuation_target = np.asarray([0.71, 0.68, 0.73])
        immediate_selected = np.asarray([0.07, 0.12, 0.09])
        continuation_selected = np.asarray([0.77, 0.70, 0.78])

        def value(immediate, continuation):
            return float(np.min(immediate + continuation))

        immediate_shapley = 0.5 * (
            value(immediate_selected, continuation_target)
            - value(immediate_target, continuation_target)
            + value(immediate_selected, continuation_selected)
            - value(immediate_target, continuation_selected)
        )
        continuation_shapley = 0.5 * (
            value(immediate_target, continuation_selected)
            - value(immediate_target, continuation_target)
            + value(immediate_selected, continuation_selected)
            - value(immediate_selected, continuation_target)
        )
        score_gap = value(
            immediate_selected, continuation_selected
        ) - value(immediate_target, continuation_target)
        self.assertAlmostEqual(
            immediate_shapley + continuation_shapley, score_gap
        )
        attribution = self.protocol["decomposition"][
            "two_feature_gap_attribution"
        ]
        self.assertIn(
            "equals_selected_minus_target_pessimistic_score_gap",
            attribution["identity"],
        )

    def test_all_pinned_hashes_match_current_inputs(self):
        for item in self.protocol["pinned_inputs"].values():
            path = ROOT / item["path"]
            self.assertTrue(path.is_file(), str(path))
            self.assertEqual(sha256(path), item["sha256"], str(path))

    def test_diagnostic_cannot_change_or_gate_the_method(self):
        self.assertIsNone(self.protocol["acceptance_gate"])
        self.assertFalse(self.protocol["model_parameters_changed"])
        self.assertFalse(self.protocol["planner_choices_changed"])
        self.assertFalse(self.protocol["training_performed"])
        self.assertFalse(self.protocol["native_task_rows_loaded"])
        self.assertFalse(self.protocol["native_task_coordinates_loaded"])
        self.assertFalse(self.protocol["sealed_hidden_goal_panel_loaded"])
        self.assertFalse(self.protocol["task_reward_used"])
        self.assertFalse(self.protocol["environment_reward_consumed"])
        self.assertEqual(self.protocol["task_gradient_updates"], 0)


if __name__ == "__main__":
    unittest.main()
