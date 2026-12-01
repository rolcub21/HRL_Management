from __future__ import annotations

import inspect
import unittest
from copy import deepcopy
from pathlib import Path

from . import rl_zoo_tqc_executor_r31 as r31


class RLZooTQCExecutorR31Tests(unittest.TestCase):
    def test_exact_r30_recipe_is_inherited_without_training_change(self):
        value = r31.protocol()
        recipe_path = r31.base.resolve(
            value["modern_execution"]["frozen_execution_config"]
        )
        recipe = r31.base.yaml.safe_load(recipe_path.read_text())["FetchPush-v4"]

        self.assertEqual(recipe, r31.r30._expected_execution_recipe(value))
        self.assertEqual(
            value["modern_execution"]["frozen_execution_config_sha256"],
            "6b0ce692b38c289d2c5465573e9e46d074fb49ecf57d6ca2a64d60cf41870e04",
        )
        self.assertEqual(value["executor_training"]["training_seed"], 20_050_001)
        self.assertEqual(
            value["executor_training"]["environment_steps"], 1_000_000
        )
        self.assertEqual(recipe["batch_size"], 512)
        self.assertEqual(recipe["gamma"], 0.98)
        self.assertEqual(recipe["tau"], 0.005)
        self.assertFalse(recipe["normalize"])
        self.assertEqual(recipe["replay_buffer_class"], "HerReplayBuffer")
        self.assertIn("n_sampled_goal=4", recipe["replay_buffer_kwargs"])

    def test_r30_evidence_is_reused_by_exact_hash_and_original_gate_stays_failed(self):
        value = r31.protocol()
        evidence = value["adopted_r30_reference_evidence"]
        paths = r31.artifact_paths(value)

        self.assertEqual(r31.sha256(paths["bank"]), evidence["bank_sha256"])
        self.assertEqual(
            r31.sha256(paths["bank_manifest"]),
            evidence["bank_manifest_sha256"],
        )
        self.assertEqual(
            r31.sha256(paths["control_screen"]),
            evidence["positive_control_screen_sha256"],
        )
        original_gate = r31.base.resolve(evidence["original_failed_gate"])
        self.assertEqual(
            r31.sha256(original_gate), evidence["original_failed_gate_sha256"]
        )
        self.assertFalse(r31.base.load_json(original_gate)["passed"])
        _screen, gate, counts = r31._reference_evidence(value)
        self.assertFalse(gate["passed"])
        self.assertEqual(
            counts,
            {
                "chains": 256,
                "first_success": 256,
                "second_success": 244,
                "catastrophic": 13,
                "lost": 13,
                "stuck": 0,
            },
        )
        self.assertTrue(all(r31._verify_r30_has_no_candidate(value).values()))

    def test_malformed_duplicate_and_inconsistent_rows_are_rejected(self):
        value = r31.protocol()
        screen = r31.base.load_json(
            r31.base.resolve(
                value["adopted_r30_reference_evidence"][
                    "positive_control_screen"
                ]
            )
        )
        duplicate = deepcopy(screen)
        duplicate["rows"][1] = deepcopy(duplicate["rows"][0])
        with self.assertRaisesRegex(RuntimeError, "duplicate command row"):
            r31._count_screen(duplicate)

        duplicate_chain = deepcopy(screen)
        duplicate_chain["chain_rows"][1] = deepcopy(
            duplicate_chain["chain_rows"][0]
        )
        with self.assertRaisesRegex(RuntimeError, "duplicate or out of range"):
            r31._count_screen(duplicate_chain)

        inconsistent = deepcopy(screen)
        inconsistent["chain_rows"][0]["catastrophic"] = not (
            inconsistent["chain_rows"][0]["lost_block"]
            or inconsistent["chain_rows"][0]["stuck_against_gripper"]
        )
        with self.assertRaisesRegex(RuntimeError, "not lost-or-stuck"):
            r31._count_screen(inconsistent)

        non_boolean = deepcopy(screen)
        non_boolean["rows"][0]["success"] = 1
        with self.assertRaisesRegex(RuntimeError, "must be boolean"):
            r31._count_screen(non_boolean)

    def test_integer_catastrophe_boundary_accepts_25_and_rejects_26(self):
        passing = {
            "chains": 256,
            "first_success": 205,
            "second_success": 205,
            "catastrophic": 25,
        }
        failing = {**passing, "catastrophic": 26}
        self.assertTrue(all(r31._integer_threshold_checks(passing).values()))
        checks = r31._integer_threshold_checks(failing)
        self.assertFalse(
            checks["catastrophe_at_most_reference_plus_one_twentieth"]
        )
        self.assertFalse(checks["catastrophe_count_at_most_25"])

    def test_integer_success_boundaries_are_exact(self):
        base_counts = {
            "chains": 256,
            "first_success": 205,
            "second_success": 205,
            "catastrophic": 0,
        }
        self.assertTrue(all(r31._integer_threshold_checks(base_counts).values()))
        too_few_first = {**base_counts, "first_success": 204}
        self.assertFalse(
            r31._integer_threshold_checks(too_few_first)[
                "first_command_at_least_four_fifths"
            ]
        )
        worse_second = {**base_counts, "second_success": 204}
        self.assertFalse(
            r31._integer_threshold_checks(worse_second)[
                "second_command_no_worse_than_first"
            ]
        )
        with self.assertRaises(ValueError):
            r31._integer_threshold_checks({**base_counts, "chains": 255})

    def test_gate_rational_is_13_over_256_plus_one_over_20(self):
        gate = r31.protocol()["chained_screen"]["candidate_gate"]
        self.assertEqual(gate["reference_catastrophic_fraction"], [13, 256])
        self.assertEqual(gate["absolute_margin_fraction"], [1, 20])
        self.assertEqual(
            gate["combined_catastrophe_threshold_fraction"], [129, 1280]
        )
        self.assertEqual(gate["maximum_catastrophic_chain_count"], 25)
        self.assertEqual(
            gate["effective_maximum_catastrophic_chain_rate"], 25 / 256
        )
        self.assertFalse(gate["r31_candidate_policy_evidence_seen_when_frozen"])
        self.assertTrue(gate["prior_R28_learned_policy_evidence_existed"])
        self.assertFalse(
            gate["prior_R28_evidence_used_to_choose_this_threshold"]
        )

    def test_prepare_is_zero_step_and_has_no_screen_or_training_call(self):
        root = r31.base.resolve(r31._overlay()["artifacts"]["root"])
        existed_before = root.exists()
        source = inspect.getsource(r31.prepare)
        self.assertIn("audit()", source)
        self.assertIn("adopt_positive_control_reference()", source)
        self.assertNotIn("_screen_controller", source)
        self.assertNotIn("train(", source)
        self.assertNotIn("freeze_screen_bank", source)
        evidence = r31.protocol()["adopted_r30_reference_evidence"]
        self.assertEqual(evidence["adoption_environment_steps"], 0)
        self.assertEqual(root.exists(), existed_before)

    def test_training_command_remains_exact_R30_public_recipe_command(self):
        value = r31.protocol()
        command = r31._training_command(
            value, log_folder=Path("/tmp/r31-test-logs"), device="cpu"
        )
        flags = {
            command[index]: command[index + 1]
            for index in range(len(command) - 1)
            if command[index].startswith("--")
        }
        self.assertEqual(flags["--algo"], "tqc")
        self.assertEqual(flags["--env"], "FetchPush-v4")
        self.assertEqual(flags["--seed"], "20050001")
        self.assertEqual(flags["--eval-freq"], "50000")
        self.assertEqual(flags["--eval-episodes"], "20")
        self.assertEqual(flags["--n-eval-envs"], "5")
        self.assertEqual(flags["--save-freq"], "-1")
        self.assertEqual(flags["--vec-env"], "dummy")
        self.assertEqual(flags["--log-interval"], "-1")
        self.assertEqual(flags["--num-threads"], "2")

    def test_candidate_E_is_null_until_gate_and_handoff_is_R32(self):
        value = r31.protocol()
        budget = value["candidate_budget_semantics"]
        self.assertIsNone(budget["primary_E_before_candidate_gate"])
        self.assertEqual(budget["primary_E_if_gate_passes"], 1_000_000)
        self.assertIsNone(budget["primary_E_if_gate_fails"])
        self.assertTrue(budget["gate_is_binding_event"])
        handoff = value["tfsn_handoff"]
        self.assertTrue(handoff["method_revision"].endswith("_r32"))
        self.assertEqual(handoff["preparation_commands"], 36_000)
        self.assertEqual(handoff["preparation_environment_steps"], 3_600_000)
        self.assertEqual(handoff["task_time_gradient_updates"], 0)

    def test_persisted_gate_verifier_recomputes_instead_of_trusting_booleans(self):
        source = inspect.getsource(r31.verify_candidate_gate)
        self.assertIn("load_executor_record(value)", source)
        self.assertIn("_count_screen(screen)", source)
        self.assertIn("_candidate_gate_checks(", source)
        self.assertIn('gate.get("candidate_counts") == counts', source)
        self.assertIn('gate.get("candidate_rates")', source)
        self.assertIn("stored_checks_match_recomputation", source)
        self.assertIn("passed_matches_recomputation", source)
        self.assertIn("full_frozen_threshold_config", source)

    def test_training_record_canonicalization_removes_false_R30_labels(self):
        source = inspect.getsource(r31._canonicalize_training_record)
        loader = inspect.getsource(r31.load_executor_record)
        self.assertIn("completed_candidate_checkpoint_awaiting_fixed_R31_gate", source)
        self.assertIn("R31_candidate_gate_passed", source)
        self.assertIn("r30_original_positive_control_gate_passed", source)
        self.assertIn('record.pop("positive_control_passed", None)', source)
        self.assertIn('record.pop("all_r30_attempt_records", None)', source)
        self.assertIn("no_misleading_positive_control_passed_field", loader)


if __name__ == "__main__":
    unittest.main()
