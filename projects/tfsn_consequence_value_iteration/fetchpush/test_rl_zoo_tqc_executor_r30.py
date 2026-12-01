from __future__ import annotations

import inspect
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from . import rl_zoo_tqc_executor_r30 as r30


class _Inner:
    def __init__(self) -> None:
        self.targets = []
        self.actions = 0

    def set_target(self, _view, target) -> None:
        self.targets.append(np.asarray(target).copy())

    def act(self, _view) -> np.ndarray:
        self.actions += 1
        return np.ones(4, dtype=np.float32)


class _Model:
    def __init__(self) -> None:
        self.observations = []

    def predict(self, observation, deterministic):
        self.observations.append(
            {
                key: np.asarray(item).copy()
                for key, item in observation.items()
            }
        )
        if not deterministic:
            raise AssertionError("R30 inference must be deterministic")
        return np.ones(4, dtype=np.float32), None


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


class RLZooTQCExecutorR30Tests(unittest.TestCase):
    def test_protocol_preserves_recipe_and_declares_modern_translations(self):
        value = r30.protocol()
        recipe = r30.base.yaml.safe_load(
            r30.base.resolve(
                value["modern_execution"]["frozen_execution_config"]
            ).read_text()
        )["FetchPush-v4"]

        self.assertEqual(recipe, r30._expected_execution_recipe(value))
        self.assertIsInstance(recipe["env_wrapper"], str)
        self.assertFalse(recipe["normalize"])
        self.assertNotIn("online_sampling", recipe)
        self.assertNotIn("max_episode_length", recipe)
        self.assertEqual(recipe["buffer_size"], 1_000_000)
        self.assertEqual(recipe["batch_size"], 512)
        self.assertEqual(recipe["gamma"], 0.98)
        self.assertEqual(recipe["learning_rate"], 0.001)
        self.assertEqual(recipe["tau"], 0.005)

        published = value["published_recipe"]
        modern = value["modern_execution"]
        self.assertEqual(
            published["model_commit"],
            "64d8aad399c4e5760b5b7f04893c9410810d6a37",
        )
        self.assertEqual(
            published["rl_zoo_commit"],
            "66e473b1e6e5d5a66a0f7b37d5a5afaf3ac9223f",
        )
        self.assertEqual(published["historical_training_seed"], 54_473_545)
        self.assertEqual(value["executor_training"]["training_seed"], 20_050_001)
        self.assertFalse(modern["her_translation"]["bit_equivalent_replay_claim"])
        self.assertTrue(modern["her_translation"]["handle_timeout_termination"])
        self.assertEqual(
            modern["her_translation"]["her_virtual_transition_ratio"], 0.8
        )
        self.assertEqual(
            modern["effective_replay_capacity_translation"][
                "historical_effective_valid_transition_capacity_estimate"
            ],
            500_000,
        )
        self.assertEqual(
            modern["effective_replay_capacity_translation"][
                "modern_effective_transition_capacity"
            ],
            1_000_000,
        )
        self.assertFalse(modern["normalization_enabled"])
        self.assertFalse(modern["action_noise_added"])
        self.assertEqual(value["environment_contract"]["mujoco_version"], "3.1.6")

    def test_exact_diagnostic_controls_and_separate_budget(self):
        value = r30.protocol()
        controls = value["executor_training"]["rl_zoo_cli_controls"]
        self.assertEqual(controls["eval_freq"], 50_000)
        self.assertEqual(controls["eval_episodes"], 20)
        self.assertEqual(controls["n_eval_envs"], 5)
        self.assertEqual(controls["save_freq"], -1)
        self.assertEqual(controls["vec_env"], "dummy")
        self.assertEqual(controls["log_interval"], -1)
        self.assertEqual(controls["num_threads"], 2)
        self.assertEqual(
            value["executor_training"][
                "planned_diagnostic_evaluation_environment_steps"
            ],
            20_000,
        )
        self.assertTrue(
            value["executor_training"][
                "diagnostic_evaluation_steps_reported_separately"
            ]
        )

    def test_static_software_audit_pins_mujoco_her_and_exploration_defaults(self):
        report = r30._software_audit(r30.protocol())
        self.assertEqual(report["versions"]["mujoco"], "3.1.6")
        self.assertTrue(report["checks"]["tqc_action_noise_default_none"])
        self.assertTrue(report["checks"]["modern_her_handles_timeouts"])
        self.assertTrue(report["checks"]["her_virtual_transition_ratio"])
        self.assertTrue(report["checks"]["algorithm_defaults"])

    def test_training_command_is_exact_and_constructed_without_training(self):
        value = r30.protocol()
        command = r30._training_command(
            value, log_folder=Path("/tmp/r30-test-logs"), device="cpu"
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
        self.assertEqual(flags["--verbose"], "1")
        self.assertEqual(flags["--device"], "cpu")
        self.assertNotIn("base.train(", inspect.getsource(r30.train))

    def test_native_modulo_clock_repeats_without_rescaling(self):
        first = [r30.command_time_feature(index) for index in range(50)]
        second = [r30.command_time_feature(index) for index in range(50, 100)]
        self.assertEqual(first, second)
        self.assertEqual(first[0], 1.0)
        self.assertAlmostEqual(first[-1], 0.02)
        self.assertEqual(r30.command_time_feature(50), 1.0)
        self.assertAlmostEqual(r30.command_time_feature(99), 0.02)
        with self.assertRaises(ValueError):
            r30.command_time_feature(-1)

    def test_executor_appends_clock_and_resets_counter_on_new_target(self):
        executor = r30.TQCPushExecutor.__new__(r30.TQCPushExecutor)
        executor.model = _Model()
        executor.goal_plane_z_m = 0.42
        executor.target = np.zeros(3, dtype=np.float64)
        executor.primitive_index = 0
        executor.native_horizon = 50
        view = SimpleNamespace(
            vector=np.zeros(25, dtype=np.float64),
            achieved_goal=np.asarray([1.0, 2.0, 0.42]),
        )

        executor.set_target(view, np.asarray([1.1, 2.1]))
        for _ in range(51):
            np.testing.assert_array_equal(executor.act(view), np.ones(4))
        recorded = executor.model.observations
        self.assertEqual(recorded[0]["observation"].shape, (26,))
        self.assertEqual(recorded[0]["observation"][-1], 1.0)
        self.assertAlmostEqual(recorded[49]["observation"][-1], 0.02)
        self.assertEqual(recorded[50]["observation"][-1], 1.0)
        np.testing.assert_array_equal(
            recorded[0]["desired_goal"], np.asarray([1.1, 2.1, 0.42])
        )

        executor.set_target(view, np.asarray([1.2, 2.2, 0.43]))
        executor.act(view)
        self.assertEqual(executor.model.observations[-1]["observation"][-1], 1.0)

    def test_control_latches_success_and_resets_only_for_next_target(self):
        controller = r30.SuccessLatchedScriptedPushExecutor.__new__(
            r30.SuccessLatchedScriptedPushExecutor
        )
        controller.inner = _Inner()
        controller.success_radius_m = 0.05
        controller.target = np.zeros(3, dtype=np.float64)
        controller.latched = False
        target = np.asarray([1.0, 2.0, 0.4])
        far = SimpleNamespace(achieved_goal=np.asarray([0.8, 2.0, 0.4]))
        near = SimpleNamespace(achieved_goal=np.asarray([1.03, 2.0, 0.4]))

        controller.set_target(far, target)
        np.testing.assert_array_equal(controller.act(far), np.ones(4))
        np.testing.assert_array_equal(controller.act(near), np.zeros(4))
        np.testing.assert_array_equal(controller.act(far), np.zeros(4))
        self.assertEqual(controller.inner.actions, 1)
        controller.set_target(far, target + np.asarray([0.1, 0.0, 0.0]))
        self.assertFalse(controller.latched)
        np.testing.assert_array_equal(controller.act(far), np.ones(4))

    def test_archived_contract_checks_buffer_her_and_no_action_noise(self):
        value = r30.protocol()
        contract = {
            "num_timesteps": 1_000_000,
            "gradient_updates": 999_900,
            "learning_rate": 0.001,
            "buffer_size": 1_000_000,
            "learning_starts": 100,
            "batch_size": 512,
            "tau": 0.005,
            "gamma": 0.98,
            "train_freq": {"frequency": 1, "unit": "step"},
            "gradient_steps": 1,
            "ent_coef": "auto",
            "target_update_interval": 1,
            "target_entropy_effective": -4.0,
            "top_quantiles_to_drop_per_net": 2,
            "use_sde": False,
            "n_steps": 1,
            "replay_buffer_class": "HerReplayBuffer",
            "replay_buffer_kwargs": {
                "goal_selection_strategy": "future",
                "n_sampled_goal": 4,
            },
            "policy_kwargs": {
                "net_arch": [512, 512, 512],
                "n_critics": 2,
                "n_quantiles": 25,
                "share_features_extractor": True,
            },
            "training_seed": 20_050_001,
            "action_noise_added": False,
            "observation_vector_dimension": 26,
        }
        checks = r30._verify_archived_training_contract(contract, value)
        self.assertTrue(all(checks.values()))
        contract["action_noise_added"] = True
        with self.assertRaisesRegex(RuntimeError, "no_added_action_noise"):
            r30._verify_archived_training_contract(contract, value)

    def test_preflight_paths_are_append_only_and_attempt_associated(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "storage_preflights"
            paths = {"storage_preflight_directory": directory}
            first, first_index = r30._next_storage_preflight_path(paths, 1)
            self.assertEqual(first_index, 1)
            self.assertEqual(
                first.name, "preflight_0001_for_attempt_0001.json"
            )
            _write_json(first, {"passed": False})
            second, second_index = r30._next_storage_preflight_path(paths, 1)
            self.assertEqual(second_index, 2)
            self.assertEqual(
                second.name, "preflight_0002_for_attempt_0001.json"
            )

    def test_attempt_preflight_integrity_detects_overwrite_or_mismatch(self):
        value = r30.protocol()
        with tempfile.TemporaryDirectory() as temporary:
            preflight_path = Path(temporary) / "preflight_0001_for_attempt_0001.json"
            preflight = {
                "protocol_id": value["protocol_id"],
                "protocol_sha256": r30.sha256(r30.PROTOCOL_PATH),
                "prospective_training_attempt": 1,
                "minimum_free_bytes": 5_000_000_000,
                "passed": True,
                "attempt_directory_created_before_measurement": False,
                "immutable_append_only_record": True,
            }
            _write_json(preflight_path, preflight)
            attempt = {
                "attempt": 1,
                "status": "completed_candidate_checkpoint_awaiting_fixed_R30_gate",
                "primary_budget_eligible": False,
                "primary_E_before_candidate_gate": None,
                "storage_preflight": preflight,
                "storage_preflight_record": str(preflight_path),
                "storage_preflight_record_sha256": r30.sha256(preflight_path),
            }
            record = {"training_attempt": 1}
            checks = r30._attempt_integrity_checks(attempt, record, value)
            self.assertTrue(all(checks.values()))
            preflight["prospective_training_attempt"] = 2
            _write_json(preflight_path, preflight)
            checks = r30._attempt_integrity_checks(attempt, record, value)
            self.assertFalse(checks["storage_preflight_hash"])
            self.assertFalse(checks["storage_preflight_attempt"])

    def test_candidate_budget_remains_unbound_until_verified_gate(self):
        value = r30.protocol()
        budget = value["candidate_budget_semantics"]
        self.assertIsNone(budget["primary_E_before_candidate_gate"])
        self.assertEqual(budget["primary_E_if_gate_passes"], 1_000_000)
        self.assertIsNone(budget["primary_E_if_gate_fails"])
        self.assertTrue(budget["gate_is_binding_event"])
        self.assertEqual(value["tfsn_handoff"]["preparation_commands"], 36_000)
        self.assertEqual(
            value["tfsn_handoff"]["preparation_environment_steps"], 3_600_000
        )
        self.assertEqual(value["tfsn_handoff"]["task_time_gradient_updates"], 0)

    def test_persisted_gate_verifier_rejects_inconsistent_binding(self):
        value = r30.protocol()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = {
                "candidate_gate": root / "gate.json",
                "executor": root / "executor.json",
                "candidate_screen": root / "screen.json",
            }
            _write_json(paths["executor"], {"candidate": True})
            _write_json(paths["candidate_screen"], {"screen": True})
            gate = {
                "protocol_id": value["protocol_id"],
                "protocol_sha256": r30.sha256(r30.PROTOCOL_PATH),
                "executor_record_sha256": r30.sha256(paths["executor"]),
                "candidate_screen_sha256": r30.sha256(paths["candidate_screen"]),
                "checks": {"fixed_gate": True},
                "passed": True,
                "bound_executor_training_environment_steps_E": 1_000_000,
                "primary_budget_eligible": True,
                "candidate_training_environment_steps": 1_000_000,
                "primary_E_before_candidate_gate": None,
            }
            _write_json(paths["candidate_gate"], gate)
            with mock.patch.object(r30, "artifact_paths", return_value=paths):
                self.assertTrue(r30.verify_candidate_gate(value)["passed"])
                gate["bound_executor_training_environment_steps_E"] = None
                _write_json(paths["candidate_gate"], gate)
                with self.assertRaisesRegex(RuntimeError, "binding_matches_passed"):
                    r30.verify_candidate_gate(value)


if __name__ == "__main__":
    unittest.main()
