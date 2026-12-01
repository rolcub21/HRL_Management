#!/usr/bin/env python3
"""Frozen R30 published-recipe TQC+HER FetchPush executor pipeline.

R30 preserves the successful public Hugging Face recipe fields while making
the frozen modern-SB3 compatibility translations explicit.  The completed
training checkpoint remains a candidate, with primary ``E`` unset, until the
fixed chained gate passes.
"""

from __future__ import annotations

import argparse
import fcntl
import inspect
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from scripts.fetch.hidden_goal.runtime import (
    make_env,
    make_executor,
    robotics_source_audit,
)

from . import rl_zoo_tqc_executor as base


HERE = Path(__file__).resolve().parent
PROTOCOL_PATH = HERE / "RL_ZOO_TQC_EXECUTOR_PROTOCOL_R30.json"
TASK = base.TASK
sha256 = base.sha256


def _expected_execution_recipe(value: dict) -> dict:
    """Return the one exact mapping accepted by the R30 runner."""
    published = value["published_recipe"]["literal_effective_fields"]
    algorithm = value["modern_execution"]["explicit_algorithm_defaults"]
    policy = value["modern_execution"]["explicit_policy_contract"]
    her = value["modern_execution"]["her_translation"]
    return {
        "env_wrapper": published["env_wrapper"],
        "n_timesteps": float(published["n_timesteps"]),
        "policy": published["policy"],
        "buffer_size": int(published["buffer_size"]),
        "batch_size": int(published["batch_size"]),
        "gamma": float(published["gamma"]),
        "learning_rate": float(published["learning_rate"]),
        "tau": float(published["tau"]),
        "learning_starts": int(algorithm["learning_starts"]),
        "train_freq": int(algorithm["train_freq"]),
        "gradient_steps": int(algorithm["gradient_steps"]),
        "ent_coef": algorithm["ent_coef"],
        "target_update_interval": int(algorithm["target_update_interval"]),
        "target_entropy": algorithm["target_entropy"],
        "top_quantiles_to_drop_per_net": int(
            algorithm["top_quantiles_to_drop_per_net"]
        ),
        "use_sde": bool(algorithm["use_sde"]),
        "n_steps": int(algorithm["n_steps"]),
        "normalize": False,
        "replay_buffer_class": her["replay_buffer_class"],
        "replay_buffer_kwargs": (
            "dict(goal_selection_strategy='future', n_sampled_goal=4)"
        ),
        "policy_kwargs": (
            "dict(net_arch=[512, 512, 512], n_critics=2, "
            f"n_quantiles={int(policy['n_quantiles'])}, "
            f"share_features_extractor={bool(policy['share_features_extractor'])})"
        ),
    }


def command_time_feature(primitive_index: int, native_horizon: int = 50) -> float:
    """Native TimeFeatureWrapper clock repeated inside a longer command."""
    primitive_index = int(primitive_index)
    native_horizon = int(native_horizon)
    if primitive_index < 0:
        raise ValueError("R30 primitive index must be non-negative")
    if native_horizon <= 0:
        raise ValueError("R30 native horizon must be positive")
    return 1.0 - ((primitive_index % native_horizon) / native_horizon)


def protocol() -> dict:
    value = base.load_json(PROTOCOL_PATH)
    reference = base.resolve(value["method_reference"])
    execution = value["modern_execution"]
    config = base.resolve(execution["frozen_execution_config"])
    implementation = value["implementation"]
    checks = {
        "reference_hash": sha256(reference) == value["method_reference_sha256"],
        "config_hash": sha256(config)
        == execution["frozen_execution_config_sha256"],
        "runner_hash": sha256(base.resolve(implementation["runner"]))
        == implementation["runner_sha256"],
        "shared_runner_hash": sha256(base.resolve(implementation["shared_runner"]))
        == implementation["shared_runner_sha256"],
        "screen_metric_helper_hash": sha256(
            base.resolve(implementation["screen_metric_helper"])
        )
        == implementation["screen_metric_helper_sha256"],
        "protocol_id": value["protocol_id"]
        == "fetchpush_rl_zoo_tqc_her_hf_executor_r30",
        "environment": value["environment_contract"]["environment"]
        == "FetchPush-v4",
        "published_environment": value["published_recipe"][
            "source_environment_key"
        ]
        == "FetchPush-v1",
        "one_million_training_steps": int(
            value["executor_training"]["environment_steps"]
        )
        == 1_000_000,
        "native_training_horizon": int(
            value["executor_training"]["native_max_episode_steps"]
        )
        == 50,
        "fresh_training_seed": int(value["executor_training"]["training_seed"])
        == 20_050_001,
        "historical_seed_declared": int(
            value["published_recipe"]["historical_training_seed"]
        )
        == 54_473_545,
        "modern_her_semantics_declared": value["modern_execution"][
            "her_translation"
        ]["bit_equivalent_replay_claim"]
        is False
        and value["modern_execution"]["her_translation"][
            "handle_timeout_termination"
        ]
        is True
        and float(
            value["modern_execution"]["her_translation"][
                "her_virtual_transition_ratio"
            ]
        )
        == 0.8,
        "effective_capacity_change_declared": value["modern_execution"][
            "effective_replay_capacity_translation"
        ]["historical_effective_valid_transition_capacity_estimate"]
        == 500_000
        and value["modern_execution"]["effective_replay_capacity_translation"][
            "modern_effective_transition_capacity"
        ]
        == 1_000_000
        and value["modern_execution"]["effective_replay_capacity_translation"][
            "capacity_equivalent_claim"
        ]
        is False,
        "fresh_screen_seeds": int(value["chained_screen"]["start_seed"])
        == 20_051_001
        and int(value["chained_screen"]["goal_seed"]) == 20_052_001,
        "fresh_inference_seeds": value["inference_audit"][
            "reset_seed_range_inclusive"
        ]
        == [20_053_001, 20_053_016],
        "native_modulo_clock": value["command_time_feature"]["formula"]
        == "1 - ((primitive_index mod 50) / 50)"
        and int(value["command_time_feature"]["internal_wrap_primitive_index"])
        == 50
        and not bool(
            value["command_time_feature"]["physical_reset_at_internal_wrap"]
        ),
        "clock_reset_on_target": bool(
            value["command_time_feature"]["counter_reset_on_set_target"]
        ),
        "screen_steps": int(
            value["chained_screen"]["environment_steps_per_controller"]
        )
        == 51_200,
        "candidate_absolute_floor": float(
            value["chained_screen"]["candidate_gate"][
                "minimum_first_command_goal_success_rate"
            ]
        )
        == 0.8,
        "candidate_second_no_worse": float(
            value["chained_screen"]["candidate_gate"][
                "minimum_second_to_first_success_rate_ratio"
            ]
        )
        == 1.0,
        "candidate_catastrophe_gate": float(
            value["chained_screen"]["candidate_gate"][
                "maximum_catastrophic_chain_rate"
            ]
        )
        == 0.05,
        "success_latched_control": value["chained_screen"]["positive_control"][
            "controller"
        ]
        == "success_latched_scripted_R17_PushExecutor",
        "diagnostic_controls": value["executor_training"][
            "rl_zoo_cli_controls"
        ]["eval_freq"]
        == 50_000
        and value["executor_training"]["rl_zoo_cli_controls"]["eval_episodes"]
        == 20
        and value["executor_training"]["rl_zoo_cli_controls"]["n_eval_envs"]
        == 5
        and value["executor_training"]["rl_zoo_cli_controls"]["num_threads"]
        == 2
        and int(
            value["executor_training"][
                "planned_diagnostic_evaluation_environment_steps"
            ]
        )
        == 20_000,
        "historical_cli_controls_preserved": {
            key: value["executor_training"]["rl_zoo_cli_controls"][key]
            for key in (
                "eval_freq",
                "eval_episodes",
                "n_eval_envs",
                "save_freq",
                "vec_env",
                "log_interval",
                "num_threads",
            )
        }
        == {
            key: value["published_recipe"]["literal_historical_cli_controls"][
                key
            ]
            for key in (
                "eval_freq",
                "eval_episodes",
                "n_eval_envs",
                "save_freq",
                "vec_env",
                "log_interval",
                "num_threads",
            )
        },
        "candidate_E_is_null": value["candidate_budget_semantics"][
            "primary_E_before_candidate_gate"
        ]
        is None,
        "gate_binds_E": bool(
            value["candidate_budget_semantics"]["gate_is_binding_event"]
        )
        and int(value["candidate_budget_semantics"]["primary_E_if_gate_passes"])
        == 1_000_000,
        "storage_preflight": int(
            value["storage_preflight"][
                "minimum_free_bytes_before_attempt_creation"
            ]
        )
        == 5_000_000_000,
        "full_preparation": int(value["tfsn_handoff"]["preparation_commands"])
        == 36_000
        and int(value["tfsn_handoff"]["preparation_environment_steps"])
        == 3_600_000,
        "zero_task_updates": int(
            value["tfsn_handoff"]["task_time_gradient_updates"]
        )
        == 0,
        "no_efficiency_claim": not bool(
            value["comparison_budget_if_gate_passes"][
                "fetchpush_efficiency_claim_permitted"
            ]
        ),
    }
    mapping = base.yaml.safe_load(config.read_text())
    checks["single_v4_recipe"] = set(mapping) == {"FetchPush-v4"}
    actual = mapping.get("FetchPush-v4")
    checks["exact_execution_recipe"] = actual == _expected_execution_recipe(value)
    if actual is not None:
        published = value["published_recipe"]["literal_effective_fields"]
        checks["published_numeric_fields_preserved"] = all(
            actual[key] == published[key]
            for key in (
                "n_timesteps",
                "policy",
                "buffer_size",
                "batch_size",
                "gamma",
                "learning_rate",
                "tau",
            )
        )
        checks["published_wrapper_preserved"] = (
            actual["env_wrapper"] == published["env_wrapper"]
        )
        checks["normalization_explicitly_disabled"] = actual.get("normalize") is False
        checks["legacy_only_fields_not_forwarded"] = not any(
            key in actual
            for key in value["published_recipe"]["legacy_source_only_fields"]
        )
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R30 protocol invariants failed: {failed}")
    return value


def _install_r30() -> None:
    """Point shared, hash-pinned screen machinery at R30 in this process."""
    base.PROTOCOL_PATH = PROTOCOL_PATH
    base.protocol = protocol


class SuccessLatchedScriptedPushExecutor:
    """R17 positive control with a per-command success latch."""

    def __init__(self, success_radius_m: float = 0.05) -> None:
        self.inner = make_executor(TASK)
        self.success_radius_m = float(success_radius_m)
        self.target = np.zeros(3, dtype=np.float64)
        self.latched = False

    def set_target(self, view, target: np.ndarray) -> None:
        raw = np.asarray(target, dtype=np.float64).reshape(-1)
        if raw.size != 3:
            raise ValueError("R30 positive-control target must contain XYZ")
        self.target = raw.copy()
        self.latched = False
        self.inner.set_target(view, raw)

    def act(self, view) -> np.ndarray:
        achieved = np.asarray(view.achieved_goal, dtype=np.float64).reshape(3)
        if np.linalg.norm(achieved - self.target) <= self.success_radius_m:
            self.latched = True
        if self.latched:
            return np.zeros(4, dtype=np.float32)
        return np.asarray(self.inner.act(view), dtype=np.float32).reshape(4)


def artifact_paths(value: dict | None = None) -> dict[str, Path]:
    _install_r30()
    value = protocol() if value is None else value
    paths = base.artifact_paths(value)
    paths["storage_preflight_directory"] = paths["root"] / value["artifacts"][
        "storage_preflight_directory"
    ]
    return paths


def _software_audit(value: dict) -> dict:
    import mujoco
    from sb3_contrib import TQC
    from sb3_contrib.common.wrappers import TimeFeatureWrapper
    from sb3_contrib.tqc.policies import MultiInputPolicy
    from stable_baselines3.her.her_replay_buffer import HerReplayBuffer

    paths = base._implementation_paths()
    paths.update(
        {
            "tqc_policy": Path(inspect.getfile(MultiInputPolicy)).resolve(),
            "time_feature": Path(inspect.getfile(TimeFeatureWrapper)).resolve(),
            "her_replay_buffer": Path(inspect.getfile(HerReplayBuffer)).resolve(),
        }
    )
    pinned = value["pinned_implementation"]
    versions = base.package_versions()
    versions["mujoco"] = mujoco.__version__
    contract = value["environment_contract"]
    tqc_signature = inspect.signature(TQC.__init__).parameters
    policy_signature = inspect.signature(MultiInputPolicy.__init__).parameters
    her_signature = inspect.signature(HerReplayBuffer.__init__).parameters
    algorithm = value["modern_execution"]["explicit_algorithm_defaults"]
    default_checks = {
        name: tqc_signature[name].default == expected
        for name, expected in algorithm.items()
    }
    checks = {
        "stable_baselines3_version": versions["stable-baselines3"]
        == contract["stable_baselines3_version"],
        "sb3_contrib_version": versions["sb3-contrib"]
        == contract["sb3_contrib_version"],
        "rl_zoo3_version": versions["rl-zoo3"] == contract["rl_zoo3_version"],
        "gymnasium_version": versions["gymnasium"] == contract["gymnasium_version"],
        "torch_version": versions["torch"] == contract["torch_version"],
        "mujoco_version": versions["mujoco"] == contract["mujoco_version"],
        "tqc_source": sha256(paths["tqc"])
        == pinned["installed_tqc_source_sha256"],
        "tqc_policy_source": sha256(paths["tqc_policy"])
        == pinned["installed_tqc_policy_source_sha256"],
        "time_feature_source": sha256(paths["time_feature"])
        == pinned["installed_time_feature_source_sha256"],
        "her_replay_buffer_source": sha256(paths["her_replay_buffer"])
        == pinned["installed_her_replay_buffer_source_sha256"],
        "zoo_train_source": sha256(paths["zoo_train"])
        == pinned["installed_rl_zoo_train_source_sha256"],
        "zoo_exp_manager_source": sha256(paths["zoo_exp_manager"])
        == pinned["installed_rl_zoo_exp_manager_source_sha256"],
        "algorithm_defaults": all(default_checks.values()),
        "tqc_action_noise_default_none": tqc_signature["action_noise"].default
        is None
        and value["modern_execution"]["action_noise_added"] is False,
        "modern_her_online_only": "online_sampling" not in her_signature,
        "modern_her_no_max_episode_length": "max_episode_length"
        not in her_signature,
        "modern_her_future_default": her_signature[
            "goal_selection_strategy"
        ].default
        == "future",
        "modern_her_four_goals_default": her_signature["n_sampled_goal"].default
        == 4,
        "modern_her_handles_timeouts": her_signature[
            "handle_timeout_termination"
        ].default
        is True
        and value["modern_execution"]["her_translation"][
            "handle_timeout_termination"
        ]
        is True,
        "her_virtual_transition_ratio": float(
            value["modern_execution"]["her_translation"][
                "her_virtual_transition_ratio"
            ]
        )
        == 4.0 / 5.0,
        "policy_quantiles_default": policy_signature["n_quantiles"].default
        == 25,
        "shared_features_is_explicit_override": policy_signature[
            "share_features_extractor"
        ].default
        is False
        and value["modern_execution"]["explicit_policy_contract"][
            "share_features_extractor"
        ]
        is True,
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R30 software audit failed: {failed}")
    return {
        "versions": versions,
        "paths": {name: str(path) for name, path in paths.items()},
        "hashes": {name: sha256(path) for name, path in paths.items()},
        "algorithm_default_checks": default_checks,
        "checks": checks,
    }


def _make_time_feature_env():
    from sb3_contrib.common.wrappers import TimeFeatureWrapper

    return TimeFeatureWrapper(make_env(TASK, 50))


def audit() -> dict:
    import gymnasium as gym
    import gymnasium_robotics

    _install_r30()
    value = protocol()
    software = _software_audit(value)
    source = robotics_source_audit(require_commit=True)
    gym.register_envs(gymnasium_robotics)
    spec = gym.spec("FetchPush-v4")
    env = _make_time_feature_env()
    try:
        observation, _info = env.reset(
            seed=int(value["executor_training"]["training_seed"])
        )
        obs_vector = np.asarray(observation["observation"])
        checks = {
            "robotics_source": source["source_commit"]
            == value["environment_contract"]["gymnasium_robotics_commit"],
            "native_episode_horizon": int(spec.max_episode_steps)
            == int(value["environment_contract"]["native_max_episode_steps"]),
            "action_shape": tuple(env.action_space.shape) == (4,),
            "observation_keys": sorted(observation)
            == ["achieved_goal", "desired_goal", "observation"],
            "time_feature_added_once": obs_vector.shape == (26,),
            "initial_time_feature": float(obs_vector[-1]) == 1.0,
            "native_success_radius": float(env.unwrapped.distance_threshold)
            == float(value["chained_screen"]["success_radius_m"]),
            "no_downstream_evaluation_goals": not bool(
                value["evaluation_goals_used_for_executor_training_or_screening"]
            ),
            "no_hidden_task_reward": not bool(
                value["hidden_task_reward_used_for_executor_training_or_screening"]
            ),
        }
    finally:
        env.close()
    r28 = value["superseded_r28_evidence"]
    r28_checks = {}
    for name in ("protocol", "checkpoint", "candidate_screen", "failed_gate"):
        path = base.resolve(r28[name])
        r28_checks[f"{name}_exists"] = path.is_file()
        r28_checks[f"{name}_hash"] = path.is_file() and sha256(path) == r28[
            f"{name}_sha256"
        ]
    gate_path = base.resolve(r28["failed_gate"])
    r28_checks["gate_failed"] = gate_path.is_file() and not bool(
        base.load_json(gate_path)["passed"]
    )
    checks.update({f"r28_{name}": passed for name, passed in r28_checks.items()})
    report = {
        "schema_version": 1,
        "protocol_id": value["protocol_id"],
        "protocol": str(PROTOCOL_PATH.resolve()),
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "method_reference": str(base.resolve(value["method_reference"])),
        "method_reference_sha256": value["method_reference_sha256"],
        "published_recipe": value["published_recipe"],
        "modern_execution": value["modern_execution"],
        "software": software,
        "robotics_source": source,
        "superseded_r28_checks": r28_checks,
        "checks": checks,
        "passed": all(checks.values()),
        "literal_reward_free_claim": False,
        "reward_free_with_respect_to_downstream_hidden_task": True,
        "primary_E_before_candidate_gate": None,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        raise RuntimeError("R30 audit failed")
    return report


def freeze_screen_bank() -> dict:
    _install_r30()
    return base.freeze_screen_bank()


def verify_screen_bank(value: dict | None = None) -> dict:
    _install_r30()
    return base.verify_screen_bank(protocol() if value is None else value)


def screen_positive_control() -> dict:
    _install_r30()
    value = protocol()
    paths = base.artifact_paths(value)
    if paths["attempts"].exists() or paths["checkpoint"].exists():
        raise RuntimeError("positive control must be completed before R30 training")
    radius = float(
        value["chained_screen"]["positive_control"]["success_latch_radius_m"]
    )
    return base._screen_controller(
        controller_label="success_latched_scripted_R17_positive_control_R30",
        controller_factory=lambda: SuccessLatchedScriptedPushExecutor(radius),
        output=paths["control_screen"],
        deterministic=True,
    )


def gate_positive_control() -> dict:
    _install_r30()
    value = protocol()
    paths = base.artifact_paths(value)
    manifest = base.verify_screen_bank(value)
    if not paths["control_screen"].is_file():
        raise RuntimeError("run the R30 success-latched positive control first")
    screen = base.load_json(paths["control_screen"])
    config = value["chained_screen"]["positive_control"]
    checks = {
        "same_frozen_bank": screen["screen_bank_sha256"]
        == manifest["bank_sha256"],
        "success_latched_controller": screen["controller"]
        == "success_latched_scripted_R17_positive_control_R30",
        "first_command_sanity": float(screen["first_command_goal_success_rate"])
        >= float(config["minimum_first_command_goal_success_rate"]),
        "second_command_sanity": float(screen["second_command_goal_success_rate"])
        >= float(config["minimum_second_command_goal_success_rate"]),
        "catastrophe_sanity": float(screen["catastrophic_chain_rate"])
        <= float(config["maximum_catastrophic_chain_rate"]),
        "exact_interaction_budget": int(screen["screen_environment_steps"])
        == int(value["chained_screen"]["environment_steps_per_controller"]),
        "no_evaluation_goals": not bool(screen["evaluation_goal_bank_accessed"]),
        "no_hidden_reward": not bool(screen["hidden_task_reward_used"]),
    }
    passed = all(checks.values())
    payload = {
        "schema_version": 1,
        "protocol_id": value["protocol_id"],
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "control_screen": str(paths["control_screen"].resolve()),
        "control_screen_sha256": sha256(paths["control_screen"]),
        "screen_bank_sha256": manifest["bank_sha256"],
        "thresholds_frozen_before_executor_training": {
            key: config[key]
            for key in (
                "minimum_first_command_goal_success_rate",
                "minimum_second_command_goal_success_rate",
                "maximum_catastrophic_chain_rate",
            )
        },
        "checks": checks,
        "passed": passed,
        "next_action": (
            "train_R30_candidate_without_changing_recipe_clock_or_bank"
            if passed
            else "stop_without_executor_training_and_do_not_redraw_R30_bank"
        ),
    }
    base.atomic_json(paths["control_gate"], payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def verify_positive_control_gate(value: dict | None = None) -> dict:
    _install_r30()
    value = protocol() if value is None else value
    paths = base.artifact_paths(value)
    if not paths["control_gate"].is_file():
        raise RuntimeError("R30 success-latched positive-control gate is missing")
    gate = base.load_json(paths["control_gate"])
    checks = {
        "protocol": gate["protocol_sha256"] == sha256(PROTOCOL_PATH),
        "protocol_id": gate["protocol_id"] == value["protocol_id"],
        "passed": bool(gate["passed"]),
        "screen_hash": gate["control_screen_sha256"]
        == sha256(paths["control_screen"]),
        "bank_hash": gate["screen_bank_sha256"]
        == base.verify_screen_bank(value)["bank_sha256"],
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R30 positive-control preflight failed: {failed}")
    return gate


def prepare() -> dict:
    """Run all frozen, pre-training R30 preparation in order."""
    audit()
    freeze_screen_bank()
    screen_positive_control()
    return gate_positive_control()


def load_inference_model(checkpoint: Path, *, device: str = "cpu"):
    return base.load_inference_model(checkpoint, device=device)


def audit_inference_equivalence(checkpoint: Path) -> dict:
    import torch
    from sb3_contrib import TQC

    value = protocol()
    checkpoint = Path(checkpoint).resolve()
    env = _make_time_feature_env()
    try:
        reference = TQC.load(
            str(checkpoint),
            env=env,
            device="cpu",
            custom_objects={"buffer_size": 1},
        )
        candidate = load_inference_model(checkpoint, device="cpu")
        reference_state = reference.policy.state_dict()
        candidate_state = candidate.policy.state_dict()
        same_keys = tuple(reference_state) == tuple(candidate_state)
        exact_state = same_keys and all(
            torch.equal(reference_state[key], candidate_state[key])
            for key in reference_state
        )
        first_seed, last_seed = value["inference_audit"][
            "reset_seed_range_inclusive"
        ]
        maximum_delta = 0.0
        time_features = []
        for seed in range(int(first_seed), int(last_seed) + 1):
            observation, _info = env.reset(seed=seed)
            time_features.append(float(observation["observation"][-1]))
            reference_action, _state = reference.predict(
                observation, deterministic=True
            )
            candidate_action, _state = candidate.predict(
                observation, deterministic=True
            )
            maximum_delta = max(
                maximum_delta,
                float(np.max(np.abs(reference_action - candidate_action))),
            )
    finally:
        env.close()
    report = {
        "checkpoint_sha256": sha256(checkpoint),
        "policy_state_dict_keys_identical": bool(same_keys),
        "policy_state_dict_exact": bool(exact_state),
        "deterministic_action_reset_seed_range_inclusive": [
            int(first_seed),
            int(last_seed),
        ],
        "all_reset_time_features_equal_one": all(
            feature == 1.0 for feature in time_features
        ),
        "deterministic_action_maximum_absolute_difference": maximum_delta,
        "environment_steps": 0,
        "passed": bool(
            exact_state
            and maximum_delta == 0.0
            and all(feature == 1.0 for feature in time_features)
        ),
    }
    if not report["passed"]:
        raise RuntimeError(f"R30 inference equivalence failed: {report}")
    return report


def _load_final_training_model(checkpoint: Path, *, device: str):
    from sb3_contrib import TQC

    env = _make_time_feature_env()
    model = TQC.load(
        str(checkpoint),
        env=env,
        device=device,
        custom_objects={"buffer_size": 1},
    )
    # RL Zoo 2.7 serializes ConstantSchedule here.  The shared runner only
    # reads this value for its immutable model contract, so expose its exact
    # scalar without changing the saved policy or optimizer.
    if not isinstance(model.learning_rate, (int, float)):
        model.learning_rate = float(model.lr_schedule(1.0))
    return model, env


def _verify_saved_recipe(saved_config: Path, value: dict) -> dict:
    # RL Zoo writes an OrderedDict with a Python YAML tag.  This is a local,
    # hash-bound training artifact rather than untrusted input.
    saved = base.yaml.unsafe_load(saved_config.read_text())
    expected = _expected_execution_recipe(value)
    checks = {
        key: saved.get(key) == expected_value
        for key, expected_value in expected.items()
    }
    checks["no_extra_recipe_keys"] = set(saved) == set(expected)
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"RL Zoo saved an unexpected R30 recipe: {failed}")
    return {"saved_config": str(saved_config.resolve()), "checks": checks}


def _archived_training_contract(checkpoint: Path) -> dict:
    """Read saved training fields without the audit-only buffer-size override."""
    from stable_baselines3.common.save_util import load_from_zip_file

    data, _params, _pytorch_variables = load_from_zip_file(
        str(Path(checkpoint).resolve()), device="cpu"
    )
    learning_rate = data["learning_rate"]
    if isinstance(learning_rate, (int, float)):
        learning_rate_value = float(learning_rate)
    else:
        learning_rate_value = float(learning_rate(1.0))
    train_freq = data["train_freq"]
    replay_buffer_class = data["replay_buffer_class"]
    observation_space = data["observation_space"]
    return {
        "source": "stable_baselines3.load_from_zip_file_archived_data",
        "num_timesteps": int(data["num_timesteps"]),
        "gradient_updates": int(data["_n_updates"]),
        "learning_rate": learning_rate_value,
        "buffer_size": int(data["buffer_size"]),
        "learning_starts": int(data["learning_starts"]),
        "batch_size": int(data["batch_size"]),
        "tau": float(data["tau"]),
        "gamma": float(data["gamma"]),
        "train_freq": {
            "frequency": int(train_freq.frequency),
            "unit": str(train_freq.unit.value),
        },
        "gradient_steps": int(data["gradient_steps"]),
        "ent_coef": str(data["ent_coef"]),
        "target_update_interval": int(data["target_update_interval"]),
        "target_entropy_effective": float(data["target_entropy"]),
        "top_quantiles_to_drop_per_net": int(
            data["top_quantiles_to_drop_per_net"]
        ),
        "use_sde": bool(data["use_sde"]),
        "n_steps": int(data["n_steps"]),
        "replay_buffer_class": replay_buffer_class.__name__,
        "replay_buffer_kwargs": dict(data["replay_buffer_kwargs"]),
        "policy_kwargs": dict(data["policy_kwargs"]),
        "training_seed": int(data["seed"]),
        "action_noise_added": data["action_noise"] is not None,
        "observation_vector_dimension": int(
            observation_space.spaces["observation"].shape[0]
        ),
        "audit_model_load_buffer_size_override": 1,
        "audit_model_load_override_is_not_training_buffer_size": True,
    }


def _verify_archived_training_contract(contract: dict, value: dict) -> dict:
    published = value["published_recipe"]["literal_effective_fields"]
    algorithm = value["modern_execution"]["explicit_algorithm_defaults"]
    policy = value["modern_execution"]["explicit_policy_contract"]
    her = value["modern_execution"]["her_translation"]
    policy_kwargs = contract["policy_kwargs"]
    checks = {
        "training_steps": contract["num_timesteps"] == 1_000_000,
        "learning_rate": contract["learning_rate"]
        == float(published["learning_rate"]),
        "training_buffer_size": contract["buffer_size"]
        == int(published["buffer_size"]),
        "learning_starts": contract["learning_starts"]
        == int(algorithm["learning_starts"]),
        "batch_size": contract["batch_size"] == int(published["batch_size"]),
        "tau": contract["tau"] == float(published["tau"]),
        "gamma": contract["gamma"] == float(published["gamma"]),
        "train_freq": contract["train_freq"]
        == {"frequency": int(algorithm["train_freq"]), "unit": "step"},
        "gradient_steps": contract["gradient_steps"]
        == int(algorithm["gradient_steps"]),
        "ent_coef": contract["ent_coef"] == algorithm["ent_coef"],
        "target_update_interval": contract["target_update_interval"]
        == int(algorithm["target_update_interval"]),
        "target_entropy_effective": contract["target_entropy_effective"]
        == -4.0,
        "top_quantiles": contract["top_quantiles_to_drop_per_net"]
        == int(algorithm["top_quantiles_to_drop_per_net"]),
        "use_sde": contract["use_sde"] is bool(algorithm["use_sde"]),
        "n_steps": contract["n_steps"] == int(algorithm["n_steps"]),
        "her_class": contract["replay_buffer_class"]
        == her["replay_buffer_class"],
        "her_kwargs": contract["replay_buffer_kwargs"]
        == her["replay_buffer_kwargs"],
        "net_arch": policy_kwargs.get("net_arch")
        == published["policy_kwargs"]["net_arch"],
        "n_critics": int(policy_kwargs.get("n_critics", -1))
        == int(published["policy_kwargs"]["n_critics"]),
        "n_quantiles": int(policy_kwargs.get("n_quantiles", -1))
        == int(policy["n_quantiles"]),
        "share_features": policy_kwargs.get("share_features_extractor")
        is bool(policy["share_features_extractor"]),
        "training_seed": contract["training_seed"]
        == int(value["executor_training"]["training_seed"]),
        "time_feature_dimension": contract["observation_vector_dimension"] == 26,
        "no_added_action_noise": contract["action_noise_added"] is False
        and value["modern_execution"]["action_noise_added"] is False
        and published["action_noise_added"] is False,
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R30 archived training contract changed: {failed}")
    return checks


def _candidate_policy_contract(checkpoint: Path) -> dict:
    model = load_inference_model(checkpoint, device="cpu")
    return {
        "observation_vector_dimension": int(
            model.observation_space.spaces["observation"].shape[0]
        ),
        "n_quantiles": int(model.critic.n_quantiles),
        "n_critics": int(model.critic.n_critics),
        "share_features_extractor": bool(
            model.policy.share_features_extractor
        ),
    }


def _next_storage_preflight_path(
    paths: dict[str, Path], prospective_attempt: int
) -> tuple[Path, int]:
    """Allocate an append-only preflight name while the caller holds the lock."""
    preflight_directory = paths["storage_preflight_directory"]
    existing_preflights = (
        sorted(preflight_directory.glob("preflight_*.json"))
        if preflight_directory.is_dir()
        else []
    )
    preflight_indices = []
    for existing in existing_preflights:
        try:
            preflight_indices.append(int(existing.stem.split("_")[1]))
        except (IndexError, ValueError):
            raise RuntimeError(
                f"unexpected R30 storage preflight filename: {existing.name}"
            )
    preflight_index = max(preflight_indices, default=0) + 1
    preflight_path = preflight_directory / (
        f"preflight_{preflight_index:04d}_for_attempt_"
        f"{int(prospective_attempt):04d}.json"
    )
    if preflight_path.exists():
        raise RuntimeError("R30 storage preflight record already exists")
    return preflight_path, preflight_index


def _training_command(
    value: dict, *, log_folder: Path, device: str
) -> list[str]:
    """Build the exact frozen RL Zoo command without starting a subprocess."""
    config = base.resolve(value["modern_execution"]["frozen_execution_config"])
    controls = value["executor_training"]["rl_zoo_cli_controls"]
    return [
        sys.executable,
        "-m",
        "rl_zoo3.train",
        "--algo",
        "tqc",
        "--env",
        "FetchPush-v4",
        "--conf-file",
        str(config),
        "--gym-packages",
        "gymnasium_robotics",
        "--seed",
        str(value["executor_training"]["training_seed"]),
        "--log-folder",
        str(log_folder),
        "--device",
        device,
        "--eval-freq",
        str(controls["eval_freq"]),
        "--eval-episodes",
        str(controls["eval_episodes"]),
        "--n-eval-envs",
        str(controls["n_eval_envs"]),
        "--save-freq",
        str(controls["save_freq"]),
        "--vec-env",
        controls["vec_env"],
        "--log-interval",
        str(controls["log_interval"]),
        "--num-threads",
        str(controls["num_threads"]),
        "--verbose",
        str(value["published_recipe"]["literal_historical_cli_controls"]["verbose"]),
    ]


def train(device: str) -> dict:
    """Train one R30 candidate and keep primary E null pending its gate."""
    _install_r30()
    value = protocol()
    audit()
    manifest = verify_screen_bank(value)
    control_gate = verify_positive_control_gate(value)
    paths = artifact_paths(value)
    if paths["executor"].is_file():
        record = load_executor_record(value)
        print(json.dumps(record, indent=2, sort_keys=True))
        return record
    if paths["checkpoint"].exists():
        raise RuntimeError("R30 candidate checkpoint exists without its record")
    if paths["candidate_screen"].exists() or paths["candidate_gate"].exists():
        raise RuntimeError("R30 screen artifacts exist before candidate training")

    paths["training_lock"].parent.mkdir(parents=True, exist_ok=True)
    lock = paths["training_lock"].open("a+")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        lock.close()
        raise RuntimeError("another R30 FetchPush training attempt is running") from error

    attempts = base._attempt_metadata(paths)
    attempt_index = len(attempts) + 1
    attempt_dir = paths["attempts"] / f"attempt_{attempt_index:04d}"
    metadata_path = paths["attempts"] / f"attempt_{attempt_index:04d}.json"
    if attempt_dir.exists() or metadata_path.exists():
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()
        raise RuntimeError("R30 attempt directory already exists")

    # Preflight records are append-only.  A failed launch does not create an
    # attempt, so include a monotonically increasing launch index as well as
    # the prospective attempt index to prevent a later retry from overwriting
    # the evidence referenced by an earlier attempt.
    try:
        preflight_path, preflight_index = _next_storage_preflight_path(
            paths, attempt_index
        )
    except RuntimeError:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()
        raise

    minimum_free_bytes = int(
        value["storage_preflight"]["minimum_free_bytes_before_attempt_creation"]
    )
    storage_parent = paths["root"].parent
    disk = shutil.disk_usage(storage_parent)
    storage_preflight = {
        "schema_version": 1,
        "protocol_id": value["protocol_id"],
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "filesystem_path": str(storage_parent.resolve()),
        "total_bytes": int(disk.total),
        "used_bytes": int(disk.used),
        "free_bytes": int(disk.free),
        "minimum_free_bytes": minimum_free_bytes,
        "passed": int(disk.free) >= minimum_free_bytes,
        "measured_unix_time": time.time(),
        "preflight_index": preflight_index,
        "prospective_training_attempt": attempt_index,
        "attempt_directory_created_before_measurement": False,
        "measured_while_holding_training_lock": True,
        "immutable_append_only_record": True,
    }
    base.atomic_json(preflight_path, storage_preflight)
    if not storage_preflight["passed"]:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()
        raise RuntimeError(
            "R30 storage preflight failed before attempt creation: "
            f"{disk.free} < {minimum_free_bytes} free bytes"
        )

    attempt_dir.mkdir(parents=True)
    log_folder = attempt_dir / "rl_zoo_logs"
    command = _training_command(value, log_folder=log_folder, device=device)
    started = time.time()
    metadata = {
        "schema_version": 1,
        "protocol_id": value["protocol_id"],
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "attempt": attempt_index,
        "status": "running_candidate_training",
        "primary_budget_eligible": False,
        "primary_E_before_candidate_gate": None,
        "command": command,
        "training_seed": int(value["executor_training"]["training_seed"]),
        "target_training_environment_steps": int(
            value["executor_training"]["environment_steps"]
        ),
        "storage_preflight": storage_preflight,
        "storage_preflight_record": str(preflight_path.resolve()),
        "storage_preflight_record_sha256": sha256(preflight_path),
        "started_unix_time": started,
    }
    base.atomic_json(metadata_path, metadata)
    try:
        completed = subprocess.run(command, check=False)
        metadata["subprocess_returncode"] = int(completed.returncode)
        metadata["completed_episode_training_steps_lower_bound"] = (
            base._completed_monitor_steps(attempt_dir)
        )
        final_models = sorted(
            log_folder.glob("tqc/FetchPush-v4_*/FetchPush-v4.zip")
        )
        if completed.returncode != 0 or len(final_models) != 1:
            metadata.update(
                {
                    "status": "failed_or_interrupted_development_attempt",
                    "finished_unix_time": time.time(),
                    "final_model_candidates": [
                        str(path) for path in final_models
                    ],
                }
            )
            base.atomic_json(metadata_path, metadata)
            raise RuntimeError(
                "RL Zoo R30 training did not produce one completed candidate model"
            )

        original_checkpoint = final_models[0]
        run_dir = original_checkpoint.parent
        saved_config = base._find_single(run_dir, "FetchPush-v4/config.yml")
        saved_recipe_audit = _verify_saved_recipe(saved_config, value)
        model_contract = _archived_training_contract(original_checkpoint)
        archived_contract_checks = _verify_archived_training_contract(
            model_contract, value
        )
        training_steps = int(model_contract["num_timesteps"])
        gradient_updates = int(model_contract["gradient_updates"])
        model, env = _load_final_training_model(
            original_checkpoint, device="cpu"
        )
        try:
            normalization_enabled = model.get_vec_normalize_env() is not None
            policy_contract = {
                "observation_vector_dimension": int(
                    model.observation_space.spaces["observation"].shape[0]
                ),
                "n_quantiles": int(model.critic.n_quantiles),
                "n_critics": int(model.critic.n_critics),
                "share_features_extractor": bool(
                    model.policy.share_features_extractor
                ),
            }
        finally:
            env.close()

        if training_steps != int(value["executor_training"]["environment_steps"]):
            metadata.update(
                {
                    "status": "interrupted_partial_model_development_attempt",
                    "observed_training_environment_steps": training_steps,
                    "observed_gradient_updates": gradient_updates,
                    "finished_unix_time": time.time(),
                }
            )
            base.atomic_json(metadata_path, metadata)
            raise RuntimeError(
                f"RL Zoo R30 stopped at {training_steps}, not 1,000,000 steps"
            )

        expected_policy = value["modern_execution"]["explicit_policy_contract"]
        expected_policy_contract = {
            "observation_vector_dimension": 26,
            "n_quantiles": int(expected_policy["n_quantiles"]),
            "n_critics": 2,
            "share_features_extractor": bool(
                expected_policy["share_features_extractor"]
            ),
        }
        if policy_contract != expected_policy_contract:
            raise RuntimeError(
                f"R30 candidate policy contract changed: {policy_contract}"
            )
        if normalization_enabled:
            raise RuntimeError("R30 unexpectedly created a VecNormalize wrapper")
        if model_contract["replay_buffer_class"] != "HerReplayBuffer":
            raise RuntimeError("R30 did not use the modern HerReplayBuffer")
        model_contract["normalization_enabled"] = False
        model_contract["archived_contract_checks"] = archived_contract_checks
        model_contract["target_entropy_configured"] = "auto"
        model_contract["target_entropy_configured_source"] = (
            "exact_RL_Zoo_saved_config_audit_not_inferred_from_archived_numeric_value"
        )
        model_contract["her_virtual_transition_ratio"] = float(
            value["modern_execution"]["her_translation"][
                "her_virtual_transition_ratio"
            ]
        )
        model_contract["handle_timeout_termination"] = bool(
            value["modern_execution"]["her_translation"][
                "handle_timeout_termination"
            ]
        )

        diagnostic_evaluation = base._evaluation_interactions(run_dir)
        expected_diagnostic_steps = int(
            value["executor_training"][
                "planned_diagnostic_evaluation_environment_steps"
            ]
        )
        if diagnostic_evaluation["environment_steps"] != expected_diagnostic_steps:
            raise RuntimeError(
                "unexpected R30 diagnostic-evaluation interaction count: "
                f"{diagnostic_evaluation['environment_steps']} != "
                f"{expected_diagnostic_steps}"
            )
        equivalence = audit_inference_equivalence(original_checkpoint)
        reset_env = make_env(TASK, 50)
        try:
            initial_observation, _info = reset_env.reset(
                seed=int(value["executor_training"]["training_seed"])
            )
            goal_plane_z = float(initial_observation["desired_goal"][2])
        finally:
            reset_env.close()

        paths["checkpoint"].parent.mkdir(parents=True, exist_ok=True)
        temporary = paths["checkpoint"].with_name(
            f".{paths['checkpoint'].name}.{os.getpid()}.tmp.zip"
        )
        shutil.copy2(original_checkpoint, temporary)
        os.replace(temporary, paths["checkpoint"])
        if sha256(paths["checkpoint"]) != sha256(original_checkpoint):
            raise RuntimeError("R30 candidate checkpoint changed during promotion")

        metadata.update(
            {
                "status": (
                    "completed_candidate_checkpoint_awaiting_fixed_R30_gate"
                ),
                "primary_budget_eligible": False,
                "primary_E_before_candidate_gate": None,
                "candidate_screen_eligible": True,
                "binding_condition": "R30_candidate_gate_passed",
                "training_environment_steps": training_steps,
                "gradient_updates": gradient_updates,
                "diagnostic_evaluation_environment_steps": (
                    diagnostic_evaluation["environment_steps"]
                ),
                "original_checkpoint": str(original_checkpoint.resolve()),
                "original_checkpoint_sha256": sha256(original_checkpoint),
                "finished_unix_time": time.time(),
            }
        )
        base.atomic_json(metadata_path, metadata)
        record = {
            "schema_version": 1,
            "protocol_id": value["protocol_id"],
            "protocol": str(PROTOCOL_PATH.resolve()),
            "protocol_sha256": sha256(PROTOCOL_PATH),
            "claim_level": value["claim_level"],
            "executor_type": (
                "published_HF_recipe_TQC_with_modern_SB3_HER_and_TimeFeature"
            ),
            "checkpoint": str(paths["checkpoint"].resolve()),
            "checkpoint_sha256": sha256(paths["checkpoint"]),
            "eligible_checkpoint": value["executor_training"][
                "eligible_checkpoint"
            ],
            "candidate_training_environment_steps": training_steps,
            "final_checkpoint_training_environment_steps": training_steps,
            "final_checkpoint_gradient_updates": gradient_updates,
            "primary_E_before_candidate_gate": None,
            "primary_budget_eligible": False,
            "candidate_budget_status": "unbound_pending_fixed_R30_gate",
            "binding_gate": str(paths["candidate_gate"].resolve()),
            "failed_candidate_budget_treatment": (
                "appendix_development_log_not_primary_E"
            ),
            "training_attempt": attempt_index,
            "training_attempt_record": str(metadata_path.resolve()),
            "training_attempt_record_sha256": sha256(metadata_path),
            "all_r30_attempt_records": base._attempt_metadata(paths),
            "rl_zoo_original_checkpoint": str(original_checkpoint.resolve()),
            "rl_zoo_original_checkpoint_sha256": sha256(original_checkpoint),
            "rl_zoo_saved_recipe_audit": saved_recipe_audit,
            "effective_model_contract": model_contract,
            "effective_policy_contract": policy_contract,
            "published_recipe_provenance": value["published_recipe"],
            "command_time_feature": value["command_time_feature"],
            "diagnostic_evaluation": diagnostic_evaluation,
            "diagnostic_evaluation_checkpoint_selection_used": False,
            "inference_loader_equivalence": equivalence,
            "training_seed": int(value["executor_training"]["training_seed"]),
            "goal_plane_z_m": goal_plane_z,
            "screen_bank": str(paths["bank"].resolve()),
            "screen_bank_sha256": manifest["bank_sha256"],
            "positive_control_gate": str(paths["control_gate"].resolve()),
            "positive_control_gate_sha256": sha256(paths["control_gate"]),
            "positive_control_passed": bool(control_gate["passed"]),
            "package_versions": base.package_versions(),
            "wall_clock_seconds": float(time.time() - started),
            "generic_goal_achievement_signal_used": True,
            "hindsight_relabelled_goal_achievement_signal_used": True,
            "literal_reward_free_claim": False,
            "reward_free_with_respect_to_downstream_hidden_task": True,
            "evaluation_goal_bank_accessed": False,
            "hidden_task_reward_used": False,
        }
        base.atomic_json(paths["executor"], record)
        print(json.dumps(record, indent=2, sort_keys=True))
        return record
    except BaseException as error:
        if metadata.get("status") == "running_candidate_training":
            metadata.update(
                {
                    "status": "failed_or_interrupted_development_attempt",
                    "primary_budget_eligible": False,
                    "primary_E_before_candidate_gate": None,
                    "error_type": type(error).__name__,
                    "completed_episode_training_steps_lower_bound": (
                        base._completed_monitor_steps(attempt_dir)
                    ),
                    "finished_unix_time": time.time(),
                }
            )
            base.atomic_json(metadata_path, metadata)
        raise
    finally:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()


def _attempt_integrity_checks(attempt: dict, record: dict, value: dict) -> dict:
    """Validate the immutable attempt and its append-only storage preflight."""
    preflight_record = attempt.get("storage_preflight_record")
    preflight_path = (
        Path(preflight_record)
        if isinstance(preflight_record, str) and preflight_record
        else None
    )
    preflight = (
        base.load_json(preflight_path)
        if preflight_path is not None and preflight_path.is_file()
        else None
    )
    attempt_index = record.get("training_attempt")
    minimum_free_bytes = int(
        value["storage_preflight"]["minimum_free_bytes_before_attempt_creation"]
    )
    return {
        "attempt_candidate_status": attempt.get("status")
        == "completed_candidate_checkpoint_awaiting_fixed_R30_gate",
        "attempt_not_primary_eligible": attempt.get("primary_budget_eligible")
        is False,
        "attempt_primary_E_unbound": attempt.get("primary_E_before_candidate_gate")
        is None,
        "attempt_index": attempt.get("attempt") == attempt_index,
        "storage_preflight_exists": preflight is not None,
        "storage_preflight_hash": preflight is not None
        and attempt.get("storage_preflight_record_sha256")
        == sha256(preflight_path),
        "storage_preflight_embedded_copy": preflight is not None
        and attempt.get("storage_preflight") == preflight,
        "storage_preflight_protocol": preflight is not None
        and preflight.get("protocol_id") == value["protocol_id"]
        and preflight.get("protocol_sha256") == sha256(PROTOCOL_PATH),
        "storage_preflight_attempt": preflight is not None
        and preflight.get("prospective_training_attempt") == attempt_index,
        "storage_preflight_passed": preflight is not None
        and preflight.get("passed") is True,
        "storage_preflight_minimum": preflight is not None
        and preflight.get("minimum_free_bytes") == minimum_free_bytes,
        "storage_preflight_before_attempt_directory": preflight is not None
        and preflight.get("attempt_directory_created_before_measurement") is False,
        "storage_preflight_append_only": preflight is not None
        and preflight.get("immutable_append_only_record") is True,
    }


def load_executor_record(value: dict | None = None) -> dict:
    _install_r30()
    value = protocol() if value is None else value
    paths = artifact_paths(value)
    if not paths["executor"].is_file():
        raise RuntimeError("R30 candidate executor record is missing")
    record = base.load_json(paths["executor"])
    policy = value["modern_execution"]["explicit_policy_contract"]
    checks = {
        "protocol": record["protocol_sha256"] == sha256(PROTOCOL_PATH),
        "checkpoint_exists": paths["checkpoint"].is_file(),
        "checkpoint_hash": paths["checkpoint"].is_file()
        and record["checkpoint_sha256"] == sha256(paths["checkpoint"]),
        "candidate_training_budget": int(
            record["candidate_training_environment_steps"]
        )
        == int(value["executor_training"]["environment_steps"]),
        "final_checkpoint_training_budget": int(
            record["final_checkpoint_training_environment_steps"]
        )
        == int(value["executor_training"]["environment_steps"]),
        "no_legacy_final_used_E_field": (
            "final_used_executor_training_environment_steps_E" not in record
        ),
        "primary_E_unbound": record["primary_E_before_candidate_gate"] is None,
        "not_primary_eligible": not bool(record["primary_budget_eligible"]),
        "candidate_status": record["candidate_budget_status"]
        == "unbound_pending_fixed_R30_gate",
        "final_training_checkpoint_only": record["eligible_checkpoint"]
        == value["executor_training"]["eligible_checkpoint"],
        "inference_equivalent": bool(
            record["inference_loader_equivalence"]["passed"]
        ),
        "time_feature_dimension": int(
            record["effective_policy_contract"]["observation_vector_dimension"]
        )
        == 26,
        "policy_quantiles": int(
            record["effective_policy_contract"]["n_quantiles"]
        )
        == int(policy["n_quantiles"]),
        "shared_features": bool(
            record["effective_policy_contract"]["share_features_extractor"]
        )
        == bool(policy["share_features_extractor"]),
        "positive_control": bool(record["positive_control_passed"]),
        "attempt_record_exists": Path(record["training_attempt_record"]).is_file(),
        "attempt_record_hash": Path(record["training_attempt_record"]).is_file()
        and record["training_attempt_record_sha256"]
        == sha256(Path(record["training_attempt_record"])),
        "same_bank": record["screen_bank_sha256"]
        == base.verify_screen_bank(value)["bank_sha256"],
        "no_evaluation_goals": not bool(record["evaluation_goal_bank_accessed"]),
        "no_hidden_reward": not bool(record["hidden_task_reward_used"]),
    }
    if Path(record["training_attempt_record"]).is_file():
        attempt = base.load_json(Path(record["training_attempt_record"]))
        checks.update(_attempt_integrity_checks(attempt, record, value))
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R30 candidate executor record changed: {failed}")
    return record


class TQCPushExecutor:
    """R30 inference adapter with the native modulo-50 time feature."""

    def __init__(self, record: dict, *, device: str = "cpu") -> None:
        checkpoint = Path(record["checkpoint"]).resolve()
        if sha256(checkpoint) != record["checkpoint_sha256"]:
            raise RuntimeError("R30 candidate checkpoint hash changed")
        self.model = load_inference_model(checkpoint, device=device)
        self.goal_plane_z_m = float(record["goal_plane_z_m"])
        self.target = np.zeros(3, dtype=np.float64)
        self.primitive_index = 0
        self.native_horizon = 50
        observation_dimension = int(
            self.model.observation_space.spaces["observation"].shape[0]
        )
        if observation_dimension != 26:
            raise RuntimeError(
                f"R30 expected 26 policy observation values, got {observation_dimension}"
            )

    def set_target(self, _view, target: np.ndarray) -> None:
        raw = np.asarray(target, dtype=np.float64).reshape(-1)
        if raw.size == 2:
            self.target = np.asarray(
                [raw[0], raw[1], self.goal_plane_z_m], dtype=np.float64
            )
        elif raw.size == 3:
            self.target = raw.copy()
        else:
            raise ValueError("R30 FetchPush executor target must contain XY or XYZ")
        self.primitive_index = 0

    def act(self, view) -> np.ndarray:
        time_feature = command_time_feature(
            self.primitive_index, self.native_horizon
        )
        vector = np.append(
            np.asarray(view.vector, dtype=np.float64),
            np.asarray(time_feature, dtype=np.float64),
        )
        observation = {
            "observation": vector,
            "achieved_goal": np.asarray(view.achieved_goal, dtype=np.float64),
            "desired_goal": self.target.copy(),
        }
        action, _state = self.model.predict(observation, deterministic=True)
        self.primitive_index += 1
        return np.asarray(action, dtype=np.float32).reshape(4)


def executor_from_record(record: dict | None = None) -> TQCPushExecutor:
    return TQCPushExecutor(load_executor_record() if record is None else record)


def screen_candidate() -> dict:
    _install_r30()
    value = protocol()
    paths = artifact_paths(value)
    verify_positive_control_gate(value)
    record = load_executor_record(value)
    equivalence = audit_inference_equivalence(Path(record["checkpoint"]))
    report = base._screen_controller(
        controller_label="R30_published_recipe_TQC_HER_candidate",
        controller_factory=lambda: executor_from_record(record),
        output=paths["candidate_screen"],
        deterministic=True,
    )
    expected_clock = value["command_time_feature"]
    if "inference_loader_equivalence" not in report:
        report["inference_loader_equivalence"] = equivalence
        report["executor_checkpoint"] = record["checkpoint"]
        report["executor_checkpoint_sha256"] = record["checkpoint_sha256"]
        report["candidate_training_environment_steps"] = int(
            record["candidate_training_environment_steps"]
        )
        report["primary_E_before_candidate_gate"] = None
        report["command_time_feature"] = expected_clock
        base.atomic_json(paths["candidate_screen"], report)
    elif report.get("command_time_feature") != expected_clock:
        raise RuntimeError("existing R30 screen has a different command clock")
    print(json.dumps(base._screen_summary(report), indent=2, sort_keys=True))
    return report


def gate_candidate() -> dict:
    _install_r30()
    value = protocol()
    paths = artifact_paths(value)
    manifest = base.verify_screen_bank(value)
    record = load_executor_record(value)
    if not paths["candidate_screen"].is_file():
        raise RuntimeError("run the R30 candidate chained screen first")
    screen = base.load_json(paths["candidate_screen"])
    config = value["chained_screen"]["candidate_gate"]
    first = float(screen["first_command_goal_success_rate"])
    second = float(screen["second_command_goal_success_rate"])
    catastrophe = float(screen["catastrophic_chain_rate"])
    checks = {
        "first_command_at_least_absolute_floor": first
        >= float(config["minimum_first_command_goal_success_rate"]),
        "second_command_no_worse_than_first": second >= first,
        "catastrophic_chain_rate_at_most_maximum": catastrophe
        <= float(config["maximum_catastrophic_chain_rate"]),
        "same_frozen_bank": screen["screen_bank_sha256"]
        == manifest["bank_sha256"],
        "same_candidate_checkpoint": screen["executor_checkpoint_sha256"]
        == record["checkpoint_sha256"],
        "exact_candidate_training_budget": int(
            record["candidate_training_environment_steps"]
        )
        == 1_000_000,
        "exact_final_checkpoint_training_budget": int(
            record["final_checkpoint_training_environment_steps"]
        )
        == 1_000_000,
        "primary_E_was_unbound": record["primary_E_before_candidate_gate"]
        is None,
        "no_legacy_final_used_E_field": (
            "final_used_executor_training_environment_steps_E" not in record
        ),
        "attempt_record_hash": record["training_attempt_record_sha256"]
        == sha256(Path(record["training_attempt_record"])),
        "exact_screen_budget": int(screen["screen_environment_steps"]) == 51_200,
        "final_training_checkpoint_only": record["eligible_checkpoint"]
        == value["executor_training"]["eligible_checkpoint"],
        "inference_loader_equivalence": bool(
            screen["inference_loader_equivalence"]["passed"]
        ),
        "native_modulo_clock": screen["command_time_feature"]
        == value["command_time_feature"],
        "positive_control_passed": bool(
            verify_positive_control_gate(value)["passed"]
        ),
        "no_evaluation_goals": not bool(screen["evaluation_goal_bank_accessed"]),
        "no_hidden_reward": not bool(screen["hidden_task_reward_used"]),
    }
    passed = all(checks.values())
    bound_E = 1_000_000 if passed else None
    payload = {
        "schema_version": 1,
        "protocol_id": value["protocol_id"],
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "executor_record": str(paths["executor"].resolve()),
        "executor_record_sha256": sha256(paths["executor"]),
        "candidate_checkpoint": record["checkpoint"],
        "candidate_checkpoint_sha256": record["checkpoint_sha256"],
        "candidate_training_environment_steps": int(
            record["candidate_training_environment_steps"]
        ),
        "primary_E_before_candidate_gate": None,
        "bound_executor_training_environment_steps_E": bound_E,
        "primary_budget_eligible": passed,
        "candidate_screen": str(paths["candidate_screen"].resolve()),
        "candidate_screen_sha256": sha256(paths["candidate_screen"]),
        "screen_bank_sha256": manifest["bank_sha256"],
        "screen_environment_steps": int(screen["screen_environment_steps"]),
        "thresholds_frozen_before_executor_training": config,
        "candidate": {
            "first_command_goal_success_rate": first,
            "second_command_goal_success_rate": second,
            "second_to_first_success_rate_ratio": (
                second / first if first > 0.0 else None
            ),
            "lost_block_chain_rate": float(screen["lost_block_chain_rate"]),
            "stuck_against_gripper_chain_rate": float(
                screen["stuck_against_gripper_chain_rate"]
            ),
            "catastrophic_chain_rate": catastrophe,
        },
        "checks": checks,
        "passed": passed,
        "budget_treatment": (
            "bind_R30_as_primary_executor_E"
            if passed
            else "R30_training_is_development_log_not_primary_E"
        ),
        "next_action": (
            "bind_R30_and_rebuild_all_3600000_R31_TF_SN_preparation_steps"
            if passed
            else "stop_without_TF_SN_preparation_or_hidden_goal_evaluation"
        ),
        "primary_budget_if_passed": (
            {
                "executor_training_E": 1_000_000,
                "tfsn_preparation": 3_600_000,
                "task_time_updates": 0,
                "total": 4_600_000,
            }
            if passed
            else None
        ),
        "r22_and_r28_training_steps_are_development_not_primary_E": True,
    }
    base.atomic_json(paths["candidate_gate"], payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def verify_candidate_gate(value: dict | None = None) -> dict:
    """Verify that a persisted gate is internally consistent and still bound."""
    _install_r30()
    value = protocol() if value is None else value
    paths = artifact_paths(value)
    if not paths["candidate_gate"].is_file():
        raise RuntimeError("R30 candidate gate is missing")
    gate = base.load_json(paths["candidate_gate"])
    passed = bool(gate.get("passed"))
    expected_bound_E = 1_000_000 if passed else None
    checks = {
        "protocol_id": gate.get("protocol_id") == value["protocol_id"],
        "protocol_sha256": gate.get("protocol_sha256") == sha256(PROTOCOL_PATH),
        "executor_record_exists": paths["executor"].is_file(),
        "executor_record_hash": paths["executor"].is_file()
        and gate.get("executor_record_sha256") == sha256(paths["executor"]),
        "candidate_screen_exists": paths["candidate_screen"].is_file(),
        "candidate_screen_hash": paths["candidate_screen"].is_file()
        and gate.get("candidate_screen_sha256")
        == sha256(paths["candidate_screen"]),
        "checks_match_passed": isinstance(gate.get("checks"), dict)
        and passed == all(bool(item) for item in gate["checks"].values()),
        "binding_matches_passed": gate.get(
            "bound_executor_training_environment_steps_E"
        )
        == expected_bound_E,
        "eligibility_matches_passed": bool(gate.get("primary_budget_eligible"))
        == passed,
        "candidate_training_budget": gate.get(
            "candidate_training_environment_steps"
        )
        == 1_000_000,
        "primary_E_was_unbound": gate.get("primary_E_before_candidate_gate")
        is None,
    }
    failed = sorted(name for name, valid in checks.items() if not valid)
    if failed:
        raise RuntimeError(f"R30 candidate gate changed: {failed}")
    return gate


def status() -> dict:
    _install_r30()
    value = protocol()
    paths = artifact_paths(value)
    gate = verify_candidate_gate(value) if paths["candidate_gate"].is_file() else None
    report = {
        "protocol_id": value["protocol_id"],
        "screen_bank_frozen": paths["bank"].is_file()
        and paths["bank_manifest"].is_file(),
        "positive_control_screen_exists": paths["control_screen"].is_file(),
        "positive_control_gate_exists": paths["control_gate"].is_file(),
        "positive_control_passed": (
            bool(base.load_json(paths["control_gate"])["passed"])
            if paths["control_gate"].is_file()
            else False
        ),
        "training_attempts": len(base._attempt_metadata(paths)),
        "storage_preflight_records": (
            len(list(paths["storage_preflight_directory"].glob("preflight_*.json")))
            if paths["storage_preflight_directory"].is_dir()
            else 0
        ),
        "candidate_executor_record_exists": paths["executor"].is_file(),
        "candidate_screen_exists": paths["candidate_screen"].is_file(),
        "candidate_gate_exists": gate is not None,
        "candidate_gate_verified": gate is not None,
        "candidate_passed": bool(gate["passed"]) if gate is not None else False,
        "primary_E": (
            gate["bound_executor_training_environment_steps_E"]
            if gate is not None and bool(gate["passed"])
            else None
        ),
        "r22_and_r28_are_development_not_primary_E": True,
        "parallel_with_antmaze_permitted": True,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=(
            "audit",
            "freeze-screen-bank",
            "screen-positive-control",
            "gate-positive-control",
            "prepare",
            "train",
            "screen-candidate",
            "gate-candidate",
            "status",
        ),
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    commands = {
        "audit": audit,
        "freeze-screen-bank": freeze_screen_bank,
        "screen-positive-control": screen_positive_control,
        "gate-positive-control": gate_positive_control,
        "prepare": prepare,
        "screen-candidate": screen_candidate,
        "gate-candidate": gate_candidate,
        "status": status,
    }
    if args.command == "train":
        train(args.device)
    else:
        commands[args.command]()


if __name__ == "__main__":
    main()
