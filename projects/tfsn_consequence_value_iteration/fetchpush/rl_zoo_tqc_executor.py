#!/usr/bin/env python3
"""Frozen R26 RL Zoo TQC+HER FetchPush executor pipeline."""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import importlib.metadata
import inspect
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import yaml

from scripts.fetch.hidden_goal.runtime import (
    get_task,
    hide_native_target,
    make_env,
    make_executor,
    object_contact,
    restore_state,
    robotics_source_audit,
    sanitize_observation,
    set_hidden_goal,
)

from .learned_executor import command_screen_metrics


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL_PATH = HERE / "RL_ZOO_TQC_EXECUTOR_PROTOCOL.json"
TASK = get_task("push")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def atomic_json(path: Path, value: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def resolve(relative: str) -> Path:
    return (ROOT / relative).resolve()


def _expected_recipe(value: dict) -> dict:
    recipe = value["public_recipe"]["explicit_hyperparameters"]
    return {
        "n_timesteps": float(recipe["n_timesteps"]),
        "policy": recipe["policy"],
        "buffer_size": int(recipe["buffer_size"]),
        "batch_size": int(recipe["batch_size"]),
        "gamma": float(recipe["gamma"]),
        "learning_rate": float(recipe["learning_rate"]),
        "tau": float(recipe["tau"]),
        "replay_buffer_class": recipe["replay_buffer_class"],
        "replay_buffer_kwargs": (
            "dict( goal_selection_strategy='future', n_sampled_goal=4, )"
        ),
        "policy_kwargs": "dict(net_arch=[512, 512, 512], n_critics=2)",
    }


def protocol() -> dict:
    value = load_json(PROTOCOL_PATH)
    reference = resolve(value["method_reference"])
    config = resolve(value["public_recipe"]["frozen_execution_config"])
    runner = resolve(value["implementation"]["runner"])
    screen_metric_helper = resolve(
        value["implementation"]["screen_metric_helper"]
    )
    expected = {
        "reference_hash": sha256(reference) == value["method_reference_sha256"],
        "config_hash": sha256(config)
        == value["public_recipe"]["frozen_execution_config_sha256"],
        "runner_hash": sha256(runner) == value["implementation"]["runner_sha256"],
        "screen_metric_helper_hash": sha256(screen_metric_helper)
        == value["implementation"]["screen_metric_helper_sha256"],
        "protocol_id": value["protocol_id"]
        == "fetchpush_rl_zoo_tqc_her_executor_r26",
        "environment": value["environment_contract"]["environment"]
        == "FetchPush-v4",
        "only_environment_diff": value["public_recipe"]["only_recipe_diff"]
        == {
            "field": "environment_key",
            "from": "FetchPush-v1",
            "to": "FetchPush-v4",
        },
        "one_million_training_steps": int(
            value["executor_training"]["environment_steps"]
        )
        == 1_000_000,
        "native_training_horizon": int(
            value["executor_training"]["native_max_episode_steps"]
        )
        == 50,
        "no_normalization": not bool(
            value["public_recipe"]["normalization_enabled"]
        ),
        "no_added_action_noise": not bool(
            value["public_recipe"]["action_noise_added"]
        ),
        "fresh_screen_seeds": int(value["chained_screen"]["start_seed"])
        == 20_031_001
        and int(value["chained_screen"]["goal_seed"]) == 20_032_001,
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
        "control_precedes_training": bool(
            value["chained_screen"]["positive_control"][
                "must_pass_before_executor_training"
            ]
        ),
        "full_preparation": int(value["tfsn_handoff"]["preparation_commands"])
        == 36_000
        and int(value["tfsn_handoff"]["preparation_environment_steps"])
        == 3_600_000,
        "zero_task_updates": int(
            value["tfsn_handoff"]["task_time_gradient_updates"]
        )
        == 0,
        "primary_total": int(
            value["comparison_budget"]["total_primary_environment_steps"]
        )
        == 4_600_000,
        "r22_development_only": value["comparison_budget"][
            "superseded_or_interrupted_attempts"
        ]
        == "appendix_development_log_not_primary_E",
        "mega_same_budget": int(
            value["comparison_budget"]["mega_fetchpush_primary_environment_steps"]
        )
        == 4_600_000,
        "no_efficiency_claim": not bool(
            value["comparison_budget"]["fetchpush_efficiency_claim_permitted"]
        ),
    }
    config_mapping = yaml.safe_load(config.read_text())
    expected["single_v4_recipe"] = set(config_mapping) == {"FetchPush-v4"}
    expected["exact_recipe_values"] = (
        config_mapping.get("FetchPush-v4") == _expected_recipe(value)
    )
    failed = sorted(name for name, passed in expected.items() if not passed)
    if failed:
        raise RuntimeError(f"R26 protocol invariants failed: {failed}")
    return value


def artifact_paths(value: dict | None = None) -> dict[str, Path]:
    value = protocol() if value is None else value
    root = resolve(value["artifacts"]["root"])
    return {
        "root": root,
        "bank": root / value["artifacts"]["screen_bank"],
        "bank_manifest": root / value["artifacts"]["screen_bank_manifest"],
        "control_screen": root / value["artifacts"]["positive_control_screen"],
        "control_gate": root / value["artifacts"]["positive_control_gate"],
        "attempts": root / value["artifacts"]["training_attempt_directory"],
        "training_lock": root / value["artifacts"]["training_lock"],
        "checkpoint": root / value["artifacts"]["executor_checkpoint"],
        "executor": root / value["artifacts"]["executor_record"],
        "candidate_screen": root / value["artifacts"]["candidate_screen"],
        "candidate_gate": root / value["artifacts"]["candidate_gate"],
    }


def package_versions() -> dict[str, str]:
    names = (
        "stable-baselines3",
        "sb3-contrib",
        "rl-zoo3",
        "gymnasium",
        "torch",
    )
    versions = {name: importlib.metadata.version(name) for name in names}
    import torch

    versions["torch"] = torch.__version__
    return versions


def _implementation_paths() -> dict[str, Path]:
    import rl_zoo3
    from sb3_contrib import TQC

    zoo_root = Path(rl_zoo3.__file__).resolve().parent
    return {
        "tqc": Path(inspect.getfile(TQC)).resolve(),
        "zoo_train": zoo_root / "train.py",
        "zoo_exp_manager": zoo_root / "exp_manager.py",
        "zoo_tqc_config": zoo_root / "hyperparams/tqc.yml",
    }


def verify_software(value: dict) -> dict:
    from sb3_contrib import TQC

    versions = package_versions()
    contract = value["environment_contract"]
    pinned = value["pinned_implementation"]
    paths = _implementation_paths()
    signature = inspect.signature(TQC.__init__).parameters
    defaults = pinned["tqc_defaults_not_overridden_by_recipe"]
    default_checks = {
        name: signature[name].default == expected for name, expected in defaults.items()
    }
    checks = {
        "stable_baselines3_version": versions["stable-baselines3"]
        == contract["stable_baselines3_version"],
        "sb3_contrib_version": versions["sb3-contrib"]
        == contract["sb3_contrib_version"],
        "rl_zoo3_version": versions["rl-zoo3"] == contract["rl_zoo3_version"],
        "gymnasium_version": versions["gymnasium"] == contract["gymnasium_version"],
        "torch_version": versions["torch"] == contract["torch_version"],
        "tqc_source": sha256(paths["tqc"])
        == pinned["installed_tqc_source_sha256"],
        "zoo_train_source": sha256(paths["zoo_train"])
        == pinned["installed_rl_zoo_train_source_sha256"],
        "zoo_exp_manager_source": sha256(paths["zoo_exp_manager"])
        == pinned["installed_rl_zoo_exp_manager_source_sha256"],
        "zoo_public_config": sha256(paths["zoo_tqc_config"])
        == value["public_recipe"]["source_file_sha256"],
        "all_tqc_defaults": all(default_checks.values()),
    }
    source_mapping = yaml.safe_load(paths["zoo_tqc_config"].read_text())[
        value["public_recipe"]["source_environment_key"]
    ]
    target_mapping = yaml.safe_load(
        resolve(value["public_recipe"]["frozen_execution_config"]).read_text()
    )["FetchPush-v4"]
    checks["only_environment_key_changed"] = source_mapping == target_mapping
    checks["source_has_no_normalize_key"] = "normalize" not in source_mapping
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R26 software/recipe audit failed: {failed}")
    return {
        "versions": versions,
        "paths": {name: str(path) for name, path in paths.items()},
        "hashes": {name: sha256(path) for name, path in paths.items()},
        "tqc_default_checks": default_checks,
        "checks": checks,
    }


def audit() -> dict:
    import gymnasium as gym
    import gymnasium_robotics

    value = protocol()
    software = verify_software(value)
    source = robotics_source_audit(require_commit=True)
    gym.register_envs(gymnasium_robotics)
    spec = gym.spec("FetchPush-v4")
    env = gym.make("FetchPush-v4")
    try:
        observation, _info = env.reset(
            seed=int(value["executor_training"]["training_seed"])
        )
        checks = {
            "robotics_source": source["source_commit"]
            == value["environment_contract"]["gymnasium_robotics_commit"],
            "native_episode_horizon": int(spec.max_episode_steps)
            == int(value["environment_contract"]["native_max_episode_steps"]),
            "action_shape": tuple(env.action_space.shape) == (4,),
            "observation_keys": sorted(observation)
            == ["achieved_goal", "desired_goal", "observation"],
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
    report = {
        "schema_version": 1,
        "protocol_id": value["protocol_id"],
        "protocol": str(PROTOCOL_PATH.resolve()),
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "method_reference": str(resolve(value["method_reference"])),
        "method_reference_sha256": value["method_reference_sha256"],
        "public_recipe": value["public_recipe"],
        "software": software,
        "robotics_source": source,
        "checks": checks,
        "passed": all(checks.values()),
        "literal_reward_free_claim": False,
        "reward_free_with_respect_to_downstream_hidden_task": True,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        raise RuntimeError("R26 audit failed")
    return report


def freeze_screen_bank() -> dict:
    value = protocol()
    paths = artifact_paths(value)
    if paths["bank_manifest"].is_file():
        manifest = verify_screen_bank(value)
        print(json.dumps(manifest, indent=2, sort_keys=True))
        return manifest
    forbidden = (
        paths["control_screen"],
        paths["control_gate"],
        paths["checkpoint"],
        paths["executor"],
        paths["candidate_screen"],
        paths["candidate_gate"],
    )
    if any(path.exists() for path in forbidden) or paths["attempts"].exists():
        raise RuntimeError("R26 screen bank cannot be frozen after later artifacts exist")
    screen = value["chained_screen"]
    chains = int(screen["chains"])
    commands = int(screen["commands_per_chain"])
    start_seed = int(screen["start_seed"])
    goal_seed = int(screen["goal_seed"])
    starts_qpos: list[np.ndarray] = []
    starts_qvel: list[np.ndarray] = []
    starts_mocap_pos: list[np.ndarray] = []
    starts_mocap_quat: list[np.ndarray] = []
    starts_achieved: list[np.ndarray] = []
    goals = np.empty((chains, commands, 3), dtype=np.float64)
    env = make_env(TASK, commands * int(screen["command_duration_primitive_steps"]))
    try:
        for chain in range(chains):
            observation, _info = env.reset(seed=start_seed + chain)
            data = env.unwrapped.data
            starts_qpos.append(np.asarray(data.qpos, np.float64).copy())
            starts_qvel.append(np.asarray(data.qvel, np.float64).copy())
            starts_mocap_pos.append(np.asarray(data.mocap_pos, np.float64).copy())
            starts_mocap_quat.append(np.asarray(data.mocap_quat, np.float64).copy())
            starts_achieved.append(
                np.asarray(observation["achieved_goal"], np.float64).copy()
            )
            for command in range(commands):
                goal_observation, _info = env.reset(
                    seed=goal_seed + chain * commands + command
                )
                goals[chain, command] = np.asarray(
                    goal_observation["desired_goal"], np.float64
                )
    finally:
        env.close()
    atomic_npz(
        paths["bank"],
        start_seed=np.arange(start_seed, start_seed + chains, dtype=np.int64),
        start_qpos=np.asarray(starts_qpos, np.float64),
        start_qvel=np.asarray(starts_qvel, np.float64),
        start_mocap_pos=np.asarray(starts_mocap_pos, np.float64),
        start_mocap_quat=np.asarray(starts_mocap_quat, np.float64),
        start_achieved_goal=np.asarray(starts_achieved, np.float64),
        command_goal=goals,
        command_goal_seed=np.arange(
            goal_seed, goal_seed + chains * commands, dtype=np.int64
        ).reshape(chains, commands),
    )
    manifest = {
        "schema_version": 1,
        "protocol_id": value["protocol_id"],
        "status": "frozen_before_executor_training",
        "protocol": str(PROTOCOL_PATH.resolve()),
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "bank": str(paths["bank"].resolve()),
        "bank_sha256": sha256(paths["bank"]),
        "chains": chains,
        "commands_per_chain": commands,
        "command_duration_primitive_steps": int(
            screen["command_duration_primitive_steps"]
        ),
        "environment_steps_per_controller": int(
            screen["environment_steps_per_controller"]
        ),
        "start_seed_range_inclusive": [start_seed, start_seed + chains - 1],
        "goal_seed_range_inclusive": [
            goal_seed,
            goal_seed + chains * commands - 1,
        ],
        "goal_source": screen["goal_source"],
        "robotics_source": robotics_source_audit(require_commit=True),
        "evaluation_goal_bank_accessed": False,
        "hidden_task_reward_used": False,
    }
    atomic_json(paths["bank_manifest"], manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest


def verify_screen_bank(value: dict | None = None) -> dict:
    value = protocol() if value is None else value
    paths = artifact_paths(value)
    if not paths["bank"].is_file() or not paths["bank_manifest"].is_file():
        raise RuntimeError("R26 frozen screen bank is missing")
    manifest = load_json(paths["bank_manifest"])
    screen = value["chained_screen"]
    checks = {
        "protocol": manifest["protocol_sha256"] == sha256(PROTOCOL_PATH),
        "bank": manifest["bank_sha256"] == sha256(paths["bank"]),
        "chains": int(manifest["chains"]) == int(screen["chains"]),
        "commands": int(manifest["commands_per_chain"])
        == int(screen["commands_per_chain"]),
        "steps": int(manifest["environment_steps_per_controller"])
        == int(screen["environment_steps_per_controller"]),
        "fresh_start_seed": manifest["start_seed_range_inclusive"][0]
        == int(screen["start_seed"]),
        "fresh_goal_seed": manifest["goal_seed_range_inclusive"][0]
        == int(screen["goal_seed"]),
        "no_evaluation_goals": not bool(manifest["evaluation_goal_bank_accessed"]),
        "no_hidden_reward": not bool(manifest["hidden_task_reward_used"]),
    }
    with np.load(paths["bank"], allow_pickle=False) as bank:
        checks["goal_shape"] = bank["command_goal"].shape == (
            int(screen["chains"]),
            int(screen["commands_per_chain"]),
            3,
        )
        checks["start_shape"] = len(bank["start_qpos"]) == int(screen["chains"])
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R26 screen bank changed: {failed}")
    return manifest


def _screen_controller(
    *,
    controller_label: str,
    controller_factory: Callable[[], object],
    output: Path,
    deterministic: bool,
) -> dict:
    value = protocol()
    paths = artifact_paths(value)
    manifest = verify_screen_bank(value)
    if output.is_file():
        report = load_json(output)
        checks = {
            "protocol": report["protocol_sha256"] == sha256(PROTOCOL_PATH),
            "bank": report["screen_bank_sha256"] == manifest["bank_sha256"],
            "controller": report["controller"] == controller_label,
        }
        if not all(checks.values()):
            raise RuntimeError(f"existing {controller_label} screen changed: {checks}")
        print(json.dumps(_screen_summary(report), indent=2, sort_keys=True))
        return report
    config = value["chained_screen"]
    with np.load(paths["bank"], allow_pickle=False) as bank:
        starts_qpos = bank["start_qpos"]
        starts_qvel = bank["start_qvel"]
        starts_mocap_pos = bank["start_mocap_pos"]
        starts_mocap_quat = bank["start_mocap_quat"]
        starts_achieved = bank["start_achieved_goal"]
        goals = bank["command_goal"]
        start_seeds = bank["start_seed"]
        goal_seeds = bank["command_goal_seed"]
    controller = controller_factory()
    env = make_env(
        TASK,
        int(config["commands_per_chain"])
        * int(config["command_duration_primitive_steps"]),
    )
    rows: list[dict] = []
    chain_rows: list[dict] = []
    steps = 0
    started = time.time()
    try:
        for chain in range(int(config["chains"])):
            observation = restore_state(
                env,
                starts_qpos[chain],
                starts_qvel[chain],
                starts_mocap_pos[chain],
                starts_mocap_quat[chain],
                goals[chain, 0],
            )
            if not np.allclose(
                np.asarray(observation["achieved_goal"], np.float64),
                starts_achieved[chain],
                atol=1e-9,
                rtol=0.0,
            ):
                raise RuntimeError("R26 frozen physical start did not restore")
            chain_lost = False
            chain_stuck = False
            for command in range(int(config["commands_per_chain"])):
                goal = np.asarray(goals[chain, command], np.float64)
                set_hidden_goal(env, goal)
                hide_native_target(env)
                observation = env.unwrapped._get_obs()
                controller.set_target(sanitize_observation(observation), goal)
                achieved_rows: list[np.ndarray] = []
                contact_rows: list[bool] = []
                for primitive in range(int(config["command_duration_primitive_steps"])):
                    action = controller.act(sanitize_observation(observation))
                    observation, _reward, terminated, truncated, _info = env.step(action)
                    achieved_rows.append(
                        np.asarray(observation["achieved_goal"], np.float64).copy()
                    )
                    contact_rows.append(object_contact(env))
                    steps += 1
                    final_primitive = (
                        command == int(config["commands_per_chain"]) - 1
                        and primitive
                        == int(config["command_duration_primitive_steps"]) - 1
                    )
                    if (terminated or truncated) and not final_primitive:
                        raise RuntimeError("R26 screen ended before the chain horizon")
                metrics = command_screen_metrics(
                    np.asarray(achieved_rows),
                    np.asarray(contact_rows),
                    goal,
                    success_radius=float(config["success_radius_m"]),
                    lost_drop=float(config["lost_block_definition"]["drop_m"]),
                    contact_window=int(
                        config["stuck_against_gripper_definition"][
                            "terminal_contact_window_steps"
                        ]
                    ),
                    maximum_stuck_motion=float(
                        config["stuck_against_gripper_definition"][
                            "maximum_block_motion_over_window_m"
                        ]
                    ),
                )
                chain_lost = chain_lost or metrics["lost_block"]
                chain_stuck = chain_stuck or metrics["stuck_against_gripper"]
                rows.append(
                    {
                        "chain": chain,
                        "command_index": command,
                        "start_seed": int(start_seeds[chain]),
                        "goal_seed": int(goal_seeds[chain, command]),
                        "goal_xyz": goal.tolist(),
                        "endpoint_xyz": achieved_rows[-1].tolist(),
                        **metrics,
                    }
                )
            chain_rows.append(
                {
                    "chain": chain,
                    "lost_block": bool(chain_lost),
                    "stuck_against_gripper": bool(chain_stuck),
                    "catastrophic": bool(chain_lost or chain_stuck),
                }
            )
            if (chain + 1) % 16 == 0:
                print(
                    f"R26 {controller_label} chained screen "
                    f"{chain + 1}/{config['chains']}",
                    flush=True,
                )
    finally:
        env.close()
    if steps != int(config["environment_steps_per_controller"]):
        raise RuntimeError("R26 screen interaction accounting failed")
    first = [row["success"] for row in rows if row["command_index"] == 0]
    second = [row["success"] for row in rows if row["command_index"] == 1]
    first_rate = float(np.mean(first))
    second_rate = float(np.mean(second))
    report = {
        "schema_version": 1,
        "protocol_id": value["protocol_id"],
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "controller": controller_label,
        "screen_bank": str(paths["bank"].resolve()),
        "screen_bank_sha256": manifest["bank_sha256"],
        "chains": int(config["chains"]),
        "commands_per_chain": int(config["commands_per_chain"]),
        "command_duration_primitive_steps": int(
            config["command_duration_primitive_steps"]
        ),
        "screen_environment_steps": steps,
        "first_command_goal_success_rate": first_rate,
        "second_command_goal_success_rate": second_rate,
        "second_to_first_success_rate_ratio": (
            second_rate / first_rate if first_rate > 0.0 else None
        ),
        "lost_block_chain_rate": float(
            np.mean([row["lost_block"] for row in chain_rows])
        ),
        "stuck_against_gripper_chain_rate": float(
            np.mean([row["stuck_against_gripper"] for row in chain_rows])
        ),
        "catastrophic_chain_rate": float(
            np.mean([row["catastrophic"] for row in chain_rows])
        ),
        "wall_clock_seconds": float(time.time() - started),
        "actions_deterministic": bool(deterministic),
        "reset_between_commands": False,
        "evaluation_goal_bank_accessed": False,
        "hidden_task_reward_used": False,
        "rows": rows,
        "chain_rows": chain_rows,
    }
    atomic_json(output, report)
    print(json.dumps(_screen_summary(report), indent=2, sort_keys=True))
    return report


def _screen_summary(report: dict) -> dict:
    return {
        key: item
        for key, item in report.items()
        if key not in {"rows", "chain_rows"}
    }


def screen_positive_control() -> dict:
    value = protocol()
    paths = artifact_paths(value)
    if paths["attempts"].exists() or paths["checkpoint"].exists():
        raise RuntimeError("positive control must be completed before R26 training")
    return _screen_controller(
        controller_label="scripted_R17_positive_control",
        controller_factory=lambda: make_executor(TASK),
        output=paths["control_screen"],
        deterministic=True,
    )


def gate_positive_control() -> dict:
    value = protocol()
    paths = artifact_paths(value)
    manifest = verify_screen_bank(value)
    if not paths["control_screen"].is_file():
        raise RuntimeError("run the R26 scripted positive control first")
    screen = load_json(paths["control_screen"])
    config = value["chained_screen"]["positive_control"]
    checks = {
        "same_frozen_bank": screen["screen_bank_sha256"] == manifest["bank_sha256"],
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
        "passed": all(checks.values()),
        "next_action": (
            "train_final_R26_executor_without_changing_recipe_or_bank"
            if all(checks.values())
            else "stop_without_executor_training_and_do_not_redraw_R26_bank"
        ),
    }
    atomic_json(paths["control_gate"], payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def verify_positive_control_gate(value: dict | None = None) -> dict:
    value = protocol() if value is None else value
    paths = artifact_paths(value)
    if not paths["control_gate"].is_file():
        raise RuntimeError("R26 scripted positive-control gate is missing")
    gate = load_json(paths["control_gate"])
    checks = {
        "protocol": gate["protocol_sha256"] == sha256(PROTOCOL_PATH),
        "passed": bool(gate["passed"]),
        "screen_hash": gate["control_screen_sha256"]
        == sha256(paths["control_screen"]),
        "bank_hash": gate["screen_bank_sha256"]
        == verify_screen_bank(value)["bank_sha256"],
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R26 positive-control preflight failed: {failed}")
    return gate


def _attempt_metadata(paths: dict[str, Path]) -> list[dict]:
    if not paths["attempts"].is_dir():
        return []
    return [load_json(path) for path in sorted(paths["attempts"].glob("attempt_*.json"))]


def _completed_monitor_steps(attempt_dir: Path) -> int:
    total = 0
    for monitor in attempt_dir.rglob("*.monitor.csv"):
        with monitor.open(newline="") as stream:
            first = stream.readline()
            if not first.startswith("#"):
                stream.seek(0)
            reader = csv.DictReader(stream)
            total += sum(int(float(row["l"])) for row in reader if row.get("l"))
    return total


def _find_single(root: Path, pattern: str) -> Path:
    matches = sorted(root.glob(pattern))
    if len(matches) != 1:
        raise RuntimeError(f"expected one {pattern!r} below {root}, found {matches}")
    return matches[0]


def load_inference_model(checkpoint: Path, *, device: str = "cpu"):
    from sb3_contrib import TQC
    from stable_baselines3.common.buffers import DictReplayBuffer

    return TQC.load(
        str(Path(checkpoint).resolve()),
        device=device,
        custom_objects={
            "replay_buffer_class": DictReplayBuffer,
            "replay_buffer_kwargs": {},
            "buffer_size": 1,
        },
    )


def audit_inference_equivalence(checkpoint: Path) -> dict:
    import torch
    from sb3_contrib import TQC

    checkpoint = Path(checkpoint).resolve()
    env = make_env(TASK, 50)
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
        maximum_delta = 0.0
        for seed in range(20_033_001, 20_033_017):
            observation, _info = env.reset(seed=seed)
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
        "deterministic_action_reset_seed_range_inclusive": [20_033_001, 20_033_016],
        "deterministic_action_maximum_absolute_difference": maximum_delta,
        "environment_steps": 0,
        "passed": bool(exact_state and maximum_delta == 0.0),
    }
    if not report["passed"]:
        raise RuntimeError(f"R26 inference equivalence failed: {report}")
    return report


def _load_final_training_model(checkpoint: Path, *, device: str):
    from sb3_contrib import TQC

    env = make_env(TASK, 50)
    model = TQC.load(
        str(checkpoint),
        env=env,
        device=device,
        custom_objects={"buffer_size": 1},
    )
    return model, env


def _verify_saved_recipe(saved_config: Path, value: dict) -> dict:
    # RL Zoo v2.7.0 deliberately dumps an OrderedDict with a Python YAML tag.
    # This is a locally generated, hash-bound training artifact, not user input.
    saved = yaml.unsafe_load(saved_config.read_text())
    expected = _expected_recipe(value)
    checks = {key: saved.get(key) == expected_value for key, expected_value in expected.items()}
    checks["no_extra_recipe_keys"] = set(saved) == set(expected)
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"RL Zoo saved an unexpected effective recipe: {failed}")
    return {"saved_config": str(saved_config.resolve()), "checks": checks}


def _evaluation_interactions(run_dir: Path) -> dict:
    evaluations = run_dir / "evaluations.npz"
    if not evaluations.is_file():
        raise RuntimeError("RL Zoo diagnostic evaluations.npz is missing")
    with np.load(evaluations, allow_pickle=False) as values:
        timesteps = np.asarray(values["timesteps"], dtype=np.int64)
        lengths = np.asarray(values["ep_lengths"], dtype=np.int64)
    return {
        "path": str(evaluations.resolve()),
        "sha256": sha256(evaluations),
        "evaluation_events": int(len(timesteps)),
        "episodes": int(lengths.size),
        "environment_steps": int(lengths.sum()),
        "training_timesteps": timesteps.tolist(),
    }


def train(device: str) -> dict:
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
        raise RuntimeError("R26 final checkpoint exists without its immutable record")
    if paths["candidate_screen"].exists() or paths["candidate_gate"].exists():
        raise RuntimeError("R26 candidate screen exists before final training record")
    paths["training_lock"].parent.mkdir(parents=True, exist_ok=True)
    lock = paths["training_lock"].open("a+")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        lock.close()
        raise RuntimeError("another R26 FetchPush training attempt is running") from error
    attempts = _attempt_metadata(paths)
    attempt_index = len(attempts) + 1
    attempt_dir = paths["attempts"] / f"attempt_{attempt_index:04d}"
    metadata_path = paths["attempts"] / f"attempt_{attempt_index:04d}.json"
    if attempt_dir.exists() or metadata_path.exists():
        raise RuntimeError("R26 attempt directory already exists")
    attempt_dir.mkdir(parents=True)
    log_folder = attempt_dir / "rl_zoo_logs"
    config = resolve(value["public_recipe"]["frozen_execution_config"])
    controls = value["executor_training"]["rl_zoo_cli_controls"]
    command = [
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
        "1",
    ]
    started = time.time()
    metadata = {
        "schema_version": 1,
        "protocol_id": value["protocol_id"],
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "attempt": attempt_index,
        "status": "running",
        "primary_budget_eligible": False,
        "command": command,
        "training_seed": int(value["executor_training"]["training_seed"]),
        "target_training_environment_steps": int(
            value["executor_training"]["environment_steps"]
        ),
        "started_unix_time": started,
    }
    atomic_json(metadata_path, metadata)
    try:
        completed = subprocess.run(command, check=False)
        metadata["subprocess_returncode"] = int(completed.returncode)
        metadata["completed_episode_training_steps_lower_bound"] = (
            _completed_monitor_steps(attempt_dir)
        )
        final_models = sorted(
            log_folder.glob("tqc/FetchPush-v4_*/FetchPush-v4.zip")
        )
        if completed.returncode != 0 or len(final_models) != 1:
            metadata.update(
                {
                    "status": "failed_or_interrupted_development_attempt",
                    "finished_unix_time": time.time(),
                    "final_model_candidates": [str(path) for path in final_models],
                }
            )
            atomic_json(metadata_path, metadata)
            raise RuntimeError(
                "RL Zoo R26 training did not produce one completed final model"
            )
        original_checkpoint = final_models[0]
        run_dir = original_checkpoint.parent
        saved_config = _find_single(run_dir, "FetchPush-v4/config.yml")
        saved_recipe_audit = _verify_saved_recipe(saved_config, value)
        model, env = _load_final_training_model(original_checkpoint, device="cpu")
        try:
            training_steps = int(model.num_timesteps)
            gradient_updates = int(model._n_updates)
            model_contract = {
                "learning_rate": float(model.learning_rate),
                "buffer_size": int(model.buffer_size),
                "learning_starts": int(model.learning_starts),
                "batch_size": int(model.batch_size),
                "tau": float(model.tau),
                "gamma": float(model.gamma),
                "gradient_steps": int(model.gradient_steps),
                "ent_coef": str(model.ent_coef),
                "target_update_interval": int(model.target_update_interval),
                "target_entropy": str(model.target_entropy),
                "top_quantiles_to_drop_per_net": int(
                    model.top_quantiles_to_drop_per_net
                ),
                "use_sde": bool(model.use_sde),
                "n_steps": int(model.n_steps),
                "normalize": model.get_vec_normalize_env() is not None,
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
            atomic_json(metadata_path, metadata)
            raise RuntimeError(
                f"RL Zoo stopped at {training_steps}, not the frozen 1,000,000 steps"
            )
        diagnostic_evaluation = _evaluation_interactions(run_dir)
        if diagnostic_evaluation["environment_steps"] != int(
            value["executor_training"][
                "planned_diagnostic_evaluation_environment_steps"
            ]
        ):
            raise RuntimeError("unexpected RL Zoo diagnostic-evaluation interaction count")
        equivalence = audit_inference_equivalence(original_checkpoint)
        paths["checkpoint"].parent.mkdir(parents=True, exist_ok=True)
        temporary = paths["checkpoint"].with_name(
            f".{paths['checkpoint'].name}.{os.getpid()}.tmp.zip"
        )
        shutil.copy2(original_checkpoint, temporary)
        os.replace(temporary, paths["checkpoint"])
        if sha256(paths["checkpoint"]) != sha256(original_checkpoint):
            raise RuntimeError("R26 final checkpoint changed during promotion")
        reset_env = make_env(TASK, 50)
        try:
            initial_observation, _info = reset_env.reset(
                seed=int(value["executor_training"]["training_seed"])
            )
            goal_plane_z = float(initial_observation["desired_goal"][2])
        finally:
            reset_env.close()
        metadata.update(
            {
                "status": "completed_final_checkpoint",
                "primary_budget_eligible": True,
                "training_environment_steps": training_steps,
                "gradient_updates": gradient_updates,
                "diagnostic_evaluation_environment_steps": diagnostic_evaluation[
                    "environment_steps"
                ],
                "original_checkpoint": str(original_checkpoint.resolve()),
                "original_checkpoint_sha256": sha256(original_checkpoint),
                "finished_unix_time": time.time(),
            }
        )
        atomic_json(metadata_path, metadata)
        record = {
            "schema_version": 1,
            "protocol_id": value["protocol_id"],
            "protocol": str(PROTOCOL_PATH.resolve()),
            "protocol_sha256": sha256(PROTOCOL_PATH),
            "claim_level": value["claim_level"],
            "executor_type": "RL_Zoo_v2.7.0_SB3_Contrib_TQC_v2.7.1_with_HER",
            "checkpoint": str(paths["checkpoint"].resolve()),
            "checkpoint_sha256": sha256(paths["checkpoint"]),
            "eligible_checkpoint": value["executor_training"]["eligible_checkpoint"],
            "final_used_executor_training_environment_steps_E": training_steps,
            "final_checkpoint_training_environment_steps": training_steps,
            "final_checkpoint_gradient_updates": gradient_updates,
            "superseded_and_interrupted_attempts_budget_treatment": (
                "appendix_development_log_not_primary_E"
            ),
            "training_attempt": attempt_index,
            "training_attempt_record": str(metadata_path.resolve()),
            "training_attempt_record_sha256": sha256(metadata_path),
            "all_r26_attempt_records": _attempt_metadata(paths),
            "rl_zoo_original_checkpoint": str(original_checkpoint.resolve()),
            "rl_zoo_original_checkpoint_sha256": sha256(original_checkpoint),
            "rl_zoo_saved_recipe_audit": saved_recipe_audit,
            "effective_model_contract": model_contract,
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
            "package_versions": package_versions(),
            "wall_clock_seconds": float(time.time() - started),
            "generic_goal_achievement_signal_used": True,
            "hindsight_relabelled_goal_achievement_signal_used": True,
            "literal_reward_free_claim": False,
            "reward_free_with_respect_to_downstream_hidden_task": True,
            "evaluation_goal_bank_accessed": False,
            "hidden_task_reward_used": False,
        }
        atomic_json(paths["executor"], record)
        print(json.dumps(record, indent=2, sort_keys=True))
        return record
    except BaseException as error:
        if metadata.get("status") == "running":
            metadata.update(
                {
                    "status": "failed_or_interrupted_development_attempt",
                    "error_type": type(error).__name__,
                    "completed_episode_training_steps_lower_bound": (
                        _completed_monitor_steps(attempt_dir)
                    ),
                    "finished_unix_time": time.time(),
                }
            )
            atomic_json(metadata_path, metadata)
        raise
    finally:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()


def load_executor_record(value: dict | None = None) -> dict:
    value = protocol() if value is None else value
    paths = artifact_paths(value)
    if not paths["executor"].is_file():
        raise RuntimeError("R26 final executor record is missing")
    record = load_json(paths["executor"])
    checks = {
        "protocol": record["protocol_sha256"] == sha256(PROTOCOL_PATH),
        "checkpoint_exists": paths["checkpoint"].is_file(),
        "checkpoint_hash": paths["checkpoint"].is_file()
        and record["checkpoint_sha256"] == sha256(paths["checkpoint"]),
        "final_training_budget": int(
            record["final_checkpoint_training_environment_steps"]
        )
        == int(value["executor_training"]["environment_steps"]),
        "primary_E": int(record["final_used_executor_training_environment_steps_E"])
        == 1_000_000,
        "final_only": record["eligible_checkpoint"]
        == value["executor_training"]["eligible_checkpoint"],
        "inference_equivalent": bool(
            record["inference_loader_equivalence"]["passed"]
        ),
        "positive_control": bool(record["positive_control_passed"]),
        "same_bank": record["screen_bank_sha256"]
        == verify_screen_bank(value)["bank_sha256"],
        "no_evaluation_goals": not bool(record["evaluation_goal_bank_accessed"]),
        "no_hidden_reward": not bool(record["hidden_task_reward_used"]),
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R26 executor record changed: {failed}")
    return record


class TQCPushExecutor:
    def __init__(self, record: dict, *, device: str = "cpu") -> None:
        checkpoint = Path(record["checkpoint"]).resolve()
        if sha256(checkpoint) != record["checkpoint_sha256"]:
            raise RuntimeError("R26 checkpoint hash changed")
        self.model = load_inference_model(checkpoint, device=device)
        self.goal_plane_z_m = float(record["goal_plane_z_m"])
        self.target = np.zeros(3, dtype=np.float32)

    def set_target(self, _view, target: np.ndarray) -> None:
        raw = np.asarray(target, dtype=np.float32).reshape(-1)
        if raw.size == 2:
            self.target = np.asarray(
                [raw[0], raw[1], self.goal_plane_z_m], dtype=np.float32
            )
        elif raw.size == 3:
            self.target = raw.copy()
        else:
            raise ValueError("R26 FetchPush executor target must contain XYZ")

    def act(self, view) -> np.ndarray:
        observation = {
            "observation": np.asarray(view.vector, dtype=np.float32),
            "achieved_goal": np.asarray(view.achieved_goal, dtype=np.float32),
            "desired_goal": self.target.copy(),
        }
        action, _state = self.model.predict(observation, deterministic=True)
        return np.asarray(action, dtype=np.float32).reshape(4)


def executor_from_record(record: dict | None = None) -> TQCPushExecutor:
    return TQCPushExecutor(load_executor_record() if record is None else record)


def screen_candidate() -> dict:
    value = protocol()
    paths = artifact_paths(value)
    verify_positive_control_gate(value)
    record = load_executor_record(value)
    equivalence = audit_inference_equivalence(Path(record["checkpoint"]))
    report = _screen_controller(
        controller_label="final_R26_RL_Zoo_TQC_HER_executor",
        controller_factory=lambda: executor_from_record(record),
        output=paths["candidate_screen"],
        deterministic=True,
    )
    if "inference_loader_equivalence" not in report:
        report["inference_loader_equivalence"] = equivalence
        report["executor_checkpoint"] = record["checkpoint"]
        report["executor_checkpoint_sha256"] = record["checkpoint_sha256"]
        atomic_json(paths["candidate_screen"], report)
    print(json.dumps(_screen_summary(report), indent=2, sort_keys=True))
    return report


def gate_candidate() -> dict:
    value = protocol()
    paths = artifact_paths(value)
    manifest = verify_screen_bank(value)
    record = load_executor_record(value)
    if not paths["candidate_screen"].is_file():
        raise RuntimeError("run the R26 candidate chained screen first")
    screen = load_json(paths["candidate_screen"])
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
        "same_final_checkpoint": screen["executor_checkpoint_sha256"]
        == record["checkpoint_sha256"],
        "exact_training_budget": int(
            record["final_checkpoint_training_environment_steps"]
        )
        == 1_000_000,
        "exact_screen_budget": int(screen["screen_environment_steps"]) == 51_200,
        "final_checkpoint_only": record["eligible_checkpoint"]
        == value["executor_training"]["eligible_checkpoint"],
        "inference_loader_equivalence": bool(
            screen["inference_loader_equivalence"]["passed"]
        ),
        "positive_control_passed": bool(verify_positive_control_gate(value)["passed"]),
        "no_evaluation_goals": not bool(screen["evaluation_goal_bank_accessed"]),
        "no_hidden_reward": not bool(screen["hidden_task_reward_used"]),
    }
    payload = {
        "schema_version": 1,
        "protocol_id": value["protocol_id"],
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "executor_record": str(paths["executor"].resolve()),
        "executor_record_sha256": sha256(paths["executor"]),
        "executor_checkpoint": record["checkpoint"],
        "executor_checkpoint_sha256": record["checkpoint_sha256"],
        "final_used_executor_training_environment_steps_E": int(
            record["final_used_executor_training_environment_steps_E"]
        ),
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
        "passed": all(checks.values()),
        "next_action": (
            "bind_R26_and_rebuild_all_3600000_TF_SN_preparation_steps"
            if all(checks.values())
            else "stop_without_TF_SN_preparation_or_hidden_goal_evaluation"
        ),
        "primary_budget_if_bound": {
            "executor_training_E": 1_000_000,
            "tfsn_preparation": 3_600_000,
            "task_time_updates": 0,
            "total": 4_600_000,
        },
        "r22_training_steps_disclosed_as_development_not_primary_E": 3_000_000,
    }
    atomic_json(paths["candidate_gate"], payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def status() -> dict:
    value = protocol()
    paths = artifact_paths(value)
    report = {
        "protocol_id": value["protocol_id"],
        "screen_bank_frozen": paths["bank"].is_file()
        and paths["bank_manifest"].is_file(),
        "positive_control_screen_exists": paths["control_screen"].is_file(),
        "positive_control_gate_exists": paths["control_gate"].is_file(),
        "positive_control_passed": (
            bool(load_json(paths["control_gate"])["passed"])
            if paths["control_gate"].is_file()
            else False
        ),
        "training_attempts": len(_attempt_metadata(paths)),
        "executor_record_exists": paths["executor"].is_file(),
        "candidate_screen_exists": paths["candidate_screen"].is_file(),
        "candidate_gate_exists": paths["candidate_gate"].is_file(),
        "candidate_passed": (
            bool(load_json(paths["candidate_gate"])["passed"])
            if paths["candidate_gate"].is_file()
            else False
        ),
        "primary_E_if_final_executor_is_bound": 1_000_000,
        "r22_is_development_not_primary_E": True,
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
            "train",
            "screen-candidate",
            "gate-candidate",
            "status",
        ),
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.command == "audit":
        audit()
    elif args.command == "freeze-screen-bank":
        freeze_screen_bank()
    elif args.command == "screen-positive-control":
        screen_positive_control()
    elif args.command == "gate-positive-control":
        gate_positive_control()
    elif args.command == "train":
        train(args.device)
    elif args.command == "screen-candidate":
        screen_candidate()
    elif args.command == "gate-candidate":
        gate_candidate()
    else:
        status()


if __name__ == "__main__":
    main()
