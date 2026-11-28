#!/usr/bin/env python3
"""Train, screen, and bind the frozen FetchPush TD3+HER executor.

The executor may use generic FetchPush goal-achievement rewards and HER.  It
never reads the downstream development-goal bank or downstream task reward.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from scripts.fetch.hidden_goal.runtime import (
    get_task,
    hide_native_target,
    make_env,
    object_contact,
    restore_state,
    robotics_source_audit,
    sanitize_observation,
    set_hidden_goal,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL_PATH = HERE / "LEARNED_EXECUTOR_PROTOCOL.json"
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


def protocol() -> dict:
    value = load_json(PROTOCOL_PATH)
    reference = resolve(value["method_reference"])
    if not reference.is_file():
        raise RuntimeError("learned-executor method reference is missing")
    if sha256(reference) != value["method_reference_sha256"]:
        raise RuntimeError("learned-executor method reference changed")
    implementation = resolve(value["implementation"]["trainer_and_screen"])
    if sha256(implementation) != value["implementation"][
        "trainer_and_screen_sha256"
    ]:
        raise RuntimeError("learned-executor implementation changed")
    training = value["executor_training"]
    screen = value["chained_screen"]
    handoff = value["tfsn_handoff"]
    budget = value["comparison_budget"]
    order = value["execution_order"]
    expected = {
        "training_environment": training["environment"] == "FetchPush-v4",
        "training_steps": int(training["environment_steps"]) == 3_000_000,
        "clean_run_executor_budget": int(
            budget["planned_uninterrupted_executor_training_environment_steps"]
        ) == int(training["environment_steps"]),
        "all_attempts_budgeted": budget[
            "actual_executor_training_environment_steps_rule"
        ].startswith("sum_every_environment_step_from_every_executor_training_attempt"),
        "training_horizon": int(training["max_episode_steps"]) == 100,
        "generic_goal_source": (
            training["generic_goal_source"]
            == "unmodified_FetchPush_v4_native_reset_distribution"
        ),
        "no_literal_reward_free_claim": not bool(
            training["literal_no_reward_signal_claim"]
        ),
        "no_hidden_task_reward": not bool(training["hidden_task_reward_used"]),
        "screen_commands": (
            int(screen["chains"])
            * int(screen["commands_per_chain"])
            * int(screen["command_duration_primitive_steps"])
            == int(screen["screen_environment_steps"])
            == 51_200
        ),
        "screen_command_duration": (
            int(screen["command_duration_primitive_steps"]) == 100
        ),
        "catastrophe_gate": (
            float(screen["maximum_catastrophic_chain_rate"]) == 0.05
        ),
        "second_no_worse": (
            float(screen["minimum_second_to_first_contact_rate_ratio"]) == 1.0
        ),
        "full_preparation": (
            int(handoff["preparation_commands"]) == 36_000
            and int(handoff["preparation_environment_steps"]) == 3_600_000
        ),
        "zero_task_updates": int(handoff["task_time_gradient_updates"]) == 0,
        "clean_run_total_budget": int(
            budget["total_primary_environment_steps_if_no_restarts"]
        ) == 6_600_000,
        "actual_budget_formula": budget[
            "actual_total_primary_environment_steps_formula"
        ] == "E + 3600000",
        "mega_same_clean_run_budget": int(
            budget["mega_fetchpush_environment_steps_if_no_restarts"]
        ) == 6_600_000,
        "no_efficiency_claim": not bool(
            budget["fetchpush_efficiency_claim_permitted"]
        ),
        "parallel_execution_permitted": bool(
            order["fetch_training_may_run_in_parallel_with_antmaze_large_finetuning"]
        ),
        "no_antmaze_prerequisite": not bool(
            order["terminal_antmaze_gate_required"]
        ),
        "no_antmaze_input": not bool(order["antmaze_artifacts_are_fetch_inputs"]),
        "no_antmaze_dependency": not bool(
            order["scientific_dependency_on_antmaze"]
        ),
    }
    failed = sorted(name for name, passed in expected.items() if not passed)
    if failed:
        raise RuntimeError(f"learned-executor protocol invariants failed: {failed}")
    return value


def artifact_paths(value: dict | None = None) -> dict[str, Path]:
    value = protocol() if value is None else value
    root = resolve(value["artifacts"]["root"])
    return {
        "root": root,
        "bank": root / value["artifacts"]["screen_bank"],
        "bank_manifest": root / value["artifacts"]["screen_bank_manifest"],
        "checkpoint": root / value["artifacts"]["executor_checkpoint"],
        "executor": root / value["artifacts"]["executor_record"],
        "screen": root / value["artifacts"]["screen_report"],
        "gate": root / value["artifacts"]["gate"],
        "attempts": root / value["artifacts"]["training_attempt_directory"],
        "training_lock": root / value["artifacts"]["training_lock"],
    }


def package_versions() -> dict[str, str]:
    import gymnasium
    import stable_baselines3
    import torch

    return {
        "stable_baselines3": stable_baselines3.__version__,
        "gymnasium": gymnasium.__version__,
        "torch": torch.__version__,
    }


def verify_versions(value: dict) -> dict[str, str]:
    actual = package_versions()
    expected = value["environment_contract"]
    checks = {
        "stable_baselines3": actual["stable_baselines3"]
        == expected["stable_baselines3_version"],
        "gymnasium": actual["gymnasium"] == expected["gymnasium_version"],
        "torch": actual["torch"] == expected["torch_version"],
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"learned-executor package versions changed: {failed}")
    return actual


def audit() -> dict:
    value = protocol()
    paths = artifact_paths(value)
    source = robotics_source_audit(require_commit=True)
    versions = verify_versions(value)
    env = make_env(TASK, int(value["executor_training"]["max_episode_steps"]))
    try:
        observation, _info = env.reset(
            seed=int(value["executor_training"]["training_seed"])
        )
        action_shape = tuple(int(part) for part in env.action_space.shape)
        observation_keys = sorted(observation)
        distance_threshold = float(env.unwrapped.distance_threshold)
    finally:
        env.close()
    checks = {
        "source_commit": source["source_commit"]
        == value["environment_contract"]["gymnasium_robotics_commit"],
        "action_shape": action_shape == (4,),
        "observation_keys": observation_keys
        == sorted(value["executor_training"]["policy_observation_keys"]),
        "native_radius": distance_threshold
        == float(value["chained_screen"]["success_radius_m"]),
        "evaluation_goals_not_training_inputs": not bool(
            value["evaluation_goals_used_for_executor_training_or_screening"]
        ),
        "hidden_task_reward_not_used": not bool(
            value["hidden_task_reward_used_for_executor_training_or_screening"]
        ),
    }
    report = {
        "schema_version": 1,
        "protocol_id": value["protocol_id"],
        "protocol": str(PROTOCOL_PATH.resolve()),
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "method_reference": str(resolve(value["method_reference"])),
        "method_reference_sha256": value["method_reference_sha256"],
        "checks": checks,
        "package_versions": versions,
        "robotics_source": source,
        "screen_bank_frozen": paths["bank"].is_file()
        and paths["bank_manifest"].is_file(),
        "executor_training_started": paths["checkpoint"].is_file()
        or paths["executor"].is_file(),
        "passed": all(checks.values()),
        "literal_reward_free_claim": False,
        "reward_free_with_respect_to_downstream_hidden_task": True,
        "evaluation_goal_bank_accessed": False,
        "hidden_task_reward_used": False,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        raise RuntimeError("learned-executor audit failed")
    return report


def freeze_screen_bank() -> dict:
    value = protocol()
    paths = artifact_paths(value)
    if paths["bank_manifest"].is_file():
        return verify_screen_bank(value)
    if paths["checkpoint"].exists() or paths["executor"].exists():
        raise RuntimeError("screen bank cannot be frozen after executor training")
    screen = value["chained_screen"]
    chains = int(screen["chains"])
    commands = int(screen["commands_per_chain"])
    start_seed = int(screen["start_seed"])
    goal_seed = int(screen["goal_seed"])
    source = robotics_source_audit(require_commit=True)
    starts_qpos = []
    starts_qvel = []
    starts_mocap_pos = []
    starts_mocap_quat = []
    starts_achieved = []
    goals = np.empty((chains, commands, 3), dtype=np.float64)
    env = make_env(
        TASK,
        int(screen["commands_per_chain"])
        * int(screen["command_duration_primitive_steps"]),
    )
    try:
        for chain in range(chains):
            start_observation, _info = env.reset(seed=start_seed + chain)
            data = env.unwrapped.data
            starts_qpos.append(np.asarray(data.qpos, np.float64).copy())
            starts_qvel.append(np.asarray(data.qvel, np.float64).copy())
            starts_mocap_pos.append(np.asarray(data.mocap_pos, np.float64).copy())
            starts_mocap_quat.append(np.asarray(data.mocap_quat, np.float64).copy())
            starts_achieved.append(
                np.asarray(start_observation["achieved_goal"], np.float64).copy()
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
        "screen_environment_steps": int(screen["screen_environment_steps"]),
        "start_seed_range_inclusive": [start_seed, start_seed + chains - 1],
        "goal_seed_range_inclusive": [
            goal_seed,
            goal_seed + chains * commands - 1,
        ],
        "goal_z_min_m": float(goals[..., 2].min()),
        "goal_z_max_m": float(goals[..., 2].max()),
        "physical_start_storage": "full_qpos_qvel_mocap_snapshot",
        "goal_source": screen["goal_source"],
        "robotics_source": source,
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
        raise RuntimeError("frozen learned-executor screen bank is missing")
    manifest = load_json(paths["bank_manifest"])
    screen = value["chained_screen"]
    checks = {
        "protocol": manifest["protocol_sha256"] == sha256(PROTOCOL_PATH),
        "bank": manifest["bank_sha256"] == sha256(paths["bank"]),
        "chains": int(manifest["chains"]) == int(screen["chains"]),
        "commands": int(manifest["commands_per_chain"])
        == int(screen["commands_per_chain"]),
        "steps": int(manifest["screen_environment_steps"])
        == int(screen["screen_environment_steps"]),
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
        raise RuntimeError(f"frozen screen bank changed: {failed}")
    return manifest


def load_executor_record(value: dict | None = None) -> dict:
    value = protocol() if value is None else value
    paths = artifact_paths(value)
    if not paths["executor"].is_file():
        raise RuntimeError("learned FetchPush executor record is missing")
    record = load_json(paths["executor"])
    attempts = training_attempt_summary(paths)
    checks = {
        "protocol": record["protocol_sha256"] == sha256(PROTOCOL_PATH),
        "final_checkpoint_environment_steps": int(
            record["final_checkpoint_training_environment_steps"]
        ) == int(value["executor_training"]["environment_steps"]),
        "all_attempt_environment_steps_counted": int(
            record["executor_training_environment_steps"]
        ) >= int(record["final_checkpoint_training_environment_steps"]),
        "attempt_environment_steps_unchanged": int(
            record["executor_training_environment_steps"]
        ) == int(attempts["executor_training_environment_steps"]),
        "attempt_gradient_batches_unchanged": int(
            record["executor_training_gradient_batches"]
        ) == int(attempts["executor_training_gradient_batches"]),
        "attempt_records_unchanged": record["training_attempts"]
        == attempts["attempts"],
        "checkpoint_path": Path(record["checkpoint"]).resolve()
        == paths["checkpoint"].resolve(),
        "checkpoint_exists": paths["checkpoint"].is_file(),
        "checkpoint_hash": paths["checkpoint"].is_file()
        and record["checkpoint_sha256"] == sha256(paths["checkpoint"]),
        "final_only": record["eligible_checkpoint"]
        == value["executor_training"]["eligible_checkpoint"],
        "no_evaluation_goals": not bool(record["evaluation_goal_bank_accessed"]),
        "no_hidden_reward": not bool(record["hidden_task_reward_used"]),
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"learned executor record changed: {failed}")
    return record


def initialize_attempt_counter(path: Path) -> np.memmap:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise RuntimeError(f"training attempt counter already exists: {path}")
    counter = np.memmap(path, dtype=np.int64, mode="w+", shape=(2,))
    counter[:] = 0
    counter.flush()
    return counter


def training_attempt_summary(paths: dict[str, Path]) -> dict:
    attempts = []
    total_steps = 0
    total_gradient_batches = 0
    if paths["attempts"].is_dir():
        for counter_path in sorted(paths["attempts"].glob("attempt_*_counter.bin")):
            if counter_path.stat().st_size != 2 * np.dtype(np.int64).itemsize:
                raise RuntimeError(f"invalid training attempt counter: {counter_path}")
            counter = np.memmap(counter_path, dtype=np.int64, mode="r", shape=(2,))
            steps, updates = (int(counter[0]), int(counter[1]))
            metadata_path = counter_path.with_name(
                counter_path.name.replace("_counter.bin", ".json")
            )
            metadata = load_json(metadata_path) if metadata_path.is_file() else {
                "status": "unclean_interruption_without_final_metadata"
            }
            attempts.append({
                "counter": str(counter_path.resolve()),
                "counter_sha256": sha256(counter_path),
                "environment_steps": steps,
                "recorded_gradient_batches": updates,
                "metadata": str(metadata_path.resolve()),
                "metadata_sha256": (
                    sha256(metadata_path) if metadata_path.is_file() else None
                ),
                "status": metadata.get("status"),
            })
            total_steps += steps
            total_gradient_batches += updates
    return {
        "attempts": attempts,
        "attempt_count": len(attempts),
        "executor_training_environment_steps": total_steps,
        "executor_training_gradient_batches": total_gradient_batches,
    }


def train(device: str) -> dict:
    import fcntl
    import torch
    from stable_baselines3 import TD3
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.noise import NormalActionNoise
    from stable_baselines3.her.her_replay_buffer import HerReplayBuffer

    value = protocol()
    verify_versions(value)
    bank = verify_screen_bank(value)
    paths = artifact_paths(value)
    if paths["executor"].is_file():
        record = load_executor_record(value)
        print(json.dumps(record, indent=2, sort_keys=True))
        return record
    if paths["checkpoint"].exists():
        raise RuntimeError(
            "final checkpoint exists without an executor record; audit it "
            "manually rather than silently resuming or overwriting"
        )
    if paths["screen"].exists() or paths["gate"].exists():
        raise RuntimeError("screen artifacts exist before executor training")
    paths["training_lock"].parent.mkdir(parents=True, exist_ok=True)
    lock = paths["training_lock"].open("a+")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        lock.close()
        raise RuntimeError("another FetchPush executor training attempt is running") from error
    if paths["executor"].is_file():
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()
        record = load_executor_record(value)
        print(json.dumps(record, indent=2, sort_keys=True))
        return record
    config = value["executor_training"]
    seed = int(config["training_seed"])
    previous = training_attempt_summary(paths)
    attempt_index = int(previous["attempt_count"]) + 1
    counter_path = paths["attempts"] / f"attempt_{attempt_index:04d}_counter.bin"
    metadata_path = paths["attempts"] / f"attempt_{attempt_index:04d}.json"
    counter = initialize_attempt_counter(counter_path)
    attempt_metadata = {
        "schema_version": 1,
        "protocol_id": value["protocol_id"],
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "attempt": attempt_index,
        "status": "running",
        "counter": str(counter_path.resolve()),
        "training_seed": seed,
        "target_environment_steps": int(config["environment_steps"]),
        "started_unix_time": time.time(),
    }
    atomic_json(metadata_path, attempt_metadata)

    class PersistentAttemptCounter(BaseCallback):
        def __init__(self, attempt_counter, flush_interval: int):
            super().__init__()
            self.attempt_counter = attempt_counter
            self.flush_interval = int(flush_interval)

        def _on_step(self) -> bool:
            self.attempt_counter[0] = int(self.model.num_timesteps)
            self.attempt_counter[1] = int(self.model._n_updates)
            if int(self.model.num_timesteps) % self.flush_interval == 0:
                self.attempt_counter.flush()
            return True

    np.random.seed(seed)
    torch.manual_seed(seed)
    env = make_env(TASK, int(config["max_episode_steps"]))
    initial_observation, _info = env.reset(seed=seed)
    goal_plane_z = float(initial_observation["desired_goal"][2])
    action_dimension = int(np.prod(env.action_space.shape))
    noise = NormalActionNoise(
        mean=np.zeros(action_dimension, dtype=np.float32),
        sigma=np.full(
            action_dimension,
            float(config["action_noise_normal_sigma"]),
            dtype=np.float32,
        ),
    )
    started = time.time()
    model = None
    try:
        model = TD3(
            config["policy"],
            env,
            learning_rate=float(config["learning_rate"]),
            buffer_size=int(config["replay_buffer_size"]),
            learning_starts=int(config["learning_starts"]),
            batch_size=int(config["batch_size"]),
            tau=float(config["target_update_tau"]),
            gamma=float(config["discount"]),
            train_freq=(int(config["train_frequency_episodes"]), "episode"),
            gradient_steps=int(config["gradient_steps"]),
            action_noise=noise,
            replay_buffer_class=HerReplayBuffer,
            replay_buffer_kwargs={
                "n_sampled_goal": int(config["her_sampled_goals"]),
                "goal_selection_strategy": config["her_goal_selection_strategy"],
                "copy_info_dict": bool(config["her_copy_info_dict"]),
            },
            policy_delay=int(config["policy_delay"]),
            target_policy_noise=float(config["target_policy_noise"]),
            target_noise_clip=float(config["target_noise_clip"]),
            policy_kwargs={
                "net_arch": [int(width) for width in config["policy_hidden_layers"]],
                "activation_fn": torch.nn.ReLU,
            },
            verbose=1,
            seed=seed,
            device=device,
        )
        model.learn(
            total_timesteps=int(config["environment_steps"]),
            callback=PersistentAttemptCounter(
                counter, int(config["max_episode_steps"])
            ),
            log_interval=100,
            reset_num_timesteps=True,
            progress_bar=False,
        )
        if int(model.num_timesteps) != int(config["environment_steps"]):
            raise RuntimeError("TD3 did not stop at the exact frozen environment budget")
        paths["checkpoint"].parent.mkdir(parents=True, exist_ok=True)
        temporary = paths["checkpoint"].with_name(
            f".{paths['checkpoint'].name}.{os.getpid()}.tmp.zip"
        )
        model.save(str(temporary))
        if not temporary.is_file():
            raise RuntimeError("Stable-Baselines3 did not create the expected checkpoint")
        os.replace(temporary, paths["checkpoint"])
        counter[0] = int(model.num_timesteps)
        counter[1] = int(model._n_updates)
        counter.flush()
        final_gradient_batches = int(model._n_updates)
        attempt_metadata.update({
            "status": "completed_final_checkpoint",
            "environment_steps": int(model.num_timesteps),
            "gradient_batches": final_gradient_batches,
            "finished_unix_time": time.time(),
        })
        atomic_json(metadata_path, attempt_metadata)
    except BaseException as error:
        if model is not None:
            counter[0] = int(model.num_timesteps)
            counter[1] = int(model._n_updates)
        counter.flush()
        attempt_metadata.update({
            "status": "interrupted_or_failed",
            "environment_steps": int(counter[0]),
            "gradient_batches": int(counter[1]),
            "error_type": type(error).__name__,
            "finished_unix_time": time.time(),
        })
        atomic_json(metadata_path, attempt_metadata)
        raise
    finally:
        env.close()
        counter.flush()
        del counter
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()
    attempts = training_attempt_summary(paths)
    record = {
        "schema_version": 1,
        "protocol_id": value["protocol_id"],
        "protocol": str(PROTOCOL_PATH.resolve()),
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "claim_level": value["claim_level"],
        "executor_type": "stable_baselines3_TD3_with_HER",
        "checkpoint": str(paths["checkpoint"].resolve()),
        "checkpoint_sha256": sha256(paths["checkpoint"]),
        "eligible_checkpoint": config["eligible_checkpoint"],
        "final_checkpoint_training_environment_steps": int(
            config["environment_steps"]
        ),
        "final_checkpoint_training_gradient_batches": final_gradient_batches,
        "executor_training_environment_steps": int(
            attempts["executor_training_environment_steps"]
        ),
        "executor_training_gradient_batches": int(
            attempts["executor_training_gradient_batches"]
        ),
        "training_attempts": attempts["attempts"],
        "training_attempt_count": int(attempts["attempt_count"]),
        "actor_update_policy_delay": int(config["policy_delay"]),
        "training_seed": seed,
        "goal_plane_z_m": goal_plane_z,
        "screen_bank": str(paths["bank"].resolve()),
        "screen_bank_sha256": bank["bank_sha256"],
        "execution_order": {
            "fetch_training_may_run_in_parallel_with_antmaze_large_finetuning": True,
            "terminal_antmaze_gate_required": False,
            "antmaze_artifacts_used": False,
        },
        "package_versions": package_versions(),
        "wall_clock_seconds": float(time.time() - started),
        "generic_goal_achievement_signal_used": True,
        "hindsight_relabelled_goal_achievement_signal_used": True,
        "literal_reward_free_claim": False,
        "reward_free_with_respect_to_downstream_hidden_task": True,
        "evaluation_goal_bank_accessed": False,
        "hidden_task_reward_used": False,
        "passed": True,
    }
    atomic_json(paths["executor"], record)
    print(json.dumps(record, indent=2, sort_keys=True))
    return record


class LearnedPushExecutor:
    """Goal-conditioned executor exposing the existing 2-D command interface."""

    def __init__(
        self,
        checkpoint: Path,
        goal_plane_z_m: float,
        checkpoint_sha256: str | None = None,
        device: str = "cpu",
    ) -> None:
        from stable_baselines3 import TD3

        checkpoint = Path(checkpoint).resolve()
        if checkpoint_sha256 is not None and sha256(checkpoint) != checkpoint_sha256:
            raise RuntimeError("learned executor checkpoint hash changed")
        self.model = TD3.load(str(checkpoint), device=device)
        self.goal_plane_z_m = float(goal_plane_z_m)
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
            raise ValueError("learned FetchPush executor target must have 2 or 3 values")

    def act(self, view) -> np.ndarray:
        observation = {
            "observation": np.asarray(view.vector, dtype=np.float32),
            "achieved_goal": np.asarray(view.achieved_goal, dtype=np.float32),
            "desired_goal": self.target.copy(),
        }
        action, _state = self.model.predict(observation, deterministic=True)
        return np.asarray(action, dtype=np.float32).reshape(4)


def executor_from_record(record: dict | None = None) -> LearnedPushExecutor:
    record = load_executor_record() if record is None else record
    return LearnedPushExecutor(
        Path(record["checkpoint"]),
        float(record["goal_plane_z_m"]),
        checkpoint_sha256=record["checkpoint_sha256"],
        device="cpu",
    )


def maximum_pairwise_displacement(points: np.ndarray) -> float:
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 2:
        return 0.0
    delta = points[:, None, :] - points[None, :, :]
    return float(np.linalg.norm(delta, axis=-1).max())


def command_screen_metrics(
    achieved: np.ndarray,
    contacts: np.ndarray,
    goal: np.ndarray,
    *,
    success_radius: float,
    lost_drop: float,
    contact_window: int,
    maximum_stuck_motion: float,
) -> dict:
    achieved = np.asarray(achieved, dtype=np.float64)
    contacts = np.asarray(contacts, dtype=bool)
    goal = np.asarray(goal, dtype=np.float64).reshape(3)
    distance = np.linalg.norm(achieved - goal[None], axis=1)
    success = bool(np.any(distance <= float(success_radius)))
    lost = bool(np.any(achieved[:, 2] <= goal[2] - float(lost_drop)))
    terminal = achieved[-int(contact_window):]
    terminal_contacts = contacts[-int(contact_window):]
    terminal_motion = maximum_pairwise_displacement(terminal)
    stuck = bool(
        not success
        and len(terminal) == int(contact_window)
        and bool(np.all(terminal_contacts))
        and terminal_motion <= float(maximum_stuck_motion)
    )
    return {
        "success": success,
        "best_goal_distance_m": float(distance.min()),
        "endpoint_goal_distance_m": float(distance[-1]),
        "lost_block": lost,
        "stuck_against_gripper": stuck,
        "terminal_window_all_object_gripper_contact": bool(
            len(terminal_contacts) == int(contact_window)
            and np.all(terminal_contacts)
        ),
        "terminal_window_maximum_pairwise_block_displacement_m": terminal_motion,
    }


def frozen_gate_checks(
    *,
    first_rate: float,
    second_rate: float,
    catastrophic_rate: float,
    screen_steps: int,
    training_steps: int,
    config: dict,
) -> dict[str, bool]:
    return {
        "first_command_contact_rate_at_least_absolute_floor": float(first_rate)
        >= float(config["minimum_first_command_contact_rate"]),
        "second_command_contact_rate_no_worse_than_first": float(second_rate)
        >= float(first_rate),
        "catastrophic_chain_rate_at_most_predeclared_maximum": float(
            catastrophic_rate
        ) <= float(config["maximum_catastrophic_chain_rate"]),
        "exact_screen_interaction_budget": int(screen_steps)
        == int(config["screen_environment_steps"]),
        "final_checkpoint_only": int(training_steps) == 3_000_000,
    }


def screen() -> dict:
    value = protocol()
    paths = artifact_paths(value)
    bank_manifest = verify_screen_bank(value)
    record = load_executor_record(value)
    if paths["screen"].is_file():
        saved = load_json(paths["screen"])
        if (
            saved.get("executor_checkpoint_sha256") == record["checkpoint_sha256"]
            and saved.get("screen_bank_sha256") == bank_manifest["bank_sha256"]
        ):
            print(json.dumps(saved, indent=2, sort_keys=True))
            return saved
        raise RuntimeError("existing screen belongs to another executor or bank")
    config = value["chained_screen"]
    executor = executor_from_record(record)
    rows = []
    chain_rows = []
    steps = 0
    with np.load(paths["bank"], allow_pickle=False) as bank:
        starts_qpos = bank["start_qpos"]
        starts_qvel = bank["start_qvel"]
        starts_mocap_pos = bank["start_mocap_pos"]
        starts_mocap_quat = bank["start_mocap_quat"]
        starts_achieved = bank["start_achieved_goal"]
        goals = bank["command_goal"]
        start_seeds = bank["start_seed"]
        goal_seeds = bank["command_goal_seed"]
    env = make_env(
        TASK,
        int(config["commands_per_chain"])
        * int(config["command_duration_primitive_steps"]),
    )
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
            restored = np.asarray(observation["achieved_goal"], np.float64)
            if not np.allclose(restored, starts_achieved[chain], atol=1e-9, rtol=0.0):
                raise RuntimeError("frozen FetchPush physical start did not restore")
            chain_lost = False
            chain_stuck = False
            for command in range(int(config["commands_per_chain"])):
                goal = np.asarray(goals[chain, command], np.float64)
                set_hidden_goal(env, goal)
                hide_native_target(env)
                observation = env.unwrapped._get_obs()
                executor.set_target(sanitize_observation(observation), goal)
                achieved_rows = []
                contact_rows = []
                for primitive in range(int(config["command_duration_primitive_steps"])):
                    action = executor.act(sanitize_observation(observation))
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
                        raise RuntimeError("screen environment ended before chain horizon")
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
                rows.append({
                    "chain": chain,
                    "command_index": command,
                    "start_seed": int(start_seeds[chain]),
                    "goal_seed": int(goal_seeds[chain, command]),
                    "goal_xyz": goal.tolist(),
                    "endpoint_xyz": achieved_rows[-1].tolist(),
                    **metrics,
                })
            chain_rows.append({
                "chain": chain,
                "lost_block": bool(chain_lost),
                "stuck_against_gripper": bool(chain_stuck),
                "catastrophic": bool(chain_lost or chain_stuck),
            })
            if (chain + 1) % 16 == 0:
                print(f"FetchPush chained screen {chain + 1}/{config['chains']}", flush=True)
    finally:
        env.close()
    if steps != int(config["screen_environment_steps"]):
        raise RuntimeError("chained screen interaction accounting failed")
    first = [row["success"] for row in rows if row["command_index"] == 0]
    second = [row["success"] for row in rows if row["command_index"] == 1]
    first_rate = float(np.mean(first))
    second_rate = float(np.mean(second))
    report = {
        "schema_version": 1,
        "protocol_id": value["protocol_id"],
        "claim_level": value["claim_level"],
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "executor_record": str(paths["executor"].resolve()),
        "executor_record_sha256": sha256(paths["executor"]),
        "executor_checkpoint": record["checkpoint"],
        "executor_checkpoint_sha256": record["checkpoint_sha256"],
        "screen_bank": str(paths["bank"].resolve()),
        "screen_bank_sha256": bank_manifest["bank_sha256"],
        "chains": int(config["chains"]),
        "commands_per_chain": int(config["commands_per_chain"]),
        "command_duration_primitive_steps": int(
            config["command_duration_primitive_steps"]
        ),
        "screen_environment_steps": steps,
        "first_command_contact_rate": first_rate,
        "second_command_contact_rate": second_rate,
        "second_to_first_contact_rate_ratio": (
            second_rate / first_rate if first_rate > 0.0 else None
        ),
        "lost_block_chain_rate": float(np.mean([
            row["lost_block"] for row in chain_rows
        ])),
        "stuck_against_gripper_chain_rate": float(np.mean([
            row["stuck_against_gripper"] for row in chain_rows
        ])),
        "catastrophic_chain_rate": float(np.mean([
            row["catastrophic"] for row in chain_rows
        ])),
        "wall_clock_seconds": float(time.time() - started),
        "policy_actions_deterministic": True,
        "reset_between_commands": False,
        "generic_goal_achievement_signal_used_for_metric": True,
        "evaluation_goal_bank_accessed": False,
        "hidden_task_reward_used": False,
        "rows": rows,
        "chain_rows": chain_rows,
        "passed_conformance": True,
    }
    atomic_json(paths["screen"], report)
    print(json.dumps({key: value for key, value in report.items() if key not in {"rows", "chain_rows"}}, indent=2, sort_keys=True))
    return report


def gate() -> dict:
    value = protocol()
    paths = artifact_paths(value)
    record = load_executor_record(value)
    bank = verify_screen_bank(value)
    if not paths["screen"].is_file():
        raise RuntimeError("run the frozen chained screen before gating")
    screen_report = load_json(paths["screen"])
    if screen_report["executor_checkpoint_sha256"] != record["checkpoint_sha256"]:
        raise RuntimeError("screen evaluated another executor checkpoint")
    if screen_report["screen_bank_sha256"] != bank["bank_sha256"]:
        raise RuntimeError("screen used another frozen bank")
    config = value["chained_screen"]
    first = float(screen_report["first_command_contact_rate"])
    second = float(screen_report["second_command_contact_rate"])
    catastrophic = float(screen_report["catastrophic_chain_rate"])
    checks = frozen_gate_checks(
        first_rate=first,
        second_rate=second,
        catastrophic_rate=catastrophic,
        screen_steps=int(screen_report["screen_environment_steps"]),
        training_steps=int(record["final_checkpoint_training_environment_steps"]),
        config=config,
    )
    checks.update({
        "same_frozen_bank": screen_report["screen_bank_sha256"]
        == bank["bank_sha256"],
        "no_evaluation_goal_access": not bool(
            screen_report["evaluation_goal_bank_accessed"]
        ),
        "no_hidden_task_reward": not bool(screen_report["hidden_task_reward_used"]),
    })
    payload = {
        "schema_version": 1,
        "protocol_id": value["protocol_id"],
        "claim_level": value["claim_level"],
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "executor_record": str(paths["executor"].resolve()),
        "executor_record_sha256": sha256(paths["executor"]),
        "executor_checkpoint": record["checkpoint"],
        "executor_checkpoint_sha256": record["checkpoint_sha256"],
        "executor_training_environment_steps": int(
            record["executor_training_environment_steps"]
        ),
        "final_checkpoint_training_environment_steps": int(
            record["final_checkpoint_training_environment_steps"]
        ),
        "executor_training_gradient_batches": int(
            record["executor_training_gradient_batches"]
        ),
        "goal_plane_z_m": float(record["goal_plane_z_m"]),
        "screen": str(paths["screen"].resolve()),
        "screen_sha256": sha256(paths["screen"]),
        "screen_bank_sha256": bank["bank_sha256"],
        "screen_environment_steps": int(screen_report["screen_environment_steps"]),
        "thresholds_frozen_before_executor_training": {
            "minimum_first_command_contact_rate": float(
                config["minimum_first_command_contact_rate"]
            ),
            "minimum_second_to_first_contact_rate_ratio": float(
                config["minimum_second_to_first_contact_rate_ratio"]
            ),
            "maximum_catastrophic_chain_rate": float(
                config["maximum_catastrophic_chain_rate"]
            ),
        },
        "candidate": {
            "first_command_contact_rate": first,
            "second_command_contact_rate": second,
            "second_to_first_contact_rate_ratio": (
                second / first if first > 0.0 else None
            ),
            "lost_block_chain_rate": float(
                screen_report["lost_block_chain_rate"]
            ),
            "stuck_against_gripper_chain_rate": float(
                screen_report["stuck_against_gripper_chain_rate"]
            ),
            "catastrophic_chain_rate": catastrophic,
        },
        "checks": checks,
        "passed": all(checks.values()),
        "next_action": (
            "bind_executor_and_rebuild_all_3600000_TF_SN_preparation_steps"
            if all(checks.values())
            else "stop_without_TF_SN_preparation_or_hidden_goal_evaluation"
        ),
        "evaluation_goal_bank_accessed": False,
        "hidden_task_reward_used": False,
    }
    atomic_json(paths["gate"], payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def status() -> dict:
    value = protocol()
    paths = artifact_paths(value)
    report = {
        "protocol_id": value["protocol_id"],
        "screen_bank_frozen": paths["bank"].is_file()
        and paths["bank_manifest"].is_file(),
        "antmaze_order_prerequisite": None,
        "parallel_with_antmaze_permitted": True,
        "executor_record_exists": paths["executor"].is_file(),
        "screen_report_exists": paths["screen"].is_file(),
        "gate_exists": paths["gate"].is_file(),
        "fetch_training_may_start": bool(
            paths["bank"].is_file()
            and paths["bank_manifest"].is_file()
        ),
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=("audit", "freeze-screen-bank", "train", "screen", "gate", "status"),
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.command == "audit":
        audit()
    elif args.command == "freeze-screen-bank":
        freeze_screen_bank()
    elif args.command == "train":
        train(args.device)
    elif args.command == "screen":
        screen()
    elif args.command == "gate":
        gate()
    else:
        status()


if __name__ == "__main__":
    main()
