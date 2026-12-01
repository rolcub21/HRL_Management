#!/usr/bin/env python3
"""Collect the frozen 24,000-command reward-free R23 bootstrap stage."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.executor import (
    COMMAND_STEPS,
    STATE_DIM,
    OfficialCRLExecutor,
    RewardFreeLargeEnv,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.contract import (
    load_preparation_contract,
    stream_seed,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PROTOCOL = HERE.parent / "PREPARATION_PROTOCOL.json"
EXECUTOR_FREEZE = HERE.parent / "EXECUTOR_FREEZE.json"
PROTOCOL_VALUE = json.loads(PROTOCOL.read_text())
TASKS = int(PROTOCOL_VALUE["preparation_budget"]["bootstrap"]["tasks"])
COMMANDS = int(
    PROTOCOL_VALUE["preparation_budget"]["bootstrap"]["commands_per_task"]
)
COMMANDS_PER_EPISODE = int(
    PROTOCOL_VALUE["benchmark"]["commands_per_physical_episode"]
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def stable_manifest(value: dict) -> dict:
    """Exclude invocation timing while comparing immutable collection facts."""
    return {
        key: item
        for key, item in value.items()
        if key != "wall_clock_seconds_this_invocation"
    }


CANONICAL_PHASE_MANIFEST_KEYS = frozenset({
    "schema_version",
    "method_revision",
    "preparation_seed",
    "phase",
    "tasks",
    "commands_per_task",
    "commands",
    "parts",
    "executor_checkpoint_sha256",
    "task_reward_used",
    "hidden_goals_used",
})


def canonical_phase_manifest(value: dict) -> dict:
    """Project a collection report onto the immutable runtime manifest core."""
    return {key: value[key] for key in CANONICAL_PHASE_MANIFEST_KEYS}


def write_or_resume_manifest(path: Path, report: dict) -> dict:
    """Never rewrite a completed collection manifest on a resume.

    ``prepare_stage.ensure_phase_manifests`` historically replaces the rich
    collector report with an exact compact runtime schema.  Accept that one
    schema only when every immutable field (including every ordered part hash)
    agrees; retain strict comparison for rich collector manifests.
    """
    if path.is_file():
        existing = json.loads(path.read_text())
        existing_stable = stable_manifest(existing)
        report_stable = stable_manifest(report)
        exact_match = existing_stable == report_stable
        compact_runtime_match = (
            frozenset(existing_stable) == CANONICAL_PHASE_MANIFEST_KEYS
            and CANONICAL_PHASE_MANIFEST_KEYS.issubset(report_stable)
            and canonical_phase_manifest(existing_stable)
            == canonical_phase_manifest(report_stable)
        )
        if not exact_match and not compact_runtime_match:
            raise RuntimeError(f"completed collection manifest changed: {path}")
        return existing
    atomic_json(path, report)
    return report


def atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def task_seed(task: int, preparation_seed: int = 0) -> int:
    return stream_seed(
        7_400_000 + 10_000_019 * int(task), preparation_seed
    )


def load_contract(args: argparse.Namespace) -> tuple[dict, dict, dict]:
    protocol = load_preparation_contract(
        args.protocol, args.preparation_seed
    )
    freeze = json.loads(args.executor_freeze.read_text())
    dataset_audit = json.loads(args.dataset_audit.read_text())
    if int(protocol["preparation_seed"]) != int(args.preparation_seed):
        raise RuntimeError("preparation protocol resolved another seed")
    bootstrap = protocol["preparation_budget"]["bootstrap"]
    if (
        int(bootstrap["tasks"]) != TASKS
        or int(bootstrap["commands_per_task"]) != COMMANDS
        or int(bootstrap["commands"]) != TASKS * COMMANDS
    ):
        raise RuntimeError("R23 bootstrap allocation changed")
    if int(protocol["benchmark"]["commands_per_physical_episode"]) != COMMANDS_PER_EPISODE:
        raise RuntimeError("R23 physical horizon changed")
    if sha256(args.executor_freeze) != protocol["executor_freeze_sha256"]:
        raise RuntimeError("R23 executor freeze changed")
    if freeze["checkpoint_sha256"] != protocol["executor_checkpoint_sha256"]:
        raise RuntimeError("R23 executor checkpoint changed")
    dataset = dataset_audit["details"]["dataset"]["train"]
    if Path(dataset["path"]).resolve() != args.train_dataset.resolve():
        raise RuntimeError("R23 training dataset differs from preflight")
    if sha256(args.train_dataset) != dataset["sha256"]:
        raise RuntimeError("R23 training dataset hash changed")
    if protocol["native_evaluation_panel_accessed"]:
        raise RuntimeError("R23 refuses an opened native panel")
    return protocol, freeze, dataset_audit


def reset_bank(args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray]:
    episodes = (COMMANDS + COMMANDS_PER_EPISODE - 1) // COMMANDS_PER_EPISODE
    path = args.output / "collection/reset_bank.npz"
    with np.load(args.train_dataset, allow_pickle=False) as stored:
        observation_xy = np.asarray(stored["observations"][:, :2], np.float32)
    rng = np.random.default_rng(stream_seed(7_400_000, args.preparation_seed))
    count = TASKS * episodes
    if count > len(observation_xy):
        raise RuntimeError("not enough reward-free rows for R23 reset bank")
    index = rng.choice(len(observation_xy), size=count, replace=False)
    xy = observation_xy[index].reshape(TASKS, episodes, 2)
    seeds = np.empty((TASKS, episodes), np.int64)
    for task in range(TASKS):
        for episode in range(episodes):
            seeds[task, episode] = task_seed(
                task, args.preparation_seed
            ) + episode
    if path.is_file():
        with np.load(path, allow_pickle=False) as stored:
            if not np.array_equal(stored["dataset_index"], index):
                raise RuntimeError("R23 reset dataset rows changed")
            if not np.array_equal(stored["xy"], xy):
                raise RuntimeError("R23 reset coordinates changed")
            if not np.array_equal(stored["seed"], seeds):
                raise RuntimeError("R23 reset seeds changed")
    else:
        atomic_npz(path, dataset_index=index, xy=xy, seed=seeds)
    return xy, seeds


def validate_shard(path: Path, task: int) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as stored:
        arrays = {name: stored[name] for name in stored.files}
    required = {
        "states": (COMMANDS, COMMAND_STEPS + 1, STATE_DIM),
        "commands": (COMMANDS, 2),
        "task_id": (COMMANDS,),
        "episode_id": (COMMANDS,),
        "command_index": (COMMANDS,),
        "reset_seed": (COMMANDS,),
    }
    if set(arrays) != set(required):
        raise RuntimeError(f"R23 bootstrap shard keys changed in {path}")
    for name, shape in required.items():
        if arrays[name].shape != shape or not np.isfinite(arrays[name]).all():
            raise RuntimeError(f"invalid R23 bootstrap {name} in {path}")
    if not np.all(arrays["task_id"] == int(task)):
        raise RuntimeError(f"R23 task id changed in {path}")
    index = np.arange(COMMANDS)
    if not np.array_equal(arrays["episode_id"], index // COMMANDS_PER_EPISODE):
        raise RuntimeError(f"R23 episode ids changed in {path}")
    if not np.array_equal(arrays["command_index"], index % COMMANDS_PER_EPISODE):
        raise RuntimeError(f"R23 command indices changed in {path}")
    for row in range(1, COMMANDS):
        if arrays["command_index"][row] != 0 and not np.array_equal(
            arrays["states"][row, 0], arrays["states"][row - 1, -1]
        ):
            raise RuntimeError(f"R23 command chain broke in {path}")
    return arrays


def collect(args: argparse.Namespace) -> dict:
    started = time.time()
    protocol, freeze, _dataset_audit = load_contract(args)
    reset_xy, reset_seed = reset_bank(args)
    shard_dir = args.output / "collection/bootstrap"
    shard_dir.mkdir(parents=True, exist_ok=True)

    # The bootstrap command law is uniform over the exact coordinates already
    # observed. Seed it with every frozen reset coordinate before collection.
    pool = [row.copy() for row in reset_xy.reshape(-1, 2)]
    completed = 0
    while completed < TASKS and (shard_dir / f"part_{completed:05d}.npz").is_file():
        shard = validate_shard(shard_dir / f"part_{completed:05d}.npz", completed)
        pool.extend(row.copy() for row in shard["states"][:, -1, :2])
        completed += 1
    if len(list(shard_dir.glob("part_*.npz"))) != completed:
        raise RuntimeError("R23 bootstrap shards are not contiguous")

    executor = OfficialCRLExecutor(
        Path(freeze["executor_record"])
        if Path(freeze["executor_record"]).is_absolute()
        else ROOT / freeze["executor_record"],
        args.train_dataset,
        freeze["checkpoint_sha256"],
        seed=stream_seed(7_500_000, args.preparation_seed),
    )
    env = RewardFreeLargeEnv()
    try:
        for task in range(completed, TASKS):
            rng = np.random.default_rng(task_seed(task, args.preparation_seed))
            executor.reset_seed(task_seed(task, args.preparation_seed))
            trajectories, commands, seeds = [], [], []
            state = None
            for row in range(COMMANDS):
                episode, command_index = divmod(row, COMMANDS_PER_EPISODE)
                if command_index == 0:
                    state = env.reset_xy(
                        reset_xy[task, episode], int(reset_seed[task, episode])
                    )
                command = np.asarray(pool[int(rng.integers(len(pool)))], np.float32)
                trajectory = env.execute(executor, state, command)
                trajectories.append(trajectory)
                commands.append(command)
                seeds.append(reset_seed[task, episode])
                state = trajectory[-1]
                pool.append(state[:2].copy())
            path = shard_dir / f"part_{task:05d}.npz"
            atomic_npz(
                path,
                states=np.asarray(trajectories, np.float32),
                commands=np.asarray(commands, np.float32),
                task_id=np.full(COMMANDS, task, np.int16),
                episode_id=np.arange(COMMANDS, dtype=np.int16)
                // COMMANDS_PER_EPISODE,
                command_index=np.arange(COMMANDS, dtype=np.int16)
                % COMMANDS_PER_EPISODE,
                reset_seed=np.asarray(seeds, np.int64),
            )
            validate_shard(path, task)
            print(f"ogbench_r23 bootstrap task={task + 1}/{TASKS}", flush=True)
    finally:
        env.close()

    parts = []
    for task in range(TASKS):
        path = shard_dir / f"part_{task:05d}.npz"
        validate_shard(path, task)
        parts.append({"file": path.name, "commands": COMMANDS, "sha256": sha256(path)})
    report = {
        "schema_version": 1,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256(args.protocol),
        "method_revision": protocol["method_revision"],
        "claim_level": protocol["claim_level"],
        "declared_deviations": protocol["declared_deviations"],
        "oracle_inputs": [],
        "phase": "bootstrap",
        "preparation_seed": int(args.preparation_seed),
        "tasks": TASKS,
        "commands_per_task": COMMANDS,
        "commands": TASKS * COMMANDS,
        "fixed_command_duration": COMMAND_STEPS,
        "commands_per_physical_episode": COMMANDS_PER_EPISODE,
        "executor_checkpoint_sha256": freeze["checkpoint_sha256"],
        "parts": parts,
        "native_task_rows_accessed": False,
        "native_task_goals_accessed": False,
        "task_reward_used": False,
        "hidden_goals_used": False,
        "environment_reward_consumed": False,
        "native_evaluation_panel_accessed": False,
        "wall_clock_seconds_this_invocation": time.time() - started,
    }
    report = write_or_resume_manifest(shard_dir / "manifest.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--executor-freeze", type=Path, default=EXECUTOR_FREEZE)
    parser.add_argument("--dataset-audit", type=Path, required=True)
    parser.add_argument("--train-dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preparation-seed", type=int, default=0)
    collect(parser.parse_args())


if __name__ == "__main__":
    main()
