#!/usr/bin/env python3
"""Exact execution-only parallel adapter for FetchPush R37 seeds 1 and 2."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from . import point1_transfer as transfer
from . import rl_zoo_tqc_transfer_multiseed_r37 as r37
from . import rl_zoo_tqc_transfer_r33_parallel as parallel
from projects.tfsn_consequence_value_iteration.pointmaze.fields import (
    SuppliedGoalField,
    TaskFields,
)


SEED_ENVIRONMENT_VARIABLE = "TFSN_FETCH_R37_PREPARATION_SEED"
_BASE_R33_CONFIGURE = parallel.r33.configure
_BASE_READ_SUPPLEMENT = parallel._read_supplement
_BASE_EXECUTION_ROOT = parallel._execution_root
_BASE_BOOTSTRAP_WORKER_INIT = parallel._bootstrap_worker_init
_BASE_ALIGNMENT_WORKER_INIT = parallel._alignment_worker_init


def _environment_seed() -> int:
    raw = os.environ.get(SEED_ENVIRONMENT_VARIABLE)
    if raw is None:
        raise RuntimeError("R37 worker has no preparation-seed contract")
    seed = int(raw)
    if seed not in (1, 2):
        raise RuntimeError(f"invalid R37 worker preparation seed: {seed}")
    return seed


def _supplement_view() -> dict:
    value = r37.protocol()
    execution = value["parallel_execution"]
    return {
        "base_protocol_id": value["protocol_id"],
        "base_protocol_sha256": r37.r33.sha256(r37.PROTOCOL_PATH),
        "implementation_sha256": value["implementation"][
            "parallel_adapter_sha256"
        ],
        "executor_checkpoint_sha256": value["executor_checkpoint_sha256"],
        "bootstrap_parallel_unit": execution["bootstrap_parallel_unit"],
        "alignment_parallel_unit": execution["alignment_parallel_unit"],
        "exact_replay_preflight_required": execution[
            "exact_replay_preflight_required"
        ],
    }


def _execution_root() -> Path:
    return transfer.paths("full")["root"] / "parallel_execution_r37"


def _configure_worker() -> int:
    seed = _environment_seed()
    r37.configure(seed)
    _install_adapter_functions()
    return seed


def _bootstrap_worker_init() -> None:
    _configure_worker()
    transfer.torch.set_num_threads(1)
    parallel._BOOTSTRAP_ENV = transfer.make_env(
        transfer.TASK, int(transfer.PROTOCOL["episode_primitive_steps"])
    )
    parallel._BOOTSTRAP_EXECUTOR = transfer.executor_instance()


def _alignment_worker_init(phase: str, device: str) -> None:
    _configure_worker()
    transfer.torch.set_num_threads(1)
    parallel._ALIGN_PHASE = str(phase)
    parallel._ALIGN_PLANNER = transfer.load_runtime("full", "draft", device)
    parallel._ALIGN_ENV = transfer.make_env(
        transfer.TASK, int(transfer.PROTOCOL["episode_primitive_steps"])
    )
    parallel._ALIGN_EXECUTOR = transfer.executor_instance()
    parallel._ALIGN_SUPPORT = np.unique(
        parallel._ALIGN_PLANNER.graph.nodes[:, :2], axis=0
    )


def _install_adapter_functions() -> None:
    # The R33 collector is immutable and hash-bound.  Redirect only its
    # configuration and worker initializers to the selected R37 seed view.
    parallel.r33.configure = lambda: r37.configure(_environment_seed())
    parallel._read_supplement = _supplement_view
    parallel._execution_root = _execution_root
    parallel._bootstrap_worker_init = _bootstrap_worker_init
    parallel._alignment_worker_init = _alignment_worker_init


def install(preparation_seed: int) -> None:
    seed = int(preparation_seed)
    r37.seed_contract(seed)
    os.environ[SEED_ENVIRONMENT_VARIABLE] = str(seed)
    r37.configure(seed)
    _install_adapter_functions()


def restore_r33_process_state() -> None:
    """Undo adapter monkeypatches for test suites sharing this interpreter."""

    parallel.r33.configure = _BASE_R33_CONFIGURE
    parallel._read_supplement = _BASE_READ_SUPPLEMENT
    parallel._execution_root = _BASE_EXECUTION_ROOT
    parallel._bootstrap_worker_init = _BASE_BOOTSTRAP_WORKER_INIT
    parallel._alignment_worker_init = _BASE_ALIGNMENT_WORKER_INIT
    r37.restore_seed0_stream_implementations()
    _BASE_R33_CONFIGURE()


def _serial_bootstrap_anchor(preparation_seed: int) -> dict:
    """Write task 0 with the exact serial algorithm before parallel replay."""

    install(preparation_seed)
    value = r37.protocol()
    bootstrap_tasks, _alignment_tasks, commands = transfer.dimensions("full")
    if bootstrap_tasks != int(value["bootstrap_tasks"]):
        raise RuntimeError("R37 bootstrap dimension changed")
    output = transfer.paths("full")["bootstrap"]
    output.mkdir(parents=True, exist_ok=True)
    path = output / "task_0000.npz"
    if path.is_file():
        parallel._load_shard(path, commands)
        return {
            "preparation_seed": int(preparation_seed),
            "task": 0,
            "commands": commands,
            "environment_steps": commands * 100,
            "primary_preparation_interactions": True,
            "reused_existing_atomic_shard": True,
            "path": str(path.resolve()),
            "sha256": transfer.sha256(path),
        }

    pool = parallel._initial_pool(bootstrap_tasks, commands).tolist()
    env = transfer.make_env(
        transfer.TASK, int(transfer.PROTOCOL["episode_primitive_steps"])
    )
    executor = transfer.executor_instance()
    horizon = int(transfer.PROTOCOL["derived_command_horizon"])
    rng = np.random.default_rng(transfer._task_seed("bootstrap", 0, 0))
    starts, targets, endpoints, primitives, episodes = [], [], [], [], []
    started = time.time()
    try:
        observation = None
        for row in range(commands):
            episode, index = divmod(row, horizon)
            if index == 0:
                observation = transfer._reset(
                    env, transfer._task_seed("bootstrap", 0, episode)
                )
            state, _xy, _view = transfer.state_from_observation(observation)
            command = np.asarray(pool[int(rng.integers(len(pool)))], np.float32)
            primitive, _path_xy, _rewards = transfer._execute(
                env, executor, command
            )
            observation = env.unwrapped._get_obs()
            endpoint = primitive[-1].astype(np.float32)
            pool.append(endpoint[:2].tolist())
            starts.append(state)
            targets.append(command)
            endpoints.append(endpoint)
            primitives.append(primitive)
            episodes.append(episode)
    finally:
        env.close()
    transfer.atomic_npz(
        path,
        start=np.asarray(starts, np.float32),
        command=np.asarray(targets, np.float32),
        endpoint=np.asarray(endpoints, np.float32),
        primitive=np.asarray(primitives, np.float32),
        episode=np.asarray(episodes, np.int32),
    )
    report = {
        **transfer.common_report("full", "bootstrap_serial_parallel_anchor"),
        "task": 0,
        "commands": commands,
        "environment_steps": commands * 100,
        "primary_preparation_interactions": True,
        "reused_existing_atomic_shard": False,
        "path": str(path.resolve()),
        "sha256": transfer.sha256(path),
        "wall_clock_seconds": time.time() - started,
    }
    transfer.atomic_json(_execution_root() / "serial_anchor.json", report)
    return report


def audit(preparation_seed: int) -> dict:
    seed = int(preparation_seed)
    install(seed)
    base = parallel.audit()
    report = {
        **base,
        "protocol_id": f"{r37.protocol()['protocol_id']}_seed{seed}",
        "preparation_seed": seed,
        "result_root": str(transfer.paths("full")["root"].resolve()),
        "seed0_artifacts_reused": False,
        "serial_anchor_commands_primary_preparation": 75,
        "exact_replay_validation_environment_steps_development_only": 800,
        "evaluation_authorized": False,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def prepare(
    preparation_seed: int,
    bootstrap_workers: int,
    alignment_workers: int,
    device: str,
) -> dict:
    seed = int(preparation_seed)
    install(seed)
    audit(seed)
    anchor = _serial_bootstrap_anchor(seed)
    result = parallel.prepare_parallel(
        int(bootstrap_workers), int(alignment_workers), str(device)
    )
    summary = r37.status(seed, emit=False)
    if not summary["ready_for_future_evaluation_protocol"]:
        raise RuntimeError(f"R37 preparation seed {seed} did not complete")
    report = {
        "schema_version": 1,
        "protocol_id": f"{r37.protocol()['protocol_id']}_seed{seed}",
        "preparation_seed": seed,
        "serial_anchor": anchor,
        "parallel_preparation": result,
        "status": summary,
        "ready_for_future_evaluation_protocol": True,
        "evaluation_authorized_by_R37": False,
    }
    transfer.atomic_json(
        transfer.paths("full")["root"] / "r37_preparation_summary.json",
        report,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("audit", "status", "prepare"))
    parser.add_argument("--preparation-seed", type=int, choices=(1, 2), required=True)
    parser.add_argument(
        "--bootstrap-workers",
        type=int,
        default=min(16, max(1, os.cpu_count() or 1)),
    )
    parser.add_argument("--alignment-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.bootstrap_workers < 1 or args.alignment_workers < 1:
        parser.error("worker counts must be positive")
    if args.command == "audit":
        audit(args.preparation_seed)
    elif args.command == "status":
        r37.status(args.preparation_seed)
    else:
        prepare(
            args.preparation_seed,
            args.bootstrap_workers,
            args.alignment_workers,
            args.device,
        )


if __name__ == "__main__":
    main()
