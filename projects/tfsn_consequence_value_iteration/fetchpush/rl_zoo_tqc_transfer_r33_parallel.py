#!/usr/bin/env python3
"""Execution-only parallel continuation of the frozen FetchPush R33 rebuild.

This module does not change the R33 method or its artifacts.  It preserves the
serial bootstrap target pool exactly by precomputing the original target-index
stream and scheduling an episode only after every endpoint on which it depends
exists.  Alignment is parallelized only at the whole-task boundary because the
planner and task fields intentionally carry memory between episodes in a task.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import point1_transfer as transfer
from . import rl_zoo_tqc_transfer_r33 as r33
from projects.tfsn_consequence_value_iteration.pointmaze.fields import (
    SuppliedGoalField,
    TaskFields,
)


HERE = Path(__file__).resolve().parent
SUPPLEMENT_PATH = HERE / "R33_PARALLEL_EXECUTION_SUPPLEMENT.json"


def _read_supplement() -> dict:
    value = json.loads(SUPPLEMENT_PATH.read_text())
    base = r33.transfer_protocol()
    checks = {
        "base_protocol": transfer.sha256(r33.TRANSFER_PROTOCOL_PATH)
        == value["base_protocol_sha256"],
        "base_entry_point": transfer.sha256(Path(r33.__file__))
        == value["base_entry_point_sha256"],
        "shared_runner": transfer.sha256(Path(transfer.__file__))
        == value["shared_transfer_runner_sha256"],
        "implementation": transfer.sha256(Path(__file__))
        == value["implementation_sha256"],
        "same_protocol": value["base_protocol_id"] == base["protocol_id"],
        "same_result": value["result_variant"] == base["result_variant"],
        "same_checkpoint": value["executor_checkpoint_sha256"]
        == base["bound_executor"]["checkpoint_sha256"],
        "cpu_executor": value["executor_inference_device"] == "cpu",
        "no_batching": value["executor_inference_batching"] is False,
        "exact_replay_required": value["exact_replay_preflight_required"] is True,
        "bootstrap_unit": value["bootstrap_parallel_unit"]
        == "physical_episode_with_serial_pool_dependency_barriers",
        "alignment_unit": value["alignment_parallel_unit"] == "whole_task",
        "method_unchanged": value["method_or_protocol_change"] is False,
        "extra_steps_separate": value[
            "parity_check_environment_steps_are_primary_preparation"
        ]
        is False,
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R33 parallel execution supplement changed: {failed}")
    return value


def _execution_root() -> Path:
    return transfer.paths("full")["root"] / "parallel_execution_r33"


def _atomic_json(path: Path, value: dict) -> None:
    transfer.atomic_json(path, value)


def _array_digest(value: dict, keys: tuple[str, ...]) -> str:
    digest = hashlib.sha256()
    for key in keys:
        array = np.ascontiguousarray(value[key])
        digest.update(key.encode())
        digest.update(str(array.dtype).encode())
        digest.update(np.asarray(array.shape, np.int64).tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _task_path(directory: Path, task: int) -> Path:
    return directory / f"task_{int(task):04d}.npz"


def _load_shard(path: Path, commands: int) -> dict:
    with np.load(path, allow_pickle=False) as stored:
        value = {
            key: stored[key].copy()
            for key in ("start", "command", "endpoint", "primitive", "episode")
        }
    if value["command"].shape[0] != commands:
        raise RuntimeError(f"wrong row count in {path}")
    if tuple(value["primitive"].shape[:2]) != (commands, 100):
        raise RuntimeError(f"wrong primitive shape in {path}")
    return value


def _present_tasks(directory: Path, expected: int, commands: int) -> list[int]:
    present = []
    for task in range(expected):
        path = _task_path(directory, task)
        if path.is_file():
            _load_shard(path, commands)
            present.append(task)
    return present


def _contiguous_task_prefix(directory: Path, expected: int, commands: int) -> int:
    present = _present_tasks(directory, expected, commands)
    prefix = 0
    while prefix in present:
        prefix += 1
    if present != list(range(prefix)):
        raise RuntimeError(
            f"{directory} has non-contiguous shards; refusing ambiguous pool order"
        )
    return prefix


def _initial_pool(bootstrap_tasks: int, commands: int) -> np.ndarray:
    cache = _execution_root() / "bootstrap_initial_reset_pool.npz"
    episodes = int(np.ceil(commands / int(transfer.PROTOCOL["derived_command_horizon"])))
    expected = bootstrap_tasks * episodes
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as stored:
            coordinates = stored["coordinates"].astype(np.float32)
        if coordinates.shape != (expected, 2):
            raise RuntimeError("cached R33 bootstrap reset pool has the wrong shape")
        return coordinates
    coordinates = transfer._bootstrap_reset_coordinates(
        bootstrap_tasks, commands
    ).astype(np.float32)
    if coordinates.shape != (expected, 2):
        raise RuntimeError("R33 bootstrap reset pool has the wrong shape")
    transfer.atomic_npz(cache, coordinates=coordinates)
    return coordinates


def bootstrap_source_indices(
    bootstrap_tasks: int, commands: int, initial_pool_size: int
) -> np.ndarray:
    """Reproduce every serial ``rng.integers(len(pool))`` call exactly."""

    source = np.empty(bootstrap_tasks * commands, np.int64)
    for task in range(bootstrap_tasks):
        rng = np.random.default_rng(transfer._task_seed("bootstrap", task, 0))
        for row in range(commands):
            global_row = task * commands + row
            source[global_row] = int(
                rng.integers(initial_pool_size + global_row)
            )
    return source


@dataclass(frozen=True)
class BootstrapEpisode:
    task: int
    episode: int
    global_rows: tuple[int, ...]
    source_indices: tuple[int, ...]


def bootstrap_episodes(
    bootstrap_tasks: int, commands: int, initial_pool_size: int
) -> list[BootstrapEpisode]:
    source = bootstrap_source_indices(
        bootstrap_tasks, commands, initial_pool_size
    )
    horizon = int(transfer.PROTOCOL["derived_command_horizon"])
    result = []
    for task in range(bootstrap_tasks):
        for local_begin in range(0, commands, horizon):
            rows = tuple(
                task * commands + row
                for row in range(local_begin, min(local_begin + horizon, commands))
            )
            result.append(BootstrapEpisode(
                task=task,
                episode=local_begin // horizon,
                global_rows=rows,
                source_indices=tuple(int(source[row]) for row in rows),
            ))
    return result


_BOOTSTRAP_ENV = None
_BOOTSTRAP_EXECUTOR = None


def _bootstrap_worker_init() -> None:
    global _BOOTSTRAP_ENV, _BOOTSTRAP_EXECUTOR
    r33.configure()
    # One small batch-one policy per process.  Prevent each process from
    # creating its own full-core BLAS pool; the exact-replay gate below makes
    # this operational setting fail closed if it changes a single float.
    transfer.torch.set_num_threads(1)
    _BOOTSTRAP_ENV = transfer.make_env(
        transfer.TASK, int(transfer.PROTOCOL["episode_primitive_steps"])
    )
    _BOOTSTRAP_EXECUTOR = transfer.executor_instance()


def _run_bootstrap_episode(payload: dict) -> dict:
    if _BOOTSTRAP_ENV is None or _BOOTSTRAP_EXECUTOR is None:
        raise RuntimeError("bootstrap worker was not initialized")
    task = int(payload["task"])
    episode = int(payload["episode"])
    rows = tuple(int(row) for row in payload["global_rows"])
    sources = tuple(int(source) for source in payload["source_indices"])
    external_commands = payload["external_commands"]
    observation = transfer._reset(
        _BOOTSTRAP_ENV,
        transfer._task_seed("bootstrap", task, episode),
    )
    starts, commands, endpoints, primitives = [], [], [], []
    first_endpoint = None
    for local, _global_row in enumerate(rows):
        state, _xy, _view = transfer.state_from_observation(observation)
        command = external_commands[local]
        if command is None:
            if local != 1 or first_endpoint is None:
                raise RuntimeError("invalid internal bootstrap dependency")
            command = first_endpoint[:2]
        command = np.asarray(command, np.float32)
        primitive, _path_xy, _rewards = transfer._execute(
            _BOOTSTRAP_ENV, _BOOTSTRAP_EXECUTOR, command
        )
        observation = _BOOTSTRAP_ENV.unwrapped._get_obs()
        endpoint = primitive[-1].astype(np.float32)
        if local == 0:
            first_endpoint = endpoint
        starts.append(state); commands.append(command)
        endpoints.append(endpoint); primitives.append(primitive)
    return {
        "task": task,
        "episode_index": episode,
        "global_row": np.asarray(rows, np.int64),
        "source_index": np.asarray(sources, np.int64),
        "start": np.asarray(starts, np.float32),
        "command": np.asarray(commands, np.float32),
        "endpoint": np.asarray(endpoints, np.float32),
        "primitive": np.asarray(primitives, np.float32),
        "episode": np.full(len(rows), episode, np.int32),
    }


def _stage_path(spec: BootstrapEpisode) -> Path:
    return (
        _execution_root()
        / "bootstrap_episode_staging"
        / f"task_{spec.task:04d}_episode_{spec.episode:04d}.npz"
    )


def _write_stage(spec: BootstrapEpisode, result: dict, implementation: str) -> None:
    transfer.atomic_npz(
        _stage_path(spec),
        implementation_sha256=np.asarray(implementation),
        global_row=result["global_row"],
        source_index=result["source_index"],
        start=result["start"],
        command=result["command"],
        endpoint=result["endpoint"],
        primitive=result["primitive"],
        episode=result["episode"],
    )


def _load_stage(spec: BootstrapEpisode, implementation: str) -> dict | None:
    path = _stage_path(spec)
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as stored:
        if str(stored["implementation_sha256"].item()) != implementation:
            raise RuntimeError(f"stale parallel staging artifact: {path}")
        result = {
            key: stored[key].copy()
            for key in (
                "global_row", "source_index", "start", "command", "endpoint",
                "primitive", "episode",
            )
        }
    if tuple(result["global_row"].tolist()) != spec.global_rows:
        raise RuntimeError(f"wrong row identity in {path}")
    if tuple(result["source_index"].tolist()) != spec.source_indices:
        raise RuntimeError(f"wrong dependency identity in {path}")
    return result


def _assemble_bootstrap_task(
    task: int,
    commands: int,
    by_episode: dict[tuple[int, int], dict],
    output: Path,
) -> None:
    path = _task_path(output, task)
    if path.is_file():
        return
    horizon = int(transfer.PROTOCOL["derived_command_horizon"])
    count = int(np.ceil(commands / horizon))
    rows = [by_episode[(task, episode)] for episode in range(count)]
    assembled = {
        key: np.concatenate([row[key] for row in rows], axis=0)
        for key in ("start", "command", "endpoint", "primitive", "episode")
    }
    if assembled["command"].shape[0] != commands:
        raise RuntimeError("parallel bootstrap task assembly changed row count")
    transfer.atomic_npz(path, **assembled)
    print(f"fetch bootstrap {task + 1}/{int(transfer.PROTOCOL['bootstrap_tasks_full'])} rows={commands}", flush=True)


def _bootstrap_parity_samples(
    present: list[int], commands: int, count: int
) -> list[tuple[int, int]]:
    if not present:
        raise RuntimeError("exact replay needs at least one completed bootstrap shard")
    horizon = int(transfer.PROTOCOL["derived_command_horizon"])
    episodes = int(np.ceil(commands / horizon))
    population = len(present) * episodes
    selected = np.unique(np.linspace(0, population - 1, min(count, population), dtype=int))
    return [
        (present[int(index // episodes)], int(index % episodes))
        for index in selected
    ]


def verify_bootstrap_exact_replay(workers: int, sample_count: int = 4) -> dict:
    supplement = _read_supplement()
    r33.configure()
    bootstrap_tasks, _alignment_tasks, commands = transfer.dimensions("full")
    output = transfer.paths("full")["bootstrap"]
    present = _present_tasks(output, bootstrap_tasks, commands)
    report_path = _execution_root() / "bootstrap_exact_replay_preflight.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text())
        if (
            report.get("passed") is True
            and report.get("implementation_sha256")
            == supplement["implementation_sha256"]
            and set(report.get("completed_tasks_at_check", [])).issubset(present)
        ):
            return report

    samples = _bootstrap_parity_samples(present, commands, sample_count)
    horizon = int(transfer.PROTOCOL["derived_command_horizon"])
    payloads, expected = [], []
    for task, episode in samples:
        shard = _load_shard(_task_path(output, task), commands)
        begin = episode * horizon
        end = min(begin + horizon, commands)
        rows = tuple(task * commands + row for row in range(begin, end))
        payloads.append({
            "task": task,
            "episode": episode,
            "global_rows": rows,
            "source_indices": tuple(-1 for _ in rows),
            "external_commands": [
                shard["command"][row].astype(np.float32) for row in range(begin, end)
            ],
        })
        expected.append({key: shard[key][begin:end] for key in (
            "start", "command", "endpoint", "primitive", "episode"
        )})

    context = mp.get_context("spawn")
    observed = []
    with ProcessPoolExecutor(
        max_workers=min(max(1, workers), len(payloads)),
        mp_context=context,
        initializer=_bootstrap_worker_init,
    ) as pool:
        futures = [pool.submit(_run_bootstrap_episode, payload) for payload in payloads]
        observed = [future.result() for future in futures]

    keys = ("start", "command", "endpoint", "primitive", "episode")
    rows = []
    passed = True
    for sample, wanted, got in zip(samples, expected, observed):
        exact = {key: bool(np.array_equal(wanted[key], got[key])) for key in keys}
        sample_passed = all(exact.values())
        passed &= sample_passed
        rows.append({
            "task": sample[0],
            "episode": sample[1],
            "exact": exact,
            "passed": sample_passed,
            "stored_sha256": _array_digest(wanted, keys),
            "replayed_sha256": _array_digest(got, keys),
        })
    steps = int(sum(len(value["command"]) * 100 for value in expected))
    report = {
        "schema_version": 1,
        "base_protocol_id": supplement["base_protocol_id"],
        "implementation_sha256": supplement["implementation_sha256"],
        "passed": bool(passed),
        "comparison": "bitwise_np_array_equal",
        "samples": rows,
        "completed_tasks_at_check": present,
        "validation_environment_steps_development_only": steps,
        "validation_environment_steps_are_primary_preparation": False,
        "hidden_goals_accessed": False,
        "task_reward_used": False,
    }
    _atomic_json(report_path, report)
    if not passed:
        raise RuntimeError("parallel bootstrap exact-replay preflight failed")
    return report


def collect_bootstrap_parallel(workers: int) -> dict:
    supplement = _read_supplement()
    r33.configure()
    bootstrap_tasks, _alignment_tasks, commands = transfer.dimensions("full")
    output = transfer.paths("full")["bootstrap"]
    output.mkdir(parents=True, exist_ok=True)
    present = _present_tasks(output, bootstrap_tasks, commands)
    preflight = verify_bootstrap_exact_replay(workers)
    initial = _initial_pool(bootstrap_tasks, commands)
    initial_count = len(initial)
    specs = bootstrap_episodes(bootstrap_tasks, commands, initial_count)
    spec_by_key = {(spec.task, spec.episode): spec for spec in specs}
    implementation = supplement["implementation_sha256"]

    endpoints: dict[int, np.ndarray] = {}
    by_episode: dict[tuple[int, int], dict] = {}
    for task in present:
        shard = _load_shard(_task_path(output, task), commands)
        for local, endpoint in enumerate(shard["endpoint"]):
            endpoints[task * commands + local] = endpoint.astype(np.float32)

    pending_specs = []
    for spec in specs:
        if spec.task in present:
            continue
        staged = _load_stage(spec, implementation)
        if staged is None:
            pending_specs.append(spec)
            continue
        by_episode[(spec.task, spec.episode)] = staged
        for row, endpoint in zip(spec.global_rows, staged["endpoint"]):
            endpoints[row] = endpoint.astype(np.float32)

    horizon = int(transfer.PROTOCOL["derived_command_horizon"])
    for task in range(bootstrap_tasks):
        if task in present:
            continue
        count = int(np.ceil(commands / horizon))
        if all((task, episode) in by_episode for episode in range(count)):
            _assemble_bootstrap_task(task, commands, by_episode, output)

    pending_keys = {(spec.task, spec.episode) for spec in pending_specs}
    unresolved: dict[tuple[int, int], int] = {}
    dependents: dict[int, list[tuple[int, int]]] = defaultdict(list)
    ready: deque[tuple[int, int]] = deque()
    for spec in pending_specs:
        internal = set(spec.global_rows)
        dependencies = set()
        for source in spec.source_indices:
            if source < initial_count:
                continue
            row = source - initial_count
            if row not in internal and row not in endpoints:
                dependencies.add(row)
        key = (spec.task, spec.episode)
        unresolved[key] = len(dependencies)
        if dependencies:
            for row in dependencies:
                dependents[row].append(key)
        else:
            ready.append(key)

    def payload(spec: BootstrapEpisode) -> dict:
        commands_xy = []
        for local, source in enumerate(spec.source_indices):
            if source < initial_count:
                commands_xy.append(initial[source].astype(np.float32))
                continue
            row = source - initial_count
            if row in endpoints:
                commands_xy.append(endpoints[row][:2].astype(np.float32))
            elif local == 1 and row == spec.global_rows[0]:
                commands_xy.append(None)
            else:
                raise RuntimeError("scheduler released an unresolved bootstrap episode")
        return {
            "task": spec.task,
            "episode": spec.episode,
            "global_rows": spec.global_rows,
            "source_indices": spec.source_indices,
            "external_commands": commands_xy,
        }

    started = time.time()
    running = {}
    context = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=max(1, int(workers)),
        mp_context=context,
        initializer=_bootstrap_worker_init,
    ) as pool:
        while pending_keys or running:
            while ready and len(running) < max(1, int(workers)):
                key = ready.popleft()
                if key not in pending_keys:
                    continue
                spec = spec_by_key[key]
                future = pool.submit(_run_bootstrap_episode, payload(spec))
                running[future] = key
            if not running:
                blocked = sorted(pending_keys)[:8]
                raise RuntimeError(f"bootstrap dependency scheduler deadlocked: {blocked}")
            done, _not_done = wait(tuple(running), return_when=FIRST_COMPLETED)
            for future in done:
                key = running.pop(future)
                spec = spec_by_key[key]
                result = future.result()
                if tuple(result["global_row"].tolist()) != spec.global_rows:
                    raise RuntimeError("bootstrap worker returned the wrong episode")
                _write_stage(spec, result, implementation)
                by_episode[key] = result
                pending_keys.remove(key)
                for row, endpoint in zip(spec.global_rows, result["endpoint"]):
                    endpoints[row] = endpoint.astype(np.float32)
                    for dependent in dependents.get(row, []):
                        unresolved[dependent] -= 1
                        if unresolved[dependent] == 0:
                            ready.append(dependent)
                episode_count = int(np.ceil(commands / horizon))
                if all(
                    (spec.task, episode) in by_episode
                    for episode in range(episode_count)
                ):
                    _assemble_bootstrap_task(
                        spec.task, commands, by_episode, output
                    )

    final_tasks = _present_tasks(output, bootstrap_tasks, commands)
    if len(final_tasks) != bootstrap_tasks:
        raise RuntimeError("parallel bootstrap did not produce every frozen shard")
    report = {
        **transfer.common_report("full", "bootstrap_parallel_execution"),
        "base_protocol_id": supplement["base_protocol_id"],
        "parallel_execution_supplement": str(SUPPLEMENT_PATH.resolve()),
        "parallel_execution_supplement_sha256": transfer.sha256(SUPPLEMENT_PATH),
        "execution_only_change": True,
        "tasks": bootstrap_tasks,
        "commands_per_task": commands,
        "rows": bootstrap_tasks * commands,
        "workers": int(workers),
        "resumed_completed_tasks": len(present),
        "exact_replay_preflight": preflight,
        "wall_clock_seconds_this_invocation": time.time() - started,
    }
    _atomic_json(_execution_root() / "bootstrap_parallel_summary.json", report)
    return report


_ALIGN_ENV = None
_ALIGN_EXECUTOR = None
_ALIGN_PLANNER = None
_ALIGN_PHASE = None
_ALIGN_SUPPORT = None


def _alignment_worker_init(phase: str, device: str) -> None:
    global _ALIGN_ENV, _ALIGN_EXECUTOR, _ALIGN_PLANNER, _ALIGN_PHASE, _ALIGN_SUPPORT
    r33.configure()
    transfer.torch.set_num_threads(1)
    _ALIGN_PHASE = str(phase)
    _ALIGN_PLANNER = transfer.load_runtime("full", "draft", device)
    _ALIGN_ENV = transfer.make_env(
        transfer.TASK, int(transfer.PROTOCOL["episode_primitive_steps"])
    )
    _ALIGN_EXECUTOR = transfer.executor_instance()
    _ALIGN_SUPPORT = np.unique(_ALIGN_PLANNER.graph.nodes[:, :2], axis=0)


def _run_alignment_task(task: int, command_limit: int | None = None) -> dict:
    if any(value is None for value in (
        _ALIGN_ENV, _ALIGN_EXECUTOR, _ALIGN_PLANNER, _ALIGN_PHASE, _ALIGN_SUPPORT
    )):
        raise RuntimeError("alignment worker was not initialized")
    task = int(task)
    phase = str(_ALIGN_PHASE)
    _bootstrap_tasks, _tasks, commands = transfer.dimensions("full")
    if command_limit is not None:
        commands = min(commands, int(command_limit))
    horizon = int(transfer.PROTOCOL["derived_command_horizon"])
    _ALIGN_PLANNER.reset_task_memory()
    rng = np.random.default_rng(transfer._task_seed(phase, task, 0))
    fields = (
        TaskFields(_ALIGN_PLANNER.sigma, 2)
        if phase == "acquisition"
        else SuppliedGoalField(
            _ALIGN_PLANNER.sigma,
            _ALIGN_SUPPORT[int(rng.integers(len(_ALIGN_SUPPORT)))],
        )
    )
    starts, targets, endpoints, primitives, episodes = [], [], [], [], []
    observation = None
    for row in range(commands):
        episode, index = divmod(row, horizon)
        if index == 0:
            observation = transfer._reset(
                _ALIGN_ENV, transfer._task_seed(phase, task, episode)
            )
            _ALIGN_PLANNER.begin_episode()
        state, _xy, _view = transfer.state_from_observation(observation)
        command, _diagnostic = _ALIGN_PLANNER.choose(state, index, fields)
        primitive, path_xy, rewards = transfer._execute(
            _ALIGN_ENV, _ALIGN_EXECUTOR, command
        )
        observation = _ALIGN_ENV.unwrapped._get_obs()
        endpoint = primitive[-1]
        _ALIGN_PLANNER.observe_transition(state, command, endpoint)
        if phase == "acquisition":
            zero = np.zeros_like(rewards)
            fields.extend(path_xy, zero)
            _ALIGN_PLANNER.observe_passage(path_xy, zero)
        starts.append(state); targets.append(command)
        endpoints.append(endpoint); primitives.append(primitive)
        episodes.append(episode)
        if index == horizon - 1:
            _ALIGN_PLANNER.end_episode(False, endpoint[:2])
    return {
        "task": task,
        "start": np.asarray(starts, np.float32),
        "command": np.asarray(targets, np.float32),
        "endpoint": np.asarray(endpoints, np.float32),
        "primitive": np.asarray(primitives, np.float32),
        "episode": np.asarray(episodes, np.int32),
    }


def _write_alignment_task(directory: Path, result: dict) -> None:
    transfer.atomic_npz(
        _task_path(directory, int(result["task"])),
        **{key: result[key] for key in (
            "start", "command", "endpoint", "primitive", "episode"
        )},
    )


def _alignment_exact_prefix(
    pool: ProcessPoolExecutor,
    phase: str,
    directory: Path,
    task: int,
    commands: int,
    implementation: str,
) -> dict:
    report_path = _execution_root() / f"alignment_{phase}_exact_replay_preflight.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text())
        if (
            report.get("passed") is True
            and report.get("implementation_sha256") == implementation
        ):
            return report
    stored = _load_shard(_task_path(directory, task), commands)
    limit = 4
    replay = pool.submit(_run_alignment_task, task, limit).result()
    keys = ("start", "command", "endpoint", "primitive", "episode")
    exact = {
        key: bool(np.array_equal(stored[key][:limit], replay[key]))
        for key in keys
    }
    report = {
        "schema_version": 1,
        "phase": phase,
        "task": int(task),
        "commands_replayed": limit,
        "comparison": "bitwise_np_array_equal",
        "exact": exact,
        "passed": all(exact.values()),
        "implementation_sha256": implementation,
        "validation_environment_steps_development_only": limit * 100,
        "validation_environment_steps_are_primary_preparation": False,
        "hidden_goals_accessed": False,
        "task_reward_used": False,
    }
    _atomic_json(report_path, report)
    if not report["passed"]:
        raise RuntimeError(f"parallel {phase} exact-replay preflight failed")
    return report


def collect_alignment_parallel(phase: str, workers: int, device: str) -> dict:
    supplement = _read_supplement()
    r33.configure()
    if phase not in {"acquisition", "return"}:
        raise ValueError("alignment phase must be acquisition or return")
    _bootstrap_tasks, tasks, commands = transfer.dimensions("full")
    directory = transfer.paths("full")[phase]
    directory.mkdir(parents=True, exist_ok=True)
    existing = [task for task in range(tasks) if _task_path(directory, task).is_file()]
    for task in existing:
        _load_shard(_task_path(directory, task), commands)
    missing = [task for task in range(tasks) if task not in existing]
    started = time.time()
    context = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=max(1, int(workers)),
        mp_context=context,
        initializer=_alignment_worker_init,
        initargs=(phase, device),
    ) as pool:
        parity_task = existing[0] if existing else missing.pop(0)
        if not existing:
            first = pool.submit(_run_alignment_task, parity_task).result()
            _write_alignment_task(directory, first)
            print(f"fetch alignment {phase} {parity_task + 1}/{tasks}", flush=True)
        parity = _alignment_exact_prefix(
            pool, phase, directory, parity_task, commands,
            supplement["implementation_sha256"],
        )
        future_to_task = {
            pool.submit(_run_alignment_task, task): task for task in missing
        }
        for future in future_to_task:
            task = future_to_task[future]
            result = future.result()
            if int(result["task"]) != task:
                raise RuntimeError("alignment worker returned the wrong task")
            _write_alignment_task(directory, result)
            print(f"fetch alignment {phase} {task + 1}/{tasks}", flush=True)

    complete = _present_tasks(directory, tasks, commands)
    if len(complete) != tasks:
        raise RuntimeError(f"parallel {phase} did not produce every task")
    report = {
        **transfer.common_report("full", f"alignment_{phase}_parallel_execution"),
        "parallel_execution_supplement": str(SUPPLEMENT_PATH.resolve()),
        "parallel_execution_supplement_sha256": transfer.sha256(SUPPLEMENT_PATH),
        "execution_only_change": True,
        "phase_name": phase,
        "tasks": tasks,
        "commands_per_task": commands,
        "workers": int(workers),
        "device": str(device),
        "resumed_completed_tasks": len(existing),
        "exact_replay_preflight": parity,
        "wall_clock_seconds_this_invocation": time.time() - started,
    }
    _atomic_json(_execution_root() / f"alignment_{phase}_parallel_summary.json", report)
    return report


def _ensure_draft_runtime(device: str) -> None:
    roots = transfer.paths("full")
    if (roots["draft_runtime"] / "runtime.json").is_file():
        return
    transfer.train_model(
        "full", ("bootstrap",), roots["draft_model"], device, "draft"
    )
    transfer.build_runtime(
        "full", ("bootstrap",), roots["draft_model"],
        roots["draft_runtime"], device,
    )


def prepare_parallel(bootstrap_workers: int, alignment_workers: int, device: str) -> dict:
    supplement = _read_supplement()
    r33.configure()
    bootstrap = collect_bootstrap_parallel(bootstrap_workers)
    _ensure_draft_runtime(device)
    acquisition = collect_alignment_parallel(
        "acquisition", alignment_workers, device
    )
    returned = collect_alignment_parallel("return", alignment_workers, device)
    final = transfer.prepare("full", device)
    report = {
        "schema_version": 1,
        "base_protocol_id": supplement["base_protocol_id"],
        "parallel_execution_supplement": str(SUPPLEMENT_PATH.resolve()),
        "parallel_execution_supplement_sha256": transfer.sha256(SUPPLEMENT_PATH),
        "implementation_sha256": supplement["implementation_sha256"],
        "execution_only_change": True,
        "bootstrap_workers": int(bootstrap_workers),
        "alignment_workers": int(alignment_workers),
        "device": str(device),
        "bootstrap": bootstrap,
        "alignment_acquisition": acquisition,
        "alignment_return": returned,
        "preparation_summary": final,
        "ready_for_hidden_goal_evaluation": True,
    }
    _atomic_json(_execution_root() / "parallel_preparation_summary.json", report)
    return report


def audit() -> dict:
    supplement = _read_supplement()
    binding = r33.configure()
    bootstrap_tasks, alignment_tasks, commands = transfer.dimensions("full")
    roots = transfer.paths("full")
    bootstrap_present = _present_tasks(
        roots["bootstrap"], bootstrap_tasks, commands
    )
    acquisition_present = _present_tasks(
        roots["acquisition"], alignment_tasks, commands
    )
    return_present = _present_tasks(
        roots["return"], alignment_tasks, commands
    )
    report = {
        "passed": True,
        "base_protocol_id": supplement["base_protocol_id"],
        "base_protocol_sha256": supplement["base_protocol_sha256"],
        "implementation_sha256": supplement["implementation_sha256"],
        "executor_checkpoint_sha256": binding["executor_checkpoint_sha256"],
        "method_or_protocol_change": False,
        "bootstrap_parallel_unit": supplement["bootstrap_parallel_unit"],
        "alignment_parallel_unit": supplement["alignment_parallel_unit"],
        "completed_bootstrap_tasks": len(bootstrap_present),
        "completed_acquisition_tasks": len(acquisition_present),
        "completed_return_tasks": len(return_present),
        "completed_primary_preparation_steps": (
            len(bootstrap_present) + len(acquisition_present) + len(return_present)
        )
        * commands
        * 100,
        "target_primary_preparation_steps": 3_600_000,
        "exact_replay_preflight_required_before_new_bootstrap_steps": True,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=("audit", "preflight", "collect-bootstrap", "prepare"),
    )
    parser.add_argument(
        "--bootstrap-workers", type=int,
        default=min(16, max(1, os.cpu_count() or 1)),
    )
    parser.add_argument("--alignment-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.bootstrap_workers < 1 or args.alignment_workers < 1:
        parser.error("worker counts must be positive")
    if args.command == "audit":
        audit()
    elif args.command == "preflight":
        audit()
        print(json.dumps(
            verify_bootstrap_exact_replay(args.bootstrap_workers), indent=2
        ))
    elif args.command == "collect-bootstrap":
        audit()
        print(json.dumps(
            collect_bootstrap_parallel(args.bootstrap_workers), indent=2
        ))
    else:
        audit()
        prepare_parallel(
            args.bootstrap_workers, args.alignment_workers, args.device
        )


if __name__ == "__main__":
    main()
