#!/usr/bin/env python3
"""Collect R23 acquisition and return alignment with the bootstrap runtime."""

from __future__ import annotations

import argparse
import json
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np

if "gymnasium_robotics" not in sys.modules:
    sys.modules["gymnasium_robotics"] = types.ModuleType("gymnasium_robotics")

from projects.tfsn_consequence_value_iteration.antmaze import (
    r48_rule_free_r39 as r48,
)
from projects.tfsn_consequence_value_iteration.antmaze import (
    r51_destination_arrival_correction as r51,
)
from projects.tfsn_consequence_value_iteration.antmaze import (
    r53_e549_r51_evaluation as r53,
)
from projects.tfsn_consequence_value_iteration.antmaze import (
    r56_e549_supplied_goal as r56,
)
from projects.tfsn_consequence_value_iteration.antmaze import (
    r64_r52_offline_hub_ranking as r64,
)
from projects.tfsn_consequence_value_iteration.antmaze import (
    r67_e549_hub_routed_exploration as r67,
)
from projects.tfsn_consequence_value_iteration.antmaze import (
    r68_e549_dynamic_hubs as r68,
)
from projects.tfsn_consequence_value_iteration.antmaze import (
    r71_sigma_generalized_correction as r71,
)
from projects.tfsn_consequence_value_iteration.antmaze import (
    r74_reach_scale_route_correction as r74,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_bootstrap import (
    atomic_npz,
    sha256,
    write_or_resume_manifest,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.contract import (
    load_preparation_contract,
    stream_seed,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.executor import (
    OfficialCRLExecutor,
    RewardFreeLargeEnv,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.prepare_stage import (
    METHOD_REVISION,
    configure_runtime,
    paths,
    validate_generic_shard,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PROTOCOL = HERE.parent / "PREPARATION_PROTOCOL.json"
EXECUTOR_FREEZE = HERE.parent / "EXECUTOR_FREEZE.json"
PROTOCOL_VALUE = json.loads(PROTOCOL.read_text())
TASKS = int(
    PROTOCOL_VALUE["preparation_budget"]["aligned_acquisition"]["tasks"]
)
COMMANDS = int(
    PROTOCOL_VALUE["preparation_budget"]["aligned_acquisition"]
    ["commands_per_task"]
)
HORIZON = int(PROTOCOL_VALUE["benchmark"]["commands_per_physical_episode"])


class OnDemandReachability:
    """Expose exact hub columns to R74 without a materialized full table."""

    def __init__(self, scorer, hub_nodes):
        self.scorer = scorer
        self.hub_nodes = np.asarray(hub_nodes, np.int64)
        self.cache_key = None
        self.cache_value = None

    def column(self, remaining: int, current_node: int) -> np.ndarray:
        key = (int(remaining), int(current_node))
        if key == self.cache_key:
            return self.cache_value
        solver = self.scorer.batched_reachability
        if solver is None:
            raise RuntimeError("R23 requires the exact batched R74 solver")
        solver.set_bridge_weight(self.scorer.bridge_weight)
        chunks = []
        for begin in range(0, len(self.hub_nodes), solver.target_batch):
            target = self.hub_nodes[begin:begin + solver.target_batch]
            chunks.append(solver.solve(target, key[0], key[1]))
        value = np.concatenate(chunks).astype(np.float32, copy=False)
        self.cache_key, self.cache_value = key, value
        return value

    def __getitem__(self, key):
        hub_index, remaining, current_node = key
        return self.column(remaining, current_node)[hub_index]


def reach_covariance(graph, sigma: float) -> np.ndarray:
    start = graph.nodes[graph.source_index, :2].astype(np.float64)
    finish = graph.nodes[graph.endpoint_index, :2].astype(np.float64)
    command = graph.commands.astype(np.float64)
    requested = 1.0 - np.exp(
        -np.square(command - start).sum(axis=1) / (2.0 * sigma**2)
    )
    realized = 1.0 - np.exp(
        -np.square(finish - start).sum(axis=1) / (2.0 * sigma**2)
    )
    _mean, covariance = r74.weighted_central_covariance(
        finish - start, requested * realized
    )
    return covariance


def runtime(args: argparse.Namespace):
    protocol = load_preparation_contract(
        args.protocol, args.preparation_seed
    )
    runtime_seed = stream_seed(7_400_000, args.preparation_seed)
    summary = configure_runtime(
        args.output, "bootstrap", args.protocol, args.preparation_seed
    )
    artifact = paths(args.output, "bootstrap")
    runtime_args = SimpleNamespace(
        graph=artifact["graph"], device=args.device,
        seed=runtime_seed, root=args.output,
    )
    graph, planner_artifact, landmark, targets, weight = r48._load_bridges(
        runtime_args
    )
    consequence = r48.AntConsequenceAdapter(
        artifact["consequence"], args.device
    )
    mobility = r48.mobility.MobilityModel(
        planner_artifact["mobility"], args.device
    )
    planner = r53.E549DestinationArrivalPlanner(
        consequence, mobility, graph, landmark, targets, weight,
        np.random.default_rng(runtime_seed), runtime_seed,
    )
    geometry = r48.r31.r28.BoundedPassageGeometry(
        args.output, graph, targets, weight
    )
    r48.verify_passage_metadata(runtime_args, geometry.metadata)
    planner.configure_hidden_fields(float(summary["landing_sigma_m"]))
    planner.configure_empirical_passage(geometry)
    planner.horizon = HORIZON
    r48.HORIZON = HORIZON
    r48.RuleFreeR39Planner.horizon = HORIZON
    r51.DestinationArrivalOnlinePlanner.horizon = HORIZON
    r53.E549DestinationArrivalPlanner.horizon = HORIZON

    r71._bind_r71_contract()
    planner.__class__ = r71.SigmaGeneralizedDestinationArrivalPlanner
    planner.method_revision = protocol["method_revision"]
    planner.planner_name = "frozen_R74_OGBench_alignment_controller"

    representative, _cell, _origin = r64.alias_hub_candidates(
        graph.nodes[:, :2], float(r48.SIGMA)
    )
    hub_nodes = np.asarray(representative, np.int32)
    hub_xy = graph.nodes[hub_nodes, :2].astype(np.float64)
    arrays = (
        artifact,
        summary,
        graph.nodes,
        graph.source_index,
        graph.endpoint_index,
        graph.edge_reliability,
        targets,
        weight,
    )
    r74.configure_implementation()
    r74.implementation._bind_r72_contract()
    scorer = r74.ReachScaleHubRouteCorrectedScorer(
        planner, arrays, hub_nodes,
        reach_covariance(graph, float(r48.SIGMA)),
        args.device,
    )
    planner.hub_score_override = scorer
    planner.hub_attempt_observer = scorer
    return (
        planner, graph, hub_nodes, hub_xy,
        OnDemandReachability(scorer, hub_nodes),
    )


def reset_task(planner, seed: int) -> None:
    planner.rng = np.random.default_rng(int(seed))
    planner.seed = int(seed)
    planner.goal_key = None
    planner.reset_online_correction_task()
    planner.hub_attempt_observer.reset_task()


def phase_seed(phase: str, task: int, preparation_seed: int = 0) -> int:
    index = 1 if phase == "acquisition" else 2
    return stream_seed(
        7_400_000 + 1_000_003 * index + 10_000_019 * int(task),
        preparation_seed,
    )


def reset_bank(args: argparse.Namespace, phase: str) -> tuple[np.ndarray, np.ndarray]:
    episodes = (COMMANDS + HORIZON - 1) // HORIZON
    path = args.output / f"collection/alignment/{phase}/reset_bank.npz"
    with np.load(args.train_dataset, allow_pickle=False) as stored:
        xy_all = np.asarray(stored["observations"][:, :2], np.float32)
    rng = np.random.default_rng(stream_seed(
        7_400_000 + (1 if phase == "acquisition" else 2),
        args.preparation_seed,
    ))
    index = rng.choice(len(xy_all), size=TASKS * episodes, replace=False)
    xy = xy_all[index].reshape(TASKS, episodes, 2)
    seed = np.empty((TASKS, episodes), np.int64)
    for task in range(TASKS):
        for episode in range(episodes):
            seed[task, episode] = phase_seed(
                phase, task, args.preparation_seed
            ) + episode
    if path.is_file():
        with np.load(path, allow_pickle=False) as stored:
            if not np.array_equal(stored["dataset_index"], index):
                raise RuntimeError(f"R23 {phase} reset rows changed")
            if not np.array_equal(stored["xy"], xy):
                raise RuntimeError(f"R23 {phase} reset XY changed")
            if not np.array_equal(stored["seed"], seed):
                raise RuntimeError(f"R23 {phase} reset seeds changed")
    else:
        atomic_npz(path, dataset_index=index, xy=xy, seed=seed)
    return xy, seed


def collect_task(
    args, phase, task, planner, graph, hub_xy, reachability,
    executor, env, resets, reset_seeds,
) -> dict:
    seed = phase_seed(phase, task, args.preparation_seed)
    rng = np.random.default_rng(seed)
    executor.reset_seed(seed)
    reset_task(planner, seed)
    sigma = float(r48.SIGMA)
    if phase == "acquisition":
        posterior = r67._area_posterior(graph.nodes, sigma)
        fields = r48.TaskFields(
            sigma,
            search_mode=planner.acquisition_search_mode,
            coarse_sigma=planner.coarse_search_sigma,
            coverage_reference_xy=planner.coverage_reference_xy,
        )
        anchor = None
    else:
        anchor = np.asarray(hub_xy[int(rng.integers(len(hub_xy)))], np.float32)
        fields = r56.R56SuppliedGoalField(sigma, anchor)
        posterior = None
    trajectories, commands, seeds = [], [], []
    online_states, completed = [], []
    current_memory = None
    active_hub = None
    state = None
    for row in range(COMMANDS):
        episode, command_index = divmod(row, HORIZON)
        if command_index == 0:
            state = env.reset_xy(resets[task, episode], reset_seeds[task, episode])
            current_memory = [state.copy()]
            active_hub = None
            if phase == "acquisition":
                fields.add(state[:2], 0.0)
                r67._negative_path_update(posterior, state[:2].reshape(1, 2))
        if phase == "acquisition":
            if active_hub is None:
                remaining = HORIZON - command_index
                active_hub, _coverage, reach, _score, _node, _seconds = (
                    planner.hub_score_override(
                        posterior, hub_xy, reachability, graph,
                        state, remaining, online_states,
                    )
                )
                planner.hub_attempt_observer.start_attempt(
                    source_xy=state[:2], hub_bank_index=int(active_hub),
                    hub_xy=hub_xy[active_hub], remaining_commands=int(remaining),
                    predicted_reachability=float(reach[active_hub]),
                )
            decision_field = r56.R56SuppliedGoalField(sigma, hub_xy[active_hub])
        else:
            decision_field = fields
        command, _diagnostic = planner.choose(
            state, command_index, decision_field, online_states,
            completed + [current_memory],
        )
        trajectory = env.execute(executor, state, command)
        for next_state in trajectory[1:]:
            online_states.append(next_state.copy())
            current_memory.append(next_state.copy())
            if phase == "acquisition":
                fields.add(next_state[:2], 0.0)
        if phase == "acquisition":
            r67._negative_path_update(posterior, trajectory[1:, :2])
            arrived = bool(np.linalg.norm(
                trajectory[:, :2] - hub_xy[active_hub][None], axis=1
            ).min() <= sigma)
            if arrived:
                planner.hub_attempt_observer.finish_attempt(True, trajectory[-1, :2])
                active_hub = None
            elif command_index + 1 == HORIZON or row + 1 == COMMANDS:
                planner.hub_attempt_observer.finish_attempt(False, trajectory[-1, :2])
                active_hub = None
        trajectories.append(trajectory)
        commands.append(np.asarray(command, np.float32))
        seeds.append(reset_seeds[task, episode])
        state = trajectory[-1]
        if command_index + 1 == HORIZON or row + 1 == COMMANDS:
            completed.append(np.asarray(current_memory, np.float32))
            current_memory = None
    planner._ingest_pending(online_states)
    return {
        "states": np.asarray(trajectories, np.float32),
        "commands": np.asarray(commands, np.float32),
        "task_id": np.full(COMMANDS, task, np.int16),
        "episode_id": np.arange(COMMANDS, dtype=np.int16) // HORIZON,
        "command_index": np.arange(COMMANDS, dtype=np.int16) % HORIZON,
        "reset_seed": np.asarray(seeds, np.int64),
    }


def collect(args: argparse.Namespace) -> dict:
    protocol = load_preparation_contract(
        args.protocol, args.preparation_seed
    )
    freeze = json.loads(args.executor_freeze.read_text())
    if sha256(args.executor_freeze) != protocol["executor_freeze_sha256"]:
        raise RuntimeError("R23 executor freeze changed")
    started = time.time()
    planner, graph, _hub_nodes, hub_xy, reachability = runtime(args)
    record = Path(freeze["executor_record"])
    if not record.is_absolute():
        record = ROOT / record
    executor = OfficialCRLExecutor(
        record, args.train_dataset, freeze["checkpoint_sha256"],
        seed=stream_seed(7_500_001, args.preparation_seed),
    )
    env = RewardFreeLargeEnv()
    reports = {}
    try:
        for phase in ("acquisition", "return"):
            directory = args.output / f"collection/alignment/{phase}"
            directory.mkdir(parents=True, exist_ok=True)
            resets, reset_seeds = reset_bank(args, phase)
            completed = 0
            while completed < TASKS and (directory / f"part_{completed:05d}.npz").is_file():
                validate_generic_shard(
                    directory / f"part_{completed:05d}.npz", completed, COMMANDS
                )
                completed += 1
            if len(list(directory.glob("part_*.npz"))) != completed:
                raise RuntimeError(f"R23 {phase} shards are not contiguous")
            for task in range(completed, TASKS):
                shard = collect_task(
                    args, phase, task, planner, graph, hub_xy, reachability,
                    executor, env, resets, reset_seeds,
                )
                path = directory / f"part_{task:05d}.npz"
                atomic_npz(path, **shard)
                validate_generic_shard(path, task, COMMANDS)
                print(f"ogbench_r23 {phase} task={task + 1}/{TASKS}", flush=True)
            parts = []
            for task in range(TASKS):
                path = directory / f"part_{task:05d}.npz"
                parts.append({"file": path.name, "commands": COMMANDS, "sha256": sha256(path)})
            report = {
                "schema_version": 1,
                "protocol": str(args.protocol.resolve()),
                "protocol_sha256": sha256(args.protocol),
                "method_revision": protocol["method_revision"],
                "claim_level": protocol["claim_level"],
                "declared_deviations": protocol["declared_deviations"],
                "oracle_inputs": [],
                "phase": phase,
                "preparation_seed": int(args.preparation_seed),
                "tasks": TASKS,
                "commands_per_task": COMMANDS,
                "commands": TASKS * COMMANDS,
                "fixed_command_duration": 100,
                "commands_per_physical_episode": HORIZON,
                "alignment_controller": getattr(
                    planner,
                    "alignment_controller_name",
                    "provisional_bootstrap_R74_runtime",
                ),
                "alignment_transition_metadata": getattr(
                    planner, "alignment_transition_metadata", None
                ),
                "synthetic_return_anchor": "uniform_over_occupied_sigma_cell_support" if phase == "return" else None,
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
            report = write_or_resume_manifest(directory / "manifest.json", report)
            reports[phase] = report
    finally:
        env.close()
    print(json.dumps(reports, indent=2, sort_keys=True))
    return reports


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--executor-freeze", type=Path, default=EXECUTOR_FREEZE)
    parser.add_argument("--train-dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--preparation-seed", type=int, default=0)
    collect(parser.parse_args())


if __name__ == "__main__":
    main()
