#!/usr/bin/env python3
"""Run the frozen native-supplied and fresh-hidden OGBench Large panels."""

from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np

if "gymnasium_robotics" not in sys.modules:
    sys.modules["gymnasium_robotics"] = types.ModuleType("gymnasium_robotics")

from projects.tfsn_consequence_value_iteration.antmaze import r48_rule_free_r39 as r48
from projects.tfsn_consequence_value_iteration.antmaze import r56_e549_supplied_goal as r56
from projects.tfsn_consequence_value_iteration.antmaze import r65_r52_area_weighted_hubs as r65
from projects.tfsn_consequence_value_iteration.antmaze import r67_e549_hub_routed_exploration as r67
from projects.tfsn_consequence_value_iteration.antmaze import r72_hub_route_correction as r72
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.hidden_goal_development_r30 import evaluate as r30
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.supplied_goal_development_r29 import evaluate as r29
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_bootstrap import atomic_json
from projects.tfsn_consequence_value_iteration.shared.audit_frozen_r30_latent_resolution import primitive_rho
from projects.tfsn_consequence_value_iteration.shared.frozen_hub_method import (
    isotropic_landing_cubature,
    latent_hub_coverage_torch,
)
from projects.tfsn_consequence_value_iteration.shared.latent_detection import LatentRadiusPosterior


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = HERE / "SEALED_EVALUATION_PROTOCOL_R31.json"
PANEL = HERE / "panels/hidden_goal_sealed_r31.json"
EXECUTOR_FREEZE = HERE / "EXECUTOR_FREEZE.json"
OLD_PREPARATION_PROTOCOL = HERE / "PREPARATION_PROTOCOL.json"
MULTISEED_PREPARATION_PROTOCOL = HERE / "PREPARATION_MULTISEED_PROTOCOL.json"
METHOD_REVISION = "tfsn_frozen_latent_resolution_r30_v1"


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def contract(args: argparse.Namespace) -> tuple[dict, dict]:
    protocol = json.loads(args.protocol.read_text())
    panel = json.loads(args.hidden_panel.read_text())
    if protocol.get("method_revision") != METHOD_REVISION:
        raise RuntimeError("sealed evaluation has another method revision")
    if protocol.get("oracle_inputs") != []:
        raise RuntimeError("sealed evaluation declares oracle inputs")
    if protocol["native_evaluation_panel_accessed_at_freeze"]:
        raise RuntimeError("native panel was opened before the protocol freeze")
    if protocol["confirmation_outcomes_accessed_at_freeze"]:
        raise RuntimeError("confirmation outcomes were opened before freeze")
    if panel.get("outcomes_accessed") is not False:
        raise RuntimeError("hidden panel already contains outcomes")
    if panel.get("protocol_sha256") != r29.sha256(args.protocol):
        raise RuntimeError("hidden panel belongs to another protocol")
    reference = resolve(protocol["method_reference"])
    if r29.sha256(reference) != protocol["method_reference_sha256"]:
        raise RuntimeError("sealed method reference changed")
    for source in protocol["official_ogbench_protocol_sources"]:
        path = Path(source["path"])
        if not path.is_file():
            raise FileNotFoundError(f"official OGBench source is absent: {path}")
        if r29.sha256(path) != source["sha256"]:
            raise RuntimeError(f"official OGBench protocol source changed: {path}")
    supplied = protocol["supplied_goal_panel"]
    if int(supplied["episodes_per_task"]) != 50:
        raise RuntimeError("native supplied panel no longer uses 50 episodes")
    if int(supplied["primitive_steps_per_episode"]) != 1000:
        raise RuntimeError("native supplied panel no longer uses 1000 steps")
    if protocol["environment"]["official_episode_termination"] != (
        "first_success_or_1000_primitive_steps"
    ):
        raise RuntimeError("native supplied success termination changed")
    return protocol, panel


def preparation(protocol: dict, seed: int) -> tuple[Path, Path]:
    root = resolve(protocol["preparations"][str(int(seed))])
    final_audit = root / "audit/final_specification.json"
    if not final_audit.is_file():
        raise FileNotFoundError(
            f"preparation seed {seed} has no final specification audit"
        )
    value = json.loads(final_audit.read_text())
    if not value.get("passed"):
        raise RuntimeError(f"preparation seed {seed} failed its final audit")
    prep_protocol = (
        OLD_PREPARATION_PROTOCOL if int(seed) == 0
        else MULTISEED_PREPARATION_PROTOCOL
    )
    return root, prep_protocol


def runtime_args(args, root: Path, prep_protocol: Path, seed: int):
    return SimpleNamespace(
        preparation=root,
        preparation_protocol=prep_protocol,
        preparation_seed=int(seed),
        executor_freeze=args.executor_freeze,
        train_dataset=args.train_dataset,
        validation_dataset=args.validation_dataset,
        device=args.device,
    )


def reset_seed(task_index: int, episode: int) -> int:
    return 31_000_000 + 100_003 * int(task_index) + int(episode)


def _censor_interrupted_link(planner) -> None:
    """Do not score a command that OGBench terminates before its boundary."""
    planner.pending_start = None
    planner.pending_command = None
    planner.pending_destination = None


def _execute_until_native_success(
    env, executor, start_state, command_xy, native_goal_xy, radius
) -> tuple[np.ndarray, int | None]:
    """Execute at most one command, stopping at OGBench's post-step event."""
    start = np.asarray(start_state, dtype=np.float32)
    command = np.asarray(command_xy, dtype=np.float32).reshape(2)
    goal = np.asarray(native_goal_xy, dtype=np.float32).reshape(2)
    executor.begin_command(start, command)
    # The executor receives its command explicitly.  This goal only controls
    # the wrapped environment's unused reward/info fields.
    env.native.set_goal(goal_xy=goal)
    trajectory = [start.copy()]
    for primitive_step in range(int(r48.COMMAND_STEPS)):
        action = executor.action(trajectory[-1], command)
        observation, _reward, terminated, truncated, info = env.env.step(action)
        state = np.asarray(observation, dtype=np.float32).reshape(start.shape)
        if not np.isfinite(state).all():
            raise RuntimeError("non-finite OGBench native evaluation state")
        trajectory.append(state)
        reached = bool(np.linalg.norm(state[:2] - goal) <= float(radius))
        if reached:
            if float(info.get("success", 0.0)) != 1.0:
                raise RuntimeError("manual contact disagrees with OGBench success")
            return np.asarray(trajectory, np.float32), primitive_step + 1
        if terminated or truncated:
            raise RuntimeError(
                "native evaluation ended before success or its 1000-step limit"
            )
    return np.asarray(trajectory, np.float32), None


def supplied_seed(args, protocol, seed: int) -> dict:
    root, prep_protocol = preparation(protocol, seed)
    output = args.output / "supplied" / f"seed{seed}"
    output.mkdir(parents=True, exist_ok=True)
    shim = {
        "execution": {
            "evaluation_seed": 31_000_000,
            "commands_per_episode": int(
                protocol["environment"]["commands_per_episode"]
            ),
        }
    }
    planner, executor, env, consequence = r29.load_runtime(
        runtime_args(args, root, prep_protocol, seed), shim
    )
    radius = float(protocol["environment"]["success_radius_m_evaluator_only"])
    episodes = int(protocol["supplied_goal_panel"]["episodes_per_task"])
    horizon = int(protocol["environment"]["commands_per_episode"])
    rows = []
    try:
        for task_index, native_task_id in enumerate(
            protocol["supplied_goal_panel"]["task_ids"]
        ):
            planner.rng = np.random.default_rng(reset_seed(task_index, 0))
            planner.seed = reset_seed(task_index, 0)
            planner.goal_key = None
            planner.reset_online_correction_task()
            executor.reset_seed(reset_seed(task_index, 0))
            episode_rows, successes, closest_rows, command_rows = [], [], [], []
            for episode in range(episodes):
                episode_seed = reset_seed(task_index, episode)
                # OGBench 1.2.1 samples start/goal noise from NumPy's global
                # RNG, so seed both that stream and env.reset for paired rows.
                np.random.seed(episode_seed)
                state, goal = env.reset_native_task(
                    int(native_task_id), episode_seed
                )
                field = r56.R56SuppliedGoalField(float(r48.SIGMA), goal)
                online_states, completed, memory = [], [], [state.copy()]
                closest = float(np.linalg.norm(state[:2] - goal))
                success = closest <= radius
                steps_to_goal = 0 if success else None
                commands = 0
                for command_index in range(horizon):
                    if success:
                        break
                    command, _diagnostic = planner.choose(
                        state, command_index, field, online_states,
                        completed + [memory],
                    )
                    trajectory, contact_step = _execute_until_native_success(
                        env, executor, state, command, goal, radius
                    )
                    distance = np.linalg.norm(
                        trajectory[:, :2] - goal[None], axis=1
                    )
                    closest = min(closest, float(distance.min()))
                    success = contact_step is not None
                    if success:
                        steps_to_goal = (
                            command_index * int(r48.COMMAND_STEPS)
                            + int(contact_step)
                        )
                        _censor_interrupted_link(planner)
                    online_states.extend(row.copy() for row in trajectory[1:])
                    memory.extend(row.copy() for row in trajectory[1:])
                    state = trajectory[-1]
                    commands += 1
                if not success:
                    planner._ingest_pending(online_states)
                successes.append(success)
                closest_rows.append(closest)
                command_rows.append(commands)
                episode_rows.append({
                    "episode": int(episode),
                    "reset_seed": int(episode_seed),
                    "start_xy": memory[0][:2].astype(float).tolist(),
                    "goal_xy": goal.astype(float).tolist(),
                    "success": bool(success),
                    "minimum_goal_distance_m": float(closest),
                    "primitive_steps_to_goal": steps_to_goal,
                    "commands_executed": int(commands),
                })
            result = {
                "native_task_id": int(native_task_id),
                "successes": successes,
                "success_rate": float(np.mean(successes)),
                "mean_minimum_distance_m": float(np.mean(closest_rows)),
                "commands": int(sum(command_rows)),
                "episodes": episode_rows,
                "official_goal_noise_preserved": True,
                "official_success_event": (
                    "first_post_step_state_within_0p5_m_of_native_goal"
                ),
            }
            outcomes = np.asarray(planner.online_outcomes, np.float32)
            result.update({
                "online_destination_arrival_observations": int(len(outcomes)),
                "online_destination_arrival_rate": (
                    float(outcomes.mean()) if len(outcomes) else None
                ),
            })
            atomic_json(output / f"task_{native_task_id:03d}.json", result)
            rows.append(result)
    finally:
        env.close()
    result = {
        "schema_version": 1,
        "method_revision": METHOD_REVISION,
        "preparation_seed": int(seed),
        "tasks": len(rows),
        "episodes_per_task": episodes,
        "primitive_steps_per_episode": int(
            protocol["supplied_goal_panel"]["primitive_steps_per_episode"]
        ),
        "success_rate": float(np.mean([
            row["success_rate"] for row in rows
        ])),
        "mean_minimum_distance_m": float(np.mean([
            row["mean_minimum_distance_m"] for row in rows
        ])),
        "online_destination_arrival_rate": (
            float(np.average(
                [row["online_destination_arrival_rate"] for row in rows
                 if row["online_destination_arrival_rate"] is not None],
                weights=[row["online_destination_arrival_observations"] for row in rows
                         if row["online_destination_arrival_rate"] is not None],
            ))
            if any(
                row["online_destination_arrival_observations"] > 0
                for row in rows
            ) else None
        ),
        "native_evaluation_panel_accessed": True,
        "goal_visible_to_planner": True,
        "goal_visible_to_executor": False,
        "success_is_any_point_in_episode": True,
        "episode_stops_at_first_success": True,
        "task_reward_used_by_planner_executor_or_models": False,
        "native_success_used_by_evaluator_and_termination_only": True,
        "rows": rows,
    }
    atomic_json(output / "summary.json", result)
    return result


def hidden_seed(args, protocol, panel: dict, seed: int) -> dict:
    root, prep_protocol = preparation(protocol, seed)
    output = args.output / "hidden" / f"seed{seed}"
    output.mkdir(parents=True, exist_ok=True)
    rho_min, _primitive_rows = primitive_rho(root)

    def area_posterior(nodes, sigma):
        support = np.unique(np.asarray(nodes)[:, :2].astype(np.float64), axis=0)
        prior, _occupied, _origin = r65.area_weights(support, float(sigma))
        posterior = LatentRadiusPosterior(support, rho_min=float(rho_min))
        posterior._prior_per_goal = prior.copy()
        posterior._refresh()
        return posterior

    def coverage(posterior, hub_xy, device, chunk_size):
        offsets, weights = isotropic_landing_cubature(
            posterior.goal_dim, float(r48.SIGMA)
        )
        return latent_hub_coverage_torch(
            posterior, hub_xy, device, chunk_size,
            landing_offsets=offsets, landing_weights=weights,
        )

    evaluation_seed = 31_000_000
    shim = {
        "execution": {
            "evaluation_seed": evaluation_seed,
            "commands_per_episode": int(
                protocol["environment"]["commands_per_episode"]
            ),
        }
    }
    runtime = runtime_args(args, root, prep_protocol, seed)
    old_area, old_coverage = r30._area_posterior, r30._coverage
    r30._area_posterior, r30._coverage = area_posterior, coverage
    try:
        (
            planner, raw_executor, raw_env, graph, hub_nodes, hub_xy,
            reachability, summary,
        ) = r30.runtime(runtime, shim)
    finally:
        r30._area_posterior, r30._coverage = old_area, old_coverage
    planner.method_revision = METHOD_REVISION
    env = r30.EnvironmentAdapter(raw_env)
    executor = r30.ExecutorAdapter(raw_executor, env)
    tasks = {int(row["task_index"]): row for row in panel["tasks"]}
    original_task = r48.r31.r22._task
    original_area = r67._area_posterior
    original_coverage = r72.latent_hub_coverage_torch
    r67._area_posterior = area_posterior
    r72.latent_hub_coverage_torch = coverage
    r48.r31.r22._task = lambda _root, task_id: {
        "goal": tasks[int(task_id)]["goal_xy"],
        "reset_seed": reset_seed(int(task_id), 0),
    }
    r48.HORIZON = int(protocol["environment"]["commands_per_episode"])
    r67.METHOD_REVISION = METHOD_REVISION
    r67.REFERENCE = resolve(protocol["method_reference"])
    r67.PROTOCOL = args.protocol
    rows = []
    try:
        for task_id, task in tasks.items():
            env.start_xy = np.asarray(task["start_xy"], np.float32)
            env.episode = -1
            executor.reset_seed(reset_seed(task_id, 0))
            row = r67._evaluate_task(
                SimpleNamespace(
                    root=root, seed=evaluation_seed,
                    episodes=int(protocol["hidden_goal_panel"]["episodes_per_task"]),
                ),
                planner, executor, env, task_id, output,
                hub_nodes, hub_xy, reachability, graph.nodes,
                float(summary["landing_sigma_m"]),
            )
            row.update({
                "start_xy": task["start_xy"],
                "goal_xy": task["goal_xy"],
                "rho_min_m": float(rho_min),
                "native_evaluation_panel_accessed": False,
                "confirmation_outcomes_accessed": True,
            })
            atomic_json(output / f"task_{task_id:03d}.json", row)
            rows.append(row)
    finally:
        r48.r31.r22._task = original_task
        r67._area_posterior = original_area
        r72.latent_hub_coverage_torch = original_coverage
        env.close()
    contacts = [row["first_contact_episode"] for row in rows]
    return_rows = [
        success
        for row in rows if row["first_contact_episode"] is not None
        for success in row["successes"][row["first_contact_episode"] + 1:]
    ]
    coverage_by_episode = []
    for episode in range(int(protocol["hidden_goal_panel"]["episodes_per_task"])):
        logs = []
        for task_id in tasks:
            path = output / f"task_{task_id:03d}.jsonl"
            logs.extend(
                json.loads(line) for line in path.read_text().splitlines()
                if line.strip()
                and int(json.loads(line)["episode"]) == episode
                and json.loads(line)["phase"] == "acquisition"
            )
        new_cells = int(sum(int(row["new_1m_cells"]) for row in logs))
        coverage_by_episode.append({
            "episode": int(episode),
            "active_acquisition_commands": int(len(logs)),
            "new_1m_cells": new_cells,
            "new_1m_cells_per_command": (
                new_cells / len(logs) if logs else None
            ),
            "zero_new_1m_cell_fraction": (
                float(np.mean([
                    int(row["new_1m_cells"]) == 0 for row in logs
                ])) if logs else None
            ),
        })
    result = {
        "schema_version": 1,
        "method_revision": METHOD_REVISION,
        "preparation_seed": int(seed),
        "tasks": len(rows),
        "episodes_per_task": int(protocol["hidden_goal_panel"]["episodes_per_task"]),
        "acquired_tasks": int(sum(value is not None for value in contacts)),
        "acquisition_at_1": float(np.mean([value == 0 for value in contacts])),
        "acquisition_at_5": float(np.mean([
            value is not None and value < 5 for value in contacts
        ])),
        "acquisition_at_10": float(np.mean([
            value is not None and value < 10 for value in contacts
        ])),
        "acquisition_at_20": float(np.mean([
            value is not None and value < 20 for value in contacts
        ])),
        "pooled_conditional_return": (
            float(np.mean(return_rows)) if return_rows else None
        ),
        "mean_e2e": float(np.mean([row["mean_e2e"] for row in rows])),
        "posterior_collapse_count": int(sum(
            int(row["posterior_feasible_candidates"]) == 0 for row in rows
        )),
        "coverage_by_episode": coverage_by_episode,
        "rho_min_m": float(rho_min),
        "landing_sigma_m": float(summary["landing_sigma_m"]),
        "native_evaluation_panel_accessed": False,
        "confirmation_outcomes_accessed": True,
        "task_reward_used_for_posterior_and_phase_switch_only": True,
        "rows": rows,
    }
    atomic_json(output / "summary.json", result)
    return result


def evaluate(args: argparse.Namespace, phase: str) -> dict:
    protocol, panel = contract(args)
    # Resolve every final audit before opening either sealed outcome panel.
    # This prevents a partial native run if a later preparation is incomplete.
    for seed in protocol["preparation_seeds"]:
        preparation(protocol, int(seed))
    rows = []
    for seed in protocol["preparation_seeds"]:
        rows.append(
            supplied_seed(args, protocol, int(seed))
            if phase == "supplied"
            else hidden_seed(args, protocol, panel, int(seed))
        )
    result = {
        "schema_version": 1,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": r29.sha256(args.protocol),
        "hidden_panel": str(args.hidden_panel.resolve()),
        "hidden_panel_sha256": r29.sha256(args.hidden_panel),
        "method_revision": METHOD_REVISION,
        "phase": phase,
        "preparation_seeds": protocol["preparation_seeds"],
        "seed_summaries": rows,
    }
    if phase == "supplied":
        seed_rates = np.asarray(
            [row["success_rate"] for row in rows], dtype=np.float64
        )
        result.update({
            "tasks": len(protocol["supplied_goal_panel"]["task_ids"]),
            "episodes_per_task": int(
                protocol["supplied_goal_panel"]["episodes_per_task"]
            ),
            "success_rate_by_preparation_seed": seed_rates.tolist(),
            "success_rate_mean_across_preparation_seeds": float(
                seed_rates.mean()
            ),
            "success_rate_sample_std_across_preparation_seeds": (
                float(seed_rates.std(ddof=1)) if len(seed_rates) > 1 else None
            ),
            "tfsn_preparation_seed_count": len(rows),
            "reported_ogbench_baseline_training_seed_count": int(
                protocol["comparison_constraints"][
                    "reported_ogbench_baseline_training_seeds"
                ]
            ),
            "seed_count_difference_reported_explicitly": True,
            "official_task_aggregation": (
                "mean_of_five_task_success_rates_with_50_episodes_each"
            ),
        })
    atomic_json(args.output / phase / "summary.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


def audit_protocol(args: argparse.Namespace) -> dict:
    """Verify comparability without opening native task rows or outcomes."""
    protocol, panel = contract(args)
    supplied = protocol["supplied_goal_panel"]
    report = {
        "schema_version": 1,
        "passed": True,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": r29.sha256(args.protocol),
        "method_revision": protocol["method_revision"],
        "native_task_ids": supplied["task_ids"],
        "native_tasks": len(supplied["task_ids"]),
        "episodes_per_native_task": int(supplied["episodes_per_task"]),
        "primitive_steps_per_episode": int(
            supplied["primitive_steps_per_episode"]
        ),
        "success_scoring": supplied["success_scoring"],
        "task_aggregation": supplied["task_aggregation"],
        "official_protocol_sources": protocol[
            "official_ogbench_protocol_sources"
        ],
        "tfsn_preparation_seeds": protocol["preparation_seeds"],
        "tfsn_preparation_seed_count": len(protocol["preparation_seeds"]),
        "reported_ogbench_baseline_training_seed_count": int(
            protocol["comparison_constraints"][
                "reported_ogbench_baseline_training_seeds"
            ]
        ),
        "seed_count_difference_reported_explicitly": True,
        "hidden_panel_tasks": len(panel["tasks"]),
        "hidden_goal_coordinates_changed_by_amendment": False,
        "native_task_rows_accessed": False,
        "native_evaluation_goals_loaded": False,
        "outcomes_accessed": False,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / "protocol_audit.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("audit", "supplied", "hidden"))
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--hidden-panel", type=Path, default=PANEL)
    parser.add_argument("--executor-freeze", type=Path, default=EXECUTOR_FREEZE)
    parser.add_argument("--train-dataset", type=Path, required=True)
    parser.add_argument("--validation-dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.phase == "audit":
        audit_protocol(args)
    else:
        evaluate(args, args.phase)


if __name__ == "__main__":
    main()
