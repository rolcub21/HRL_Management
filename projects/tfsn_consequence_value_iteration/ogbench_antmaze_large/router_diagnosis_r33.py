#!/usr/bin/env python3
"""Replay sealed seed 0 and audit the router's internal episode-start score."""

from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np

# Reused planner modules import Gymnasium Robotics only for historical
# environment registration.  This replay constructs OGBench dynamics only.
if "gymnasium_robotics" not in sys.modules:
    sys.modules["gymnasium_robotics"] = types.ModuleType("gymnasium_robotics")

from projects.tfsn_consequence_value_iteration.antmaze import r48_rule_free_r39 as r48
from projects.tfsn_consequence_value_iteration.antmaze import r56_e549_supplied_goal as r56
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.sealed_evaluation_r31 import (
    _censor_interrupted_link,
    _execute_until_native_success,
    preparation,
    reset_seed,
    runtime_args,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.supplied_goal_development_r29 import evaluate as r29
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_bootstrap import atomic_json


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_contract(args: argparse.Namespace) -> tuple[dict, dict, dict]:
    protocol = json.loads(args.protocol.read_text())
    parent = json.loads(args.parent_protocol.read_text())
    sealed = json.loads(args.sealed_summary.read_text())
    checks = {
        "protocol_id": protocol.get("protocol_id")
        == "tfsn_ogbench_antmaze_large_router_start_value_replay_r33",
        "parent_path": resolve(protocol["parent_protocol"]).resolve()
        == args.parent_protocol.resolve(),
        "parent_hash": r29.sha256(args.parent_protocol)
        == protocol["parent_protocol_sha256"],
        "sealed_path": resolve(protocol["sealed_seed0_summary"]).resolve()
        == args.sealed_summary.resolve(),
        "sealed_hash": r29.sha256(args.sealed_summary)
        == protocol["sealed_seed0_summary_sha256"],
        "seed_zero": protocol.get("preparation_seed") == 0,
        "tasks": protocol.get("task_ids") == [1, 2, 3, 4, 5],
        "episodes": protocol.get("episodes_per_task") == 50,
        "horizon": protocol.get("commands_per_episode") == 10,
        "no_updates": protocol.get("method_or_artifact_updates") is False,
    }
    if not all(checks.values()):
        raise RuntimeError(f"R33 diagnosis contract failed: {checks}")
    if parent.get("preparation_seeds") != [0]:
        raise RuntimeError("R33 parent is no longer the seed-0 sealed protocol")
    if int(sealed.get("preparation_seed", -1)) != 0:
        raise RuntimeError("R33 sealed summary is not preparation seed 0")
    return protocol, parent, sealed


def finite(value):
    value = float(value)
    return value if np.isfinite(value) else None


def selected_diagnostic(diagnostic: dict) -> dict:
    keys = (
        "selected_score",
        "selected_kind",
        "selected_connection_weight",
        "selected_command_distance",
        "selected_offline_connection_weight",
        "selected_online_corrected_connection_weight",
        "selected_online_support_mass",
        "selected_online_empirical_connection",
        "remaining",
    )
    result = {}
    for key in keys:
        if key not in diagnostic:
            continue
        value = diagnostic[key]
        if isinstance(value, (float, np.floating)):
            result[key] = finite(value)
        elif isinstance(value, (int, np.integer)):
            result[key] = int(value)
        else:
            result[key] = value
    return result


def rank_auc(scores: np.ndarray, outcomes: np.ndarray) -> float | None:
    positive = scores[outcomes]
    negative = scores[~outcomes]
    if not len(positive) or not len(negative):
        return None
    comparison = positive[:, None] - negative[None]
    return float(np.mean(comparison > 0) + 0.5 * np.mean(comparison == 0))


def summarize(rows: list[dict]) -> dict:
    scores = np.asarray([row["start_selected_score"] for row in rows], np.float64)
    node_values = np.asarray([row["start_projected_node_value"] for row in rows], np.float64)
    outcomes = np.asarray([row["success"] for row in rows], bool)

    def conditional(values, mask):
        return float(values[mask].mean()) if np.any(mask) else None

    quantile_edges = np.unique(np.quantile(scores, np.linspace(0.0, 1.0, 6)))
    bins = []
    if len(quantile_edges) > 1:
        indices = np.searchsorted(quantile_edges[1:-1], scores, side="right")
        for index in range(len(quantile_edges) - 1):
            mask = indices == index
            if not np.any(mask):
                continue
            bins.append({
                "score_low": float(scores[mask].min()),
                "score_high": float(scores[mask].max()),
                "episodes": int(mask.sum()),
                "observed_success_rate": float(outcomes[mask].mean()),
            })
    return {
        "episodes": len(rows),
        "observed_success_rate": float(outcomes.mean()),
        "start_selected_score_mean": float(scores.mean()),
        "start_selected_score_min": float(scores.min()),
        "start_selected_score_max": float(scores.max()),
        "start_selected_score_above_one_fraction": float(np.mean(scores > 1.0)),
        "start_selected_score_mean_success": conditional(scores, outcomes),
        "start_selected_score_mean_failure": conditional(scores, ~outcomes),
        "start_projected_node_value_mean": float(node_values.mean()),
        "start_projected_node_value_above_one_fraction": float(np.mean(node_values > 1.0)),
        "start_score_success_rank_auc": rank_auc(scores, outcomes),
        "equal_frequency_score_bins": bins,
    }


def evaluate(args: argparse.Namespace) -> dict:
    protocol, parent, sealed = load_contract(args)
    seed = 0
    root, preparation_protocol = preparation(parent, seed)
    shim = {
        "execution": {
            "evaluation_seed": 31_000_000,
            "commands_per_episode": int(protocol["commands_per_episode"]),
        }
    }
    planner, executor, env, _consequence = r29.load_runtime(
        runtime_args(args, root, preparation_protocol, seed), shim
    )
    radius = float(parent["environment"]["success_radius_m_evaluator_only"])
    sealed_by_task = {int(row["native_task_id"]): row for row in sealed["rows"]}
    task_results = []
    try:
        for task_index, native_task_id in enumerate(protocol["task_ids"]):
            planner.rng = np.random.default_rng(reset_seed(task_index, 0))
            planner.seed = reset_seed(task_index, 0)
            planner.goal_key = None
            planner.reset_online_correction_task()
            executor.reset_seed(reset_seed(task_index, 0))
            episode_rows = []
            expected = sealed_by_task[int(native_task_id)]["episodes"]
            for episode in range(int(protocol["episodes_per_task"])):
                episode_seed = reset_seed(task_index, episode)
                np.random.seed(episode_seed)
                state, goal = env.reset_native_task(int(native_task_id), episode_seed)
                field = r56.R56SuppliedGoalField(float(r48.SIGMA), goal)
                # Match the sealed evaluator: trajectory-local state resets at
                # every physical episode, while the planner's accumulated
                # destination-arrival observations persist within the task.
                online_states, completed = [], []
                memory = [state.copy()]
                online_observations_before = len(planner.online_outcomes)
                closest = float(np.linalg.norm(state[:2] - goal))
                success = closest <= radius
                commands = []
                start_score = None
                start_node_value = None
                for command_index in range(int(protocol["commands_per_episode"])):
                    if success:
                        break
                    command, diagnostic = planner.choose(
                        state, command_index, field, online_states,
                        completed + [memory],
                    )
                    if command_index == 0:
                        start_score = float(diagnostic["selected_score"])
                        node_index = int(planner.graph.project(state[None])[0][0])
                        start_node_value = float(
                            planner.values[int(protocol["commands_per_episode"]), node_index]
                        )
                    destination = (
                        np.asarray(planner.pending_destination, np.float32).copy()
                        if getattr(planner, "pending_destination", None) is not None
                        else None
                    )
                    trajectory, contact_step = _execute_until_native_success(
                        env, executor, state, command, goal, radius
                    )
                    distance = np.linalg.norm(trajectory[:, :2] - goal[None], axis=1)
                    closest = min(closest, float(distance.min()))
                    success = contact_step is not None
                    endpoint = trajectory[-1]
                    link_arrived = (
                        bool(np.linalg.norm(endpoint[:2] - destination) <= float(r48.SIGMA))
                        if destination is not None else None
                    )
                    command_row = {
                        "command_index": int(command_index),
                        "primitive_steps": int(len(trajectory) - 1),
                        "start_xy": state[:2].astype(float).tolist(),
                        "command_xy": np.asarray(command, np.float32).astype(float).tolist(),
                        "destination_xy": (
                            destination.astype(float).tolist()
                            if destination is not None else None
                        ),
                        "endpoint_xy": endpoint[:2].astype(float).tolist(),
                        "endpoint_displacement_m": float(
                            np.linalg.norm(endpoint[:2] - state[:2])
                        ),
                        "link_arrived_at_sigma": link_arrived,
                        "progress_to_goal_m": float(
                            np.linalg.norm(state[:2] - goal)
                            - np.linalg.norm(endpoint[:2] - goal)
                        ),
                        **selected_diagnostic(diagnostic),
                    }
                    commands.append(command_row)
                    if success:
                        _censor_interrupted_link(planner)
                    online_states.extend(row.copy() for row in trajectory[1:])
                    memory.extend(row.copy() for row in trajectory[1:])
                    state = endpoint
                if not success:
                    planner._ingest_pending(online_states)
                if bool(success) != bool(expected[episode]["success"]):
                    raise RuntimeError(
                        f"R33 replay changed task {native_task_id} episode {episode} outcome"
                    )
                if start_score is None or start_node_value is None:
                    raise RuntimeError("R33 episode had no first router decision")
                episode_rows.append({
                    "episode": int(episode),
                    "reset_seed": int(episode_seed),
                    "success": bool(success),
                    "start_selected_score": float(start_score),
                    "start_projected_node_value": float(start_node_value),
                    "minimum_goal_distance_m": float(closest),
                    "online_correction_observations_before_episode": int(
                        online_observations_before
                    ),
                    "online_correction_observations_after_episode": int(
                        len(planner.online_outcomes)
                    ),
                    "commands": commands,
                })
            task = {
                "native_task_id": int(native_task_id),
                "replay_matches_sealed_successes": True,
                **summarize(episode_rows),
                "episode_rows": episode_rows,
            }
            atomic_json(args.output / f"task_{native_task_id:03d}.json", task)
            task_results.append(task)
            print(
                f"R33 task={native_task_id}/5 success={task['observed_success_rate']:.3f} "
                f"score_auc={task['start_score_success_rank_auc']}",
                flush=True,
            )
    finally:
        env.close()

    all_rows = [row for task in task_results for row in task["episode_rows"]]
    result = {
        "schema_version": 1,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": r29.sha256(args.protocol),
        "claim_level": protocol["claim_level"],
        "replay_matches_all_sealed_successes": True,
        "internal_value_semantics": (
            "raw_additive_Gaussian_goal_field_Bellman_score_not_a_probability"
        ),
        "overall": summarize(all_rows),
        "tasks": [{key: value for key, value in task.items() if key != "episode_rows"}
                  for task in task_results],
        "method_or_artifact_updates": False,
        "task_gradient_updates": 0,
    }
    atomic_json(args.output / "summary.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--parent-protocol", type=Path, required=True)
    parser.add_argument("--sealed-summary", type=Path, required=True)
    parser.add_argument("--executor-freeze", type=Path, required=True)
    parser.add_argument("--train-dataset", type=Path, required=True)
    parser.add_argument("--validation-dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
