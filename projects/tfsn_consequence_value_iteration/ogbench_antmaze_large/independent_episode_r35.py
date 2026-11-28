#!/usr/bin/env python3
"""Post-sealed R31 replay with online correction reset each episode."""

from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

import numpy as np

if "gymnasium_robotics" not in sys.modules:
    sys.modules["gymnasium_robotics"] = types.ModuleType("gymnasium_robotics")

from projects.tfsn_consequence_value_iteration.antmaze import r48_rule_free_r39 as r48
from projects.tfsn_consequence_value_iteration.antmaze import r56_e549_supplied_goal as r56
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import sealed_evaluation_r31 as r31
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_bootstrap import atomic_json
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.supplied_goal_development_r29 import evaluate as r29


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = HERE / "INDEPENDENT_EPISODE_PROTOCOL_R35.json"


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def contract(args: argparse.Namespace) -> tuple[dict, dict, dict]:
    protocol = json.loads(args.protocol.read_text())
    parent_path = resolve(protocol["parent_sealed_protocol"])
    direct_path = resolve(protocol["paired_direct_result"])
    checks = {
        "protocol_id": protocol.get("protocol_id")
        == "tfsn_ogbench_antmaze_large_independent_episode_correction_r35",
        "parent_protocol_hash": r29.sha256(parent_path)
        == protocol["parent_sealed_protocol_sha256"],
        "parent_result_hash": r29.sha256(resolve(protocol["parent_adaptive_result"]))
        == protocol["parent_adaptive_result_sha256"],
        "direct_protocol_hash": r29.sha256(resolve(protocol["paired_direct_protocol"]))
        == protocol["paired_direct_protocol_sha256"],
        "direct_result_hash": r29.sha256(direct_path)
        == protocol["paired_direct_result_sha256"],
        "executor_freeze_hash": r29.sha256(args.executor_freeze)
        == protocol["executor_freeze_sha256"],
        "task_ids": protocol.get("task_ids") == [1, 2, 3, 4, 5],
        "episodes": int(protocol.get("episodes_per_task", -1)) == 50,
        "commands": int(protocol.get("commands_per_episode", -1)) == 10,
        "correction_scope": protocol.get("online_correction_scope", "").startswith(
            "reset immediately before every physical episode"
        ),
        "no_task_reward": protocol.get(
            "task_reward_used_by_planner_executor_or_models"
        ) is False,
        "no_gradient_updates": int(protocol.get("task_gradient_updates", -1)) == 0,
    }
    if not all(checks.values()):
        raise RuntimeError(f"R35 contract failed: {checks}")
    parent = json.loads(parent_path.read_text())
    if parent["supplied_goal_panel"]["task_ids"] != protocol["task_ids"]:
        raise RuntimeError("R35 task rows differ from R31")
    direct = json.loads(direct_path.read_text())
    return protocol, parent, direct


def evaluate(args: argparse.Namespace) -> dict:
    protocol, parent, direct = contract(args)
    seed = int(protocol["preparation_seed"])
    root, preparation_protocol = r31.preparation(parent, seed)
    shim = {
        "execution": {
            "evaluation_seed": 31_000_000,
            "commands_per_episode": int(protocol["commands_per_episode"]),
        }
    }
    planner, executor, env, _consequence = r29.load_runtime(
        r31.runtime_args(args, root, preparation_protocol, seed), shim
    )
    radius = float(protocol["success_radius_m_evaluator_only"])
    task_rows = []
    try:
        for task_index, task_id in enumerate(protocol["task_ids"]):
            planner.rng = np.random.default_rng(r31.reset_seed(task_index, 0))
            planner.seed = r31.reset_seed(task_index, 0)
            planner.goal_key = None
            executor.reset_seed(r31.reset_seed(task_index, 0))
            episodes = []
            task_outcomes = []
            for episode in range(int(protocol["episodes_per_task"])):
                # This is the sole behavioral change from R31 supplied_seed.
                planner.reset_online_correction_task()
                if planner.online_outcomes:
                    raise RuntimeError("R35 correction state survived an episode reset")
                episode_seed = r31.reset_seed(task_index, episode)
                np.random.seed(episode_seed)
                state, goal = env.reset_native_task(int(task_id), episode_seed)
                field = r56.R56SuppliedGoalField(float(r48.SIGMA), goal)
                online_states, completed, memory = [], [], [state.copy()]
                closest = float(np.linalg.norm(state[:2] - goal))
                success = closest <= radius
                steps_to_goal = 0 if success else None
                commands = 0
                for command_index in range(int(protocol["commands_per_episode"])):
                    if success:
                        break
                    command, _diagnostic = planner.choose(
                        state, command_index, field, online_states,
                        completed + [memory],
                    )
                    trajectory, contact_step = r31._execute_until_native_success(
                        env, executor, state, command, goal, radius
                    )
                    closest = min(
                        closest,
                        float(np.linalg.norm(
                            trajectory[:, :2] - goal[None], axis=1
                        ).min()),
                    )
                    success = contact_step is not None
                    if success:
                        steps_to_goal = (
                            command_index * int(r48.COMMAND_STEPS)
                            + int(contact_step)
                        )
                        r31._censor_interrupted_link(planner)
                    online_states.extend(row.copy() for row in trajectory[1:])
                    memory.extend(row.copy() for row in trajectory[1:])
                    state = trajectory[-1]
                    commands += 1
                if not success:
                    planner._ingest_pending(online_states)
                outcomes = np.asarray(planner.online_outcomes, np.float32)
                task_outcomes.extend(outcomes.astype(float).tolist())
                episodes.append({
                    "episode": int(episode),
                    "reset_seed": int(episode_seed),
                    "success": bool(success),
                    "minimum_goal_distance_m": float(closest),
                    "primitive_steps_to_goal": steps_to_goal,
                    "commands_executed": int(commands),
                    "online_correction_observations_before_episode": 0,
                    "online_correction_observations_after_episode": int(len(outcomes)),
                })
            task = {
                "native_task_id": int(task_id),
                "success_rate": float(np.mean([row["success"] for row in episodes])),
                "mean_minimum_distance_m": float(np.mean([
                    row["minimum_goal_distance_m"] for row in episodes
                ])),
                "online_destination_arrival_observations": int(len(task_outcomes)),
                "online_destination_arrival_rate": (
                    float(np.mean(task_outcomes)) if task_outcomes else None
                ),
                "episodes": episodes,
            }
            atomic_json(args.output / f"task_{task_id:03d}.json", task)
            task_rows.append(task)
            print(
                f"R35 task={task_id}/5 success={task['success_rate']:.3f}",
                flush=True,
            )
    finally:
        env.close()

    success_rate = float(np.mean([row["success_rate"] for row in task_rows]))
    result = {
        "schema_version": 1,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": r29.sha256(args.protocol),
        "claim_level": protocol["claim_level"],
        "preparation_seed": seed,
        "tasks": len(task_rows),
        "episodes_per_task": int(protocol["episodes_per_task"]),
        "success_rate": success_rate,
        "success_rate_by_task": {
            str(row["native_task_id"]): row["success_rate"] for row in task_rows
        },
        "R31_adaptive_across_episode_success_rate": 0.268,
        "paired_direct_CRL_success_rate": float(direct["success_rate"]),
        "online_correction_scope": protocol["online_correction_scope"],
        "paired_environment_reset_seeds": True,
        "native_panel_was_already_accessed_before_R35": True,
        "task_reward_used_by_planner_executor_or_models": False,
        "task_gradient_updates": 0,
        "rows": task_rows,
    }
    atomic_json(args.output / "summary.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


def audit(args: argparse.Namespace) -> dict:
    protocol, _parent, direct = contract(args)
    report = {
        "schema_version": 1,
        "passed": True,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": r29.sha256(args.protocol),
        "online_correction_scope": protocol["online_correction_scope"],
        "tasks": len(protocol["task_ids"]),
        "episodes_per_task": int(protocol["episodes_per_task"]),
        "paired_direct_CRL_success_rate": float(direct["success_rate"]),
        "native_panel_was_already_accessed_before_R35": True,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / "protocol_audit.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("audit", "evaluate"))
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--executor-freeze", type=Path, required=True)
    parser.add_argument("--train-dataset", type=Path, required=True)
    parser.add_argument("--validation-dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    audit(args) if args.phase == "audit" else evaluate(args)


if __name__ == "__main__":
    main()
