#!/usr/bin/env python3
"""Paired direct-CRL diagnostic on the native OGBench Large task rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.audit_executor import sha256
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_bootstrap import atomic_json
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.executor import (
    OfficialCRLExecutor,
    RewardFreeLargeEnv,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def reset_seed(task_index: int, episode: int) -> int:
    return 31_000_000 + 100_003 * int(task_index) + int(episode)


def load_contract(args: argparse.Namespace) -> tuple[dict, dict]:
    protocol = json.loads(args.protocol.read_text())
    freeze = json.loads(args.executor_freeze.read_text())
    checks = {
        "protocol_id": protocol.get("protocol_id")
        == "official_crl_seed0_paired_native_ogbench_antmaze_large_r32",
        "parent_protocol_hash": sha256(resolve(protocol["parent_sealed_protocol"]))
        == protocol["parent_sealed_protocol_sha256"],
        "executor_freeze_hash": sha256(args.executor_freeze)
        == protocol["executor_freeze_sha256"],
        "checkpoint_hash": freeze.get("checkpoint_sha256")
        == protocol["executor_checkpoint_sha256"],
        "official_task_count": protocol.get("task_ids") == [1, 2, 3, 4, 5],
        "official_episode_count": int(protocol.get("episodes_per_task", -1)) == 50,
        "official_horizon": int(protocol.get("primitive_steps_per_episode", -1))
        == 1000,
        "no_planner": protocol.get("tfsn_planner_used") is False,
        "no_task_updates": int(protocol.get("task_gradient_updates", -1)) == 0,
    }
    if not all(checks.values()):
        raise RuntimeError(f"direct CRL R32 contract failed: {checks}")
    return protocol, freeze


def evaluate(args: argparse.Namespace) -> dict:
    protocol, freeze = load_contract(args)
    record = resolve(freeze["executor_record"])
    executor = OfficialCRLExecutor(
        record,
        args.train_dataset,
        freeze["checkpoint_sha256"],
        seed=reset_seed(0, 0),
    )
    env = RewardFreeLargeEnv(max_episode_steps=10_000_000)
    radius = float(protocol["success_radius_m_evaluator_only"])
    horizon = int(protocol["primitive_steps_per_episode"])
    task_rows = []
    try:
        for task_index, task_id in enumerate(protocol["task_ids"]):
            episodes = []
            for episode in range(int(protocol["episodes_per_task"])):
                seed = reset_seed(task_index, episode)
                np.random.seed(seed)
                observation, info = env.env.reset(
                    seed=seed, options={"task_id": int(task_id)}
                )
                state = np.asarray(observation, np.float32)
                goal_observation = np.asarray(info["goal"], np.float32)
                goal_xy = np.asarray(env.native.cur_goal_xy, np.float32).reshape(2)
                executor.reset_seed(seed)
                executor.begin_native_goal(goal_observation)
                closest = float(np.linalg.norm(state[:2] - goal_xy))
                success = closest <= radius
                steps_to_goal = 0 if success else None
                for step in range(horizon):
                    if success:
                        break
                    action = executor.action(state, goal_xy)
                    observation, _reward, terminated, truncated, step_info = env.env.step(action)
                    state = np.asarray(observation, np.float32)
                    if not np.isfinite(state).all():
                        raise RuntimeError("direct CRL emitted a non-finite state")
                    distance = float(np.linalg.norm(state[:2] - goal_xy))
                    closest = min(closest, distance)
                    success = distance <= radius
                    if success:
                        if float(step_info.get("success", 0.0)) != 1.0:
                            raise RuntimeError("direct CRL success disagrees with OGBench")
                        steps_to_goal = step + 1
                        break
                    if terminated or truncated:
                        raise RuntimeError("direct CRL environment ended before its fixed horizon")
                episodes.append({
                    "episode": int(episode),
                    "reset_seed": int(seed),
                    "success": bool(success),
                    "minimum_goal_distance_m": float(closest),
                    "primitive_steps_to_goal": steps_to_goal,
                })
            task = {
                "native_task_id": int(task_id),
                "success_rate": float(np.mean([row["success"] for row in episodes])),
                "mean_minimum_distance_m": float(np.mean([
                    row["minimum_goal_distance_m"] for row in episodes
                ])),
                "episodes": episodes,
            }
            atomic_json(args.output / f"task_{task_id:03d}.json", task)
            task_rows.append(task)
            print(
                f"direct CRL native task={task_id}/5 "
                f"success={task['success_rate']:.3f}",
                flush=True,
            )
    finally:
        env.close()

    result = {
        "schema_version": 1,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256(args.protocol),
        "claim_level": protocol["claim_level"],
        "executor_checkpoint_sha256": freeze["checkpoint_sha256"],
        "tasks": len(task_rows),
        "episodes_per_task": int(protocol["episodes_per_task"]),
        "success_rate": float(np.mean([row["success_rate"] for row in task_rows])),
        "success_rate_by_task": {
            str(row["native_task_id"]): row["success_rate"] for row in task_rows
        },
        "mean_minimum_distance_m": float(np.mean([
            row["mean_minimum_distance_m"] for row in task_rows
        ])),
        "paired_with_tfsn_reset_seeds": True,
        "full_native_goal_observation_used": True,
        "tfsn_planner_used": False,
        "task_reward_used_by_executor_or_training": False,
        "task_gradient_updates": 0,
        "rows": task_rows,
    }
    atomic_json(args.output / "summary.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--executor-freeze", type=Path, required=True)
    parser.add_argument("--train-dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
