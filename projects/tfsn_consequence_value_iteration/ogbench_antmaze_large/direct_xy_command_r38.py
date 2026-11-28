#!/usr/bin/env python3
"""Direct-to-goal replay through TF-SN's synthetic XY command interface."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    long_route_paired_r37 as r37,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_bootstrap import (
    atomic_json,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = HERE / "DIRECT_XY_COMMAND_PROTOCOL_R38.json"
EVALUATION_REVISION = "tfsn_ogbench_antmaze_large_direct_xy_command_r38"


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_protocol(path: Path = PROTOCOL) -> dict:
    value = json.loads(Path(path).read_text())
    expected = {
        "protocol_id": EVALUATION_REVISION,
        "evaluation_revision": EVALUATION_REVISION,
        "native_ogbench_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
    }
    for key, item in expected.items():
        if value.get(key) != item:
            raise RuntimeError(f"R38 protocol has another {key}")
    execution = value["execution"]
    if int(execution["commands_per_episode"]) != (
        int(execution["primitive_steps_per_episode"])
        // int(execution["fixed_command_duration"])
    ):
        raise RuntimeError("R38 horizon is not T/tau")
    controller = value["controller"]
    if controller["planner_used"] or controller["full_validation_goal_observation_used"]:
        raise RuntimeError("R38 controller contract changed")
    for item in value["pinned_inputs"].values():
        path = resolve(item["path"])
        if r37.r36.r29.sha256(path) != item["sha256"]:
            raise RuntimeError(f"R38 pinned input changed: {path}")
    return value


def integrity_report(args: argparse.Namespace, protocol: dict) -> dict:
    panel_path = resolve(protocol["pinned_inputs"]["R37_panel"]["path"])
    summary_path = resolve(protocol["pinned_inputs"]["R37_summary"]["path"])
    freeze_path = resolve(protocol["pinned_inputs"]["executor_freeze"]["path"])
    panel = json.loads(panel_path.read_text())
    parent = json.loads(summary_path.read_text())
    checks = {
        "five_R37_tasks": len(panel["tasks"]) == 5 == int(
            protocol["execution"]["tasks"]
        ),
        "five_R37_episodes_per_task": int(parent["episodes_per_task"])
        == int(protocol["execution"]["episodes_per_task"]) == 5,
        "R37_reset_seeds_are_available": all(
            "reset_seed" in episode
            for row in parent["rows"] for episode in row["episodes"]
        ),
        "R37_native_rows_absent": panel["native_ogbench_task_rows_loaded"] is False,
        "R37_sealed_hidden_absent": panel["sealed_hidden_goal_panel_loaded"] is False,
        "executor_freeze_argument_matches_pin": args.executor_freeze.resolve()
        == freeze_path.resolve(),
        "task_reward_absent": protocol["execution"]["task_reward_used"] is False,
        "planner_absent": protocol["controller"]["planner_used"] is False,
        "full_goal_observation_absent": protocol["controller"][
            "full_validation_goal_observation_used"
        ] is False,
    }
    report = {
        "schema_version": 1,
        "evaluation_revision": EVALUATION_REVISION,
        "claim_level": protocol["claim_level"],
        "declared_deviations": protocol["declared_deviations"],
        "oracle_inputs": protocol["oracle_inputs"],
        "checks": checks,
        "passed": all(checks.values()),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / "preflight.json", report)
    if not report["passed"]:
        raise RuntimeError(f"R38 preflight failed: {checks}")
    return report


def evaluate_episode(
    protocol: dict,
    executor,
    env,
    geodesic,
    start: np.ndarray,
    goal: np.ndarray,
    seed: int,
) -> dict:
    np.random.seed(int(seed))
    state = env.reset_xy(start, seed)
    executor.reset_seed(seed)
    radius = float(protocol["execution"]["success_radius_m_evaluator_only"])
    initial_distance = float(np.linalg.norm(state[:2] - goal))
    closest = initial_distance
    success = initial_distance <= radius
    steps_to_goal = 0 if success else None
    commands = []
    for command_index in range(int(protocol["execution"]["commands_per_episode"])):
        if success:
            break
        command_start = state.copy()
        trajectory = env.execute(executor, state, goal)
        distance = np.linalg.norm(trajectory[1:, :2] - goal[None], axis=1)
        closest = min(closest, float(distance.min()))
        contact = np.flatnonzero(distance <= radius)
        if len(contact):
            local_steps = int(contact[0]) + 1
            endpoint = trajectory[local_steps]
            success = True
            steps_to_goal = command_index * 100 + local_steps
        else:
            local_steps = 100
            endpoint = trajectory[-1]
        commands.append({
            "command_index": int(command_index),
            "primitive_steps": int(local_steps),
            "start_xy": command_start[:2].tolist(),
            "command_xy": goal.tolist(),
            "endpoint_xy": endpoint[:2].tolist(),
            "minimum_goal_distance_m": float(distance[:local_steps].min()),
            "contact": bool(len(contact)),
        })
        state = trajectory[-1]
    progress = r37.annotate_progress(commands, geodesic, goal)
    return {
        "controller": "direct_goal_through_TF_SN_synthetic_XY_command_interface",
        "reset_seed": int(seed),
        "success": bool(success),
        "initial_distance_m": initial_distance,
        "minimum_distance_m": float(closest),
        "primitive_steps_to_goal": steps_to_goal,
        "commands_executed": len(commands),
        **progress,
        "commands": commands,
    }


def diagnostic_reading(direct_xy: float, r36_rate: float, full_rate: float) -> str:
    distance_to_full = abs(float(direct_xy) - float(full_rate))
    distance_to_r36 = abs(float(direct_xy) - float(r36_rate))
    if np.isclose(distance_to_full, distance_to_r36, rtol=0.0, atol=1e-12):
        return "inconclusive_equal_distance"
    if distance_to_full < distance_to_r36:
        return "routing_dominant"
    if distance_to_r36 < distance_to_full:
        return "synthetic_XY_goal_interface_dominant"
    raise AssertionError("unreachable R38 diagnostic comparison")


def evaluate(args: argparse.Namespace) -> dict:
    protocol = load_protocol(args.protocol)
    integrity_report(args, protocol)
    summary_path = args.output / "summary.json"
    if summary_path.is_file():
        saved = json.loads(summary_path.read_text())
        if saved.get("evaluation_revision") != EVALUATION_REVISION:
            raise RuntimeError("saved R38 summary has another revision")
        print(json.dumps(saved, indent=2, sort_keys=True))
        return saved

    panel = json.loads(resolve(
        protocol["pinned_inputs"]["R37_panel"]["path"]
    ).read_text())
    parent = json.loads(resolve(
        protocol["pinned_inputs"]["R37_summary"]["path"]
    ).read_text())
    parent_by_task = {int(row["task_id"]): row for row in parent["rows"]}
    freeze = json.loads(args.executor_freeze.read_text())
    record = resolve(freeze["executor_record"])
    executor = r37.r36.r29.OfficialCRLExecutor(
        record,
        args.train_dataset,
        freeze["checkpoint_sha256"],
        seed=0,
    )
    env = r37.r36.r29.RewardFreeLargeEnv()
    geodesic = r37.r34.MazeVisibilityGeodesic(env.native)
    rows = []
    try:
        for task in panel["tasks"]:
            task_id = int(task["task_id"])
            task_path = args.output / f"task_{task_id:03d}.json"
            if task_path.is_file():
                row = json.loads(task_path.read_text())
                if row.get("evaluation_revision") != EVALUATION_REVISION:
                    raise RuntimeError("saved R38 task has another revision")
                rows.append(row)
                continue
            start = np.asarray(task["start_xy"], np.float32)
            goal = np.asarray(task["goal_xy"], np.float32)
            parent_task = parent_by_task[task_id]
            episodes = []
            for parent_episode in parent_task["episodes"]:
                seed = int(parent_episode["reset_seed"])
                replay = evaluate_episode(
                    protocol, executor, env, geodesic, start, goal, seed
                )
                episodes.append({
                    "episode": int(parent_episode["episode"]),
                    "reset_seed": seed,
                    "direct_xy": replay,
                    "R36_success": bool(parent_episode["r36"]["success"]),
                    "direct_full_goal_success": bool(
                        parent_episode["direct_crl"]["success"]
                    ),
                })
            row = {
                "schema_version": 1,
                "evaluation_revision": EVALUATION_REVISION,
                **task,
                "episodes": episodes,
                "direct_xy_success_rate": float(np.mean([
                    episode["direct_xy"]["success"] for episode in episodes
                ])),
                "R36_success_rate": float(np.mean([
                    episode["R36_success"] for episode in episodes
                ])),
                "direct_full_goal_success_rate": float(np.mean([
                    episode["direct_full_goal_success"] for episode in episodes
                ])),
            }
            atomic_json(task_path, row)
            rows.append(row)
            print(
                f"R38 task={task_id + 1}/{len(panel['tasks'])} "
                f"XY={row['direct_xy_success_rate']:.3f} "
                f"R36={row['R36_success_rate']:.3f} "
                f"full={row['direct_full_goal_success_rate']:.3f}",
                flush=True,
            )
    finally:
        env.close()

    episodes = [episode for row in rows for episode in row["episodes"]]
    direct_xy_rate = float(np.mean([
        episode["direct_xy"]["success"] for episode in episodes
    ]))
    r36_rate = float(parent["R36"]["success_rate"])
    full_rate = float(parent["direct_CRL"]["success_rate"])
    progress = [
        episode["direct_xy"]["geodesic_progress_per_100_steps_m"]
        for episode in episodes
        if episode["direct_xy"]["geodesic_progress_per_100_steps_m"] is not None
    ]
    reading = diagnostic_reading(direct_xy_rate, r36_rate, full_rate)
    checks = {
        "twenty_five_exact_R37_seed_replays": len(episodes) == 25,
        "all_reset_seeds_match_R37": all(
            episode["reset_seed"] == episode["direct_xy"]["reset_seed"]
            for episode in episodes
        ),
        "no_planner": protocol["controller"]["planner_used"] is False,
        "no_full_goal_observation": protocol["controller"][
            "full_validation_goal_observation_used"
        ] is False,
    }
    payload = {
        "schema_version": 1,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": r37.r36.r29.sha256(args.protocol),
        "evaluation_revision": EVALUATION_REVISION,
        "claim_level": protocol["claim_level"],
        "declared_deviations": protocol["declared_deviations"],
        "oracle_inputs": protocol["oracle_inputs"],
        "tasks": len(rows),
        "episodes": len(episodes),
        "direct_XY_success_rate": direct_xy_rate,
        "R36_success_rate": r36_rate,
        "direct_full_goal_success_rate": full_rate,
        "direct_XY_mean_geodesic_progress_per_100_steps_m": float(np.mean(progress)),
        "full_minus_XY_success_rate": float(full_rate - direct_xy_rate),
        "XY_minus_R36_success_rate": float(direct_xy_rate - r36_rate),
        "absolute_distance_XY_to_full": abs(direct_xy_rate - full_rate),
        "absolute_distance_XY_to_R36": abs(direct_xy_rate - r36_rate),
        "predeclared_diagnostic_reading": reading,
        "checks": checks,
        "passed": all(checks.values()),
        "native_ogbench_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
        "environment_reward_consumed": False,
        "task_gradient_updates": 0,
        "rows": rows,
    }
    atomic_json(summary_path, payload)
    print(json.dumps({
        key: payload[key] for key in (
            "direct_XY_success_rate",
            "R36_success_rate",
            "direct_full_goal_success_rate",
            "direct_XY_mean_geodesic_progress_per_100_steps_m",
            "full_minus_XY_success_rate",
            "XY_minus_R36_success_rate",
            "predeclared_diagnostic_reading",
            "passed",
        )
    }, indent=2, sort_keys=True))
    return payload


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser()
    value.add_argument("--protocol", type=Path, default=PROTOCOL)
    value.add_argument("--executor-freeze", type=Path, required=True)
    value.add_argument("--train-dataset", type=Path, required=True)
    value.add_argument("--output", type=Path, required=True)
    return value


def main() -> None:
    evaluate(parser().parse_args())


if __name__ == "__main__":
    main()
