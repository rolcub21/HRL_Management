#!/usr/bin/env python3
"""Fresh paired R36-versus-direct-CRL long-route development stress test."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    first_arrival_router_r36 as r36,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    router_efficiency_r34 as r34,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_bootstrap import (
    atomic_json,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = HERE / "LONG_ROUTE_PAIRED_PROTOCOL_R37.json"
EVALUATION_REVISION = "tfsn_ogbench_antmaze_large_long_route_paired_r37"
METHOD_REVISION = r36.METHOD_REVISION


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_protocol(path: Path = PROTOCOL) -> dict:
    value = json.loads(Path(path).read_text())
    expected = {
        "protocol_id": EVALUATION_REVISION,
        "evaluation_revision": EVALUATION_REVISION,
        "method_revision_under_test": METHOD_REVISION,
        "base_preparation_revision": (
            "tfsn_frozen_r74_ogbench_antmaze_large_preparation_r23"
        ),
        "native_task_rows_loaded_by_r37": False,
        "sealed_hidden_goal_panel_loaded_by_r37": False,
    }
    for key, item in expected.items():
        if value.get(key) != item:
            raise RuntimeError(f"R37 protocol has another {key}")
    execution = value["execution"]
    if int(execution["commands_per_episode"]) != (
        int(execution["primitive_steps_per_episode"])
        // int(execution["fixed_command_duration"])
    ):
        raise RuntimeError("R37 horizon is not T/tau")
    if execution["online_correction_scope"] != "reset_every_physical_episode":
        raise RuntimeError("R37 online correction scope changed")
    if bool(execution["success_radius_read_by_planner"]):
        raise RuntimeError("R37 success radius became a planner input")
    reference = resolve(value["method_reference"])
    if r36.r29.sha256(reference) != value["method_reference_sha256"]:
        raise RuntimeError("R37 method reference changed")
    return value


def _excluded_rows(protocol: dict) -> tuple[set[int], list[dict]]:
    excluded: set[int] = set()
    records = []
    for contract in protocol["panel"]["excluded_panels"]:
        path = resolve(contract["path"])
        if r36.r29.sha256(path) != contract["sha256"]:
            raise RuntimeError(f"R37 excluded panel changed: {path}")
        panel = json.loads(path.read_text())
        if panel.get("native_ogbench_task_rows_loaded"):
            raise RuntimeError("R37 excluded panel contains native task rows")
        for task in panel["tasks"]:
            excluded.add(int(task["start_validation_index"]))
            excluded.add(int(task["goal_validation_index"]))
        records.append({
            "path": str(path.resolve()),
            "sha256": contract["sha256"],
            "excluded_selected_rows": int(2 * len(panel["tasks"])),
        })
    return excluded, records


def select_long_route_pairs(
    observations: np.ndarray,
    excluded: set[int],
    geodesic,
    *,
    seed: int,
    candidate_pairs: int,
    euclidean_shortlist: int,
    tasks: int,
) -> list[dict]:
    """Apply the frozen, outcome-free R37 panel-selection rule."""
    observations = np.asarray(observations, np.float32)
    if observations.ndim != 2 or observations.shape[1] < 2:
        raise ValueError("R37 validation observations have another shape")
    allowed = np.setdiff1d(
        np.arange(len(observations), dtype=np.int64),
        np.asarray(sorted(excluded), np.int64),
        assume_unique=True,
    )
    required = 2 * int(candidate_pairs)
    if required > len(allowed):
        raise ValueError("R37 panel draw exceeds the unconsumed validation rows")
    if not 0 < int(tasks) <= int(euclidean_shortlist) <= int(candidate_pairs):
        raise ValueError("R37 panel counts are inconsistent")
    rng = np.random.default_rng(int(seed))
    selected = rng.choice(allowed, size=required, replace=False)
    start_index = selected[:candidate_pairs]
    goal_index = selected[candidate_pairs:]
    start_xy = observations[start_index, :2]
    goal_xy = observations[goal_index, :2]
    euclidean = np.linalg.norm(goal_xy - start_xy, axis=1)
    shortlist = np.argsort(-euclidean, kind="stable")[:euclidean_shortlist]
    geodesic_distance = np.asarray([
        float(geodesic.distance(start_xy[index][None], goal_xy[index])[0])
        for index in shortlist
    ], np.float64)
    order = np.argsort(-geodesic_distance, kind="stable")[:tasks]
    rows = []
    for task_id, local_index in enumerate(order):
        candidate_index = int(shortlist[int(local_index)])
        rows.append({
            "task_id": int(task_id),
            "candidate_pair_index": candidate_index,
            "start_validation_index": int(start_index[candidate_index]),
            "goal_validation_index": int(goal_index[candidate_index]),
            "start_xy": start_xy[candidate_index].tolist(),
            "goal_xy": goal_xy[candidate_index].tolist(),
            "euclidean_distance_m": float(euclidean[candidate_index]),
            "geometry_only_maze_geodesic_m": float(
                geodesic_distance[int(local_index)]
            ),
        })
    return rows


def freeze_panel(args: argparse.Namespace) -> dict:
    protocol = load_protocol(args.protocol)
    contract = protocol["panel"]
    if r36.r29.sha256(args.validation_dataset) != contract[
        "validation_dataset_sha256"
    ]:
        raise RuntimeError("R37 validation dataset changed")
    excluded, excluded_records = _excluded_rows(protocol)
    with np.load(args.validation_dataset, allow_pickle=False) as stored:
        observations = np.asarray(stored["observations"], np.float32)
    env = r36.r29.RewardFreeLargeEnv()
    try:
        geodesic = r34.MazeVisibilityGeodesic(env.native)
        rows = select_long_route_pairs(
            observations,
            excluded,
            geodesic,
            seed=int(contract["selection_seed"]),
            candidate_pairs=int(contract["candidate_pairs"]),
            euclidean_shortlist=int(contract["euclidean_shortlist"]),
            tasks=int(contract["tasks"]),
        )
    finally:
        env.close()
    payload = {
        "schema_version": 1,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": r36.r29.sha256(args.protocol),
        "evaluation_revision": EVALUATION_REVISION,
        "method_revision_under_test": METHOD_REVISION,
        "claim_level": protocol["claim_level"],
        "selection_seed": int(contract["selection_seed"]),
        "selection_rule": contract["selection_rule"],
        "candidate_pairs": int(contract["candidate_pairs"]),
        "euclidean_shortlist": int(contract["euclidean_shortlist"]),
        "excluded_panels": excluded_records,
        "excluded_validation_rows": int(len(excluded)),
        "validation_dataset": str(args.validation_dataset.resolve()),
        "validation_dataset_sha256": r36.r29.sha256(args.validation_dataset),
        "maze_geometry_role": "panel_selection_and_posthoc_diagnostic_only",
        "native_ogbench_task_rows_loaded": False,
        "native_ogbench_evaluation_goals_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "outcomes_observed_during_selection": False,
        "tasks": rows,
    }
    if args.panel.is_file():
        saved = json.loads(args.panel.read_text())
        if saved != payload:
            raise RuntimeError("frozen R37 panel differs from deterministic draw")
    else:
        atomic_json(args.panel, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def load_panel(args: argparse.Namespace, protocol: dict) -> dict:
    if not args.panel.is_file():
        raise FileNotFoundError("freeze the R37 panel before audit or evaluation")
    panel = json.loads(args.panel.read_text())
    checks = {
        "protocol_hash": panel.get("protocol_sha256")
        == r36.r29.sha256(args.protocol),
        "method_revision": panel.get("method_revision_under_test")
        == METHOD_REVISION,
        "tasks": len(panel.get("tasks", [])) == int(protocol["panel"]["tasks"]),
        "native_rows_absent": panel.get("native_ogbench_task_rows_loaded") is False,
        "native_goals_absent": panel.get(
            "native_ogbench_evaluation_goals_loaded"
        ) is False,
        "sealed_hidden_absent": panel.get("sealed_hidden_goal_panel_loaded") is False,
        "selection_outcome_free": panel.get("outcomes_observed_during_selection")
        is False,
    }
    if not all(checks.values()):
        raise RuntimeError(f"R37 panel contract failed: {checks}")
    return panel


def audit(args: argparse.Namespace) -> dict:
    protocol = load_protocol(args.protocol)
    panel = load_panel(args, protocol)
    artifact = r36.r29.paths(args.preparation, "final")
    required = {
        "method_reference": resolve(protocol["method_reference"]),
        "R36_protocol": resolve(protocol["pinned_artifacts"]["R36_protocol"]["path"]),
        "executor_freeze": args.executor_freeze,
        "preparation_final_audit": resolve(
            protocol["pinned_artifacts"]["preparation_seed0_final_audit"]["path"]
        ),
        "recorded_graph": artifact["graph"],
        "consequence": artifact["consequence"],
        "mobility": artifact["runtime"] / "planner/mobility.pt",
        "bridges": artifact["runtime"] / "planner/bridges.npz",
        "validation_dataset": args.validation_dataset,
        "panel": args.panel,
    }
    pinned = protocol["pinned_artifacts"]
    checks = {
        "required_files_exist": all(path.is_file() for path in required.values()),
        "R36_protocol_hash_matches": r36.r29.sha256(required["R36_protocol"])
        == pinned["R36_protocol"]["sha256"],
        "executor_freeze_hash_matches": r36.r29.sha256(args.executor_freeze)
        == pinned["executor_freeze"]["sha256"],
        "preparation_audit_hash_matches": r36.r29.sha256(
            required["preparation_final_audit"]
        ) == pinned["preparation_seed0_final_audit"]["sha256"],
        "validation_dataset_hash_matches": r36.r29.sha256(args.validation_dataset)
        == protocol["panel"]["validation_dataset_sha256"],
        "fresh_tasks_do_not_reuse_consumed_rows": True,
        "paired_reset_seeds": protocol["execution"]["paired_reset_seeds"] is True,
        "corrections_reset_each_episode": protocol["execution"][
            "online_correction_scope"
        ] == "reset_every_physical_episode",
        "direct_controller_has_no_planner": protocol["direct_controller"][
            "planner_used"
        ] is False,
        "native_rows_not_loaded": panel["native_ogbench_task_rows_loaded"] is False,
        "sealed_hidden_panel_not_loaded": panel["sealed_hidden_goal_panel_loaded"]
        is False,
        "maze_geometry_not_a_controller_input": protocol["unchanged_components"][
            "maze_geometry_planner_role"
        ] == "none",
        "task_reward_absent": protocol["execution"]["task_reward_used"] is False,
    }
    excluded, _records = _excluded_rows(protocol)
    selected = {
        int(index)
        for task in panel["tasks"]
        for index in (
            task["start_validation_index"], task["goal_validation_index"]
        )
    }
    checks["fresh_tasks_do_not_reuse_consumed_rows"] = not bool(selected & excluded)
    report = {
        "schema_version": 1,
        "evaluation_revision": EVALUATION_REVISION,
        "method_revision_under_test": METHOD_REVISION,
        "claim_level": protocol["claim_level"],
        "declared_deviations": protocol["declared_deviations"],
        "oracle_inputs": protocol["oracle_inputs"],
        "panel": str(args.panel.resolve()),
        "panel_sha256": r36.r29.sha256(args.panel),
        "required_files": {
            name: {"path": str(path), "exists": path.is_file()}
            for name, path in required.items()
        },
        "checks": checks,
        "passed": all(checks.values()),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / "preflight.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        raise RuntimeError(f"R37 preflight failed: {checks}")
    return report


def reset_seed(base: int, task_id: int, episode: int) -> int:
    return int(base) + 100_003 * int(task_id) + int(episode)


def annotate_progress(commands: list[dict], geodesic, goal: np.ndarray) -> dict:
    if not commands:
        return {
            "signed_geodesic_progress_m": 0.0,
            "geodesic_progress_per_100_steps_m": None,
            "negative_progress_command_fraction": None,
        }
    starts = np.asarray([row["start_xy"] for row in commands], np.float64)
    endpoints = np.asarray([row["endpoint_xy"] for row in commands], np.float64)
    distances = geodesic.distance(np.concatenate((starts, endpoints)), goal)
    start_distance = distances[:len(commands)]
    endpoint_distance = distances[len(commands):]
    progress = start_distance - endpoint_distance
    for index, row in enumerate(commands):
        row.update({
            "start_geodesic_m": float(start_distance[index]),
            "endpoint_geodesic_m": float(endpoint_distance[index]),
            "signed_geodesic_progress_m": float(progress[index]),
        })
    steps = int(sum(int(row["primitive_steps"]) for row in commands))
    return {
        "signed_geodesic_progress_m": float(progress.sum()),
        "geodesic_progress_per_100_steps_m": (
            float(progress.sum() / (steps / 100.0)) if steps else None
        ),
        "negative_progress_command_fraction": float(np.mean(progress < 0.0)),
    }


def evaluate_r36_episode(
    protocol: dict,
    planner,
    executor,
    env,
    geodesic,
    start: np.ndarray,
    goal: np.ndarray,
    seed: int,
) -> tuple[dict, np.ndarray]:
    np.random.seed(int(seed))
    state = env.reset_xy(start, seed)
    initial_state = state.copy()
    executor.reset_seed(seed)
    planner.rng = np.random.default_rng(seed)
    planner.seed = int(seed)
    planner.goal_key = None
    planner.reset_online_correction_task()
    fields = r36.r29.r56.R56SuppliedGoalField(float(r36.r29.r48.SIGMA), goal)
    online_states: list[np.ndarray] = []
    memory = [state.copy()]
    commands = []
    radius = float(protocol["execution"]["success_radius_m_evaluator_only"])
    initial_distance = float(np.linalg.norm(state[:2] - goal))
    closest = initial_distance
    success = initial_distance <= radius
    steps_to_goal = 0 if success else None
    for command_index in range(int(protocol["execution"]["commands_per_episode"])):
        if success:
            break
        command_start = state.copy()
        command, diagnostic = planner.choose(
            state, command_index, fields, online_states, [memory]
        )
        trajectory = env.execute(executor, state, command)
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
            "command_xy": np.asarray(command, np.float32).tolist(),
            "selected_destination_xy": diagnostic[
                "selected_link_destination_xy"
            ],
            "selected_score": float(diagnostic["selected_score"]),
            "endpoint_xy": endpoint[:2].tolist(),
            "minimum_goal_distance_m": float(distance[:local_steps].min()),
            "contact": bool(len(contact)),
        })
        for next_state in trajectory[1:]:
            online_states.append(next_state.copy())
            memory.append(next_state.copy())
        state = trajectory[-1]
    if not success:
        planner._ingest_pending(online_states)
    progress = annotate_progress(commands, geodesic, goal)
    result = {
        "controller": "R36_bounded_first_arrival_router",
        "reset_seed": int(seed),
        "success": bool(success),
        "initial_distance_m": initial_distance,
        "minimum_distance_m": float(closest),
        "primitive_steps_to_goal": steps_to_goal,
        "commands_executed": len(commands),
        "selected_score_minimum": float(min(
            (row["selected_score"] for row in commands), default=0.0
        )),
        "selected_score_maximum": float(max(
            (row["selected_score"] for row in commands), default=0.0
        )),
        "value_table_minimum": float(planner.values.min()),
        "value_table_maximum": float(planner.values.max()),
        "online_destination_arrival_observations": int(
            len(planner.online_outcomes)
        ),
        "online_destination_arrival_rate": (
            float(np.mean(planner.online_outcomes))
            if planner.online_outcomes else None
        ),
        **progress,
        "commands": commands,
    }
    return result, initial_state


def evaluate_direct_episode(
    protocol: dict,
    executor,
    env,
    geodesic,
    start: np.ndarray,
    goal: np.ndarray,
    goal_observation: np.ndarray,
    seed: int,
) -> tuple[dict, np.ndarray]:
    np.random.seed(int(seed))
    state = env.reset_xy(start, seed)
    initial_state = state.copy()
    executor.reset_seed(seed)
    executor.begin_native_goal(goal_observation)
    env.native.set_goal(goal_xy=goal)
    radius = float(protocol["execution"]["success_radius_m_evaluator_only"])
    initial_distance = float(np.linalg.norm(state[:2] - goal))
    closest = initial_distance
    success = initial_distance <= radius
    steps_to_goal = 0 if success else None
    commands = []
    horizon = int(protocol["execution"]["primitive_steps_per_episode"])
    chunk_start = state.copy()
    chunk_steps = 0
    chunk_minimum = initial_distance
    for step in range(horizon):
        if success:
            break
        action = executor.action(state, goal)
        observation, _reward, terminated, truncated, _info = env.env.step(action)
        state = np.asarray(observation, np.float32)
        if terminated or truncated:
            raise RuntimeError("R37 direct environment ended before its horizon")
        distance = float(np.linalg.norm(state[:2] - goal))
        closest = min(closest, distance)
        chunk_minimum = min(chunk_minimum, distance)
        chunk_steps += 1
        success = distance <= radius
        if success:
            steps_to_goal = step + 1
        if chunk_steps == int(protocol["execution"]["fixed_command_duration"]) or success:
            commands.append({
                "command_index": int(len(commands)),
                "primitive_steps": int(chunk_steps),
                "start_xy": chunk_start[:2].tolist(),
                "command_xy": goal.tolist(),
                "endpoint_xy": state[:2].tolist(),
                "minimum_goal_distance_m": float(chunk_minimum),
                "contact": bool(success),
            })
            chunk_start = state.copy()
            chunk_steps = 0
            chunk_minimum = distance
    progress = annotate_progress(commands, geodesic, goal)
    result = {
        "controller": "direct_official_CRL_full_validation_goal_observation",
        "reset_seed": int(seed),
        "success": bool(success),
        "initial_distance_m": initial_distance,
        "minimum_distance_m": float(closest),
        "primitive_steps_to_goal": steps_to_goal,
        "commands_executed": len(commands),
        **progress,
        "commands": commands,
    }
    return result, initial_state


def controller_summary(rows: list[dict], key: str) -> dict:
    episodes = [episode[key] for row in rows for episode in row["episodes"]]
    rates = [
        episode["geodesic_progress_per_100_steps_m"]
        for episode in episodes
        if episode["geodesic_progress_per_100_steps_m"] is not None
    ]
    return {
        "episodes": len(episodes),
        "success_rate": float(np.mean([row["success"] for row in episodes])),
        "mean_minimum_distance_m": float(np.mean([
            row["minimum_distance_m"] for row in episodes
        ])),
        "mean_geodesic_progress_per_100_steps_m": (
            float(np.mean(rates)) if rates else None
        ),
        "negative_progress_command_fraction": float(np.mean([
            command["signed_geodesic_progress_m"] < 0.0
            for episode in episodes for command in episode["commands"]
        ])),
        "success_rate_by_task": {
            str(row["task_id"]): float(np.mean([
                episode[key]["success"] for episode in row["episodes"]
            ]))
            for row in rows
        },
    }


def evaluate(args: argparse.Namespace) -> dict:
    protocol = load_protocol(args.protocol)
    audit(args)
    panel = load_panel(args, protocol)
    summary_path = args.output / "summary.json"
    if summary_path.is_file():
        saved = json.loads(summary_path.read_text())
        if saved.get("evaluation_revision") != EVALUATION_REVISION:
            raise RuntimeError("saved R37 summary has another revision")
        print(json.dumps(saved, indent=2, sort_keys=True))
        return saved
    with np.load(args.validation_dataset, allow_pickle=False) as stored:
        observations = np.asarray(stored["observations"], np.float32)
    planner, executor, env, consequence = r36.r29.load_runtime(
        args,
        protocol,
        planner_class=r36.FirstArrivalDestinationPlanner,
        method_revision=METHOD_REVISION,
        planner_name=r36.FirstArrivalDestinationPlanner.planner_name,
    )
    geodesic = r34.MazeVisibilityGeodesic(env.native)
    rows = []
    try:
        for task in panel["tasks"]:
            task_path = args.output / f"task_{int(task['task_id']):03d}.json"
            if task_path.is_file():
                row = json.loads(task_path.read_text())
                if row.get("evaluation_revision") != EVALUATION_REVISION:
                    raise RuntimeError("saved R37 task has another revision")
                rows.append(row)
                continue
            start = np.asarray(task["start_xy"], np.float32)
            goal = np.asarray(task["goal_xy"], np.float32)
            goal_observation = observations[int(task["goal_validation_index"])]
            episodes = []
            for episode in range(int(protocol["panel"]["episodes_per_task"])):
                seed = reset_seed(
                    int(protocol["execution"]["evaluation_seed"]),
                    int(task["task_id"]),
                    episode,
                )
                routed, routed_start = evaluate_r36_episode(
                    protocol, planner, executor, env, geodesic,
                    start, goal, seed,
                )
                direct, direct_start = evaluate_direct_episode(
                    protocol, executor, env, geodesic,
                    start, goal, goal_observation, seed,
                )
                if not np.allclose(
                    routed_start, direct_start, rtol=0.0, atol=1e-7
                ):
                    raise RuntimeError("paired R37 controller resets differ")
                episodes.append({
                    "episode": int(episode),
                    "reset_seed": int(seed),
                    "initial_states_match": True,
                    "r36": routed,
                    "direct_crl": direct,
                    "paired_outcome": (
                        "both_success"
                        if routed["success"] and direct["success"]
                        else "r36_only"
                        if routed["success"]
                        else "direct_only"
                        if direct["success"]
                        else "both_fail"
                    ),
                })
            row = {
                "schema_version": 1,
                "evaluation_revision": EVALUATION_REVISION,
                "method_revision_under_test": METHOD_REVISION,
                **task,
                "episodes": episodes,
                "r36_success_rate": float(np.mean([
                    item["r36"]["success"] for item in episodes
                ])),
                "direct_crl_success_rate": float(np.mean([
                    item["direct_crl"]["success"] for item in episodes
                ])),
            }
            atomic_json(task_path, row)
            rows.append(row)
            print(
                f"R37 task={int(task['task_id']) + 1}/{len(panel['tasks'])} "
                f"R36={row['r36_success_rate']:.3f} "
                f"direct={row['direct_crl_success_rate']:.3f}",
                flush=True,
            )
    finally:
        env.close()

    routed = controller_summary(rows, "r36")
    direct = controller_summary(rows, "direct_crl")
    paired = [episode for row in rows for episode in row["episodes"]]
    selected_max = max(
        episode["r36"]["selected_score_maximum"] for episode in paired
    )
    value_max = max(episode["r36"]["value_table_maximum"] for episode in paired)
    checks = {
        "R36_success_rate_not_below_direct_CRL": (
            routed["success_rate"] >= direct["success_rate"]
        ),
        "R36_selected_scores_bounded_by_one": selected_max <= 1.0 + 1e-6,
        "R36_value_tables_bounded_by_one": value_max <= 1.0 + 1e-6,
        "every_episode_has_identical_paired_reset": all(
            episode["initial_states_match"] for episode in paired
        ),
    }
    payload = {
        "schema_version": 1,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": r36.r29.sha256(args.protocol),
        "panel": str(args.panel.resolve()),
        "panel_sha256": r36.r29.sha256(args.panel),
        "evaluation_revision": EVALUATION_REVISION,
        "method_revision_under_test": METHOD_REVISION,
        "claim_level": protocol["claim_level"],
        "declared_deviations": protocol["declared_deviations"],
        "oracle_inputs": protocol["oracle_inputs"],
        "tasks": len(rows),
        "episodes_per_task": int(protocol["panel"]["episodes_per_task"]),
        "commands_per_episode": int(protocol["execution"]["commands_per_episode"]),
        "landing_sigma_m": float(consequence["landing_sigma_m"]),
        "success_radius_m_evaluator_only": float(
            protocol["execution"]["success_radius_m_evaluator_only"]
        ),
        "online_correction_scope": protocol["execution"][
            "online_correction_scope"
        ],
        "R36": routed,
        "direct_CRL": direct,
        "paired_outcomes": {
            outcome: int(sum(
                episode["paired_outcome"] == outcome for episode in paired
            ))
            for outcome in ("both_success", "r36_only", "direct_only", "both_fail")
        },
        "R36_selected_score_maximum": float(selected_max),
        "R36_value_table_maximum": float(value_max),
        "checks": checks,
        "passed": all(checks.values()),
        "maze_geometry_role": "panel_selection_and_posthoc_diagnostic_only",
        "native_ogbench_task_rows_loaded": False,
        "native_ogbench_evaluation_goals_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
        "environment_reward_consumed": False,
        "task_gradient_updates": 0,
        "rows": rows,
    }
    atomic_json(summary_path, payload)
    print(json.dumps({
        "tasks": payload["tasks"],
        "episodes_per_task": payload["episodes_per_task"],
        "R36_success_rate": routed["success_rate"],
        "direct_CRL_success_rate": direct["success_rate"],
        "R36_progress_per_100_steps_m": routed[
            "mean_geodesic_progress_per_100_steps_m"
        ],
        "direct_CRL_progress_per_100_steps_m": direct[
            "mean_geodesic_progress_per_100_steps_m"
        ],
        "paired_outcomes": payload["paired_outcomes"],
        "passed": payload["passed"],
    }, indent=2, sort_keys=True))
    return payload


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser()
    value.add_argument("command", choices=("freeze-panel", "audit", "evaluate"))
    value.add_argument("--protocol", type=Path, default=PROTOCOL)
    value.add_argument("--preparation", type=Path, required=True)
    value.add_argument("--executor-freeze", type=Path, required=True)
    value.add_argument("--train-dataset", type=Path, required=True)
    value.add_argument("--validation-dataset", type=Path, required=True)
    value.add_argument("--panel", type=Path, required=True)
    value.add_argument("--output", type=Path, required=True)
    value.add_argument("--device", default="cuda")
    return value


def main() -> None:
    args = parser().parse_args()
    if args.command == "freeze-panel":
        freeze_panel(args)
    elif args.command == "audit":
        audit(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
