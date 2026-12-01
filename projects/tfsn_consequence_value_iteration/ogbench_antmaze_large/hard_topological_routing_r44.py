#!/usr/bin/env python3
"""Hard self-drawn terminal-cell routing panel for frozen R40."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    first_arrival_router_r36 as r36,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    long_route_paired_r37 as r37,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    paired_routing_panel_r41 as r41,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    stochastic_landing_router_r39 as r39,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    stochastic_landing_router_r40 as r40,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_bootstrap import (
    atomic_json,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = HERE / "HARD_TOPOLOGICAL_ROUTING_PROTOCOL_R44.json"
EVALUATION_REVISION = "tfsn_ogbench_antmaze_large_hard_topological_routing_r44"
METHOD_REVISION = r40.METHOD_REVISION


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_protocol(path: Path = PROTOCOL) -> dict:
    value = json.loads(Path(path).read_text())
    expected = {
        "protocol_id": EVALUATION_REVISION,
        "evaluation_revision": EVALUATION_REVISION,
        "method_revision_under_test": METHOD_REVISION,
        "native_task_rows_loaded_by_r44": False,
        "native_task_coordinates_loaded_by_r44": False,
        "sealed_hidden_goal_panel_loaded_by_r44": False,
    }
    for key, item in expected.items():
        if value.get(key) != item:
            raise RuntimeError(f"R44 protocol has another {key}")
    panel = value["panel"]
    if int(panel["tasks"]) != (
        int(panel["base_routes"]) * int(panel["directions_per_base_route"])
    ):
        raise RuntimeError("R44 base routes and directions do not produce 40 tasks")
    execution = value["execution"]
    if int(execution["commands_per_episode"]) != (
        int(execution["primitive_steps_per_episode"])
        // int(execution["fixed_command_duration"])
    ):
        raise RuntimeError("R44 horizon is not T/tau")
    if execution["online_correction_scope"] != "reset_every_physical_episode":
        raise RuntimeError("R44 online corrections are not episode independent")
    reference = resolve(value["method_reference"])
    if r39.sha256(reference) != value["method_reference_sha256"]:
        raise RuntimeError("R44 method reference changed")
    for item in value["pinned_artifacts"].values():
        pinned = resolve(item["path"])
        if r39.sha256(pinned) != item["sha256"]:
            raise RuntimeError(f"R44 pinned artifact changed: {pinned}")
    return value


def terminal_cells(maze: np.ndarray) -> list[dict]:
    """Return topology-defined terminal free cells without numeric cutoffs."""
    maze = np.asarray(maze)
    rows = []
    for row, column in np.argwhere(maze != 1):
        neighbors = []
        for delta_row, delta_column in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            next_row = int(row + delta_row)
            next_column = int(column + delta_column)
            if (
                0 <= next_row < maze.shape[0]
                and 0 <= next_column < maze.shape[1]
                and maze[next_row, next_column] != 1
            ):
                neighbors.append((delta_row, delta_column))
        kind = None
        if len(neighbors) == 1:
            kind = "dead_end"
        elif len(neighbors) == 2:
            first = np.asarray(neighbors[0], np.int64)
            second = np.asarray(neighbors[1], np.int64)
            if int(first @ second) == 0:
                kind = "corner"
        if kind is not None:
            rows.append({
                "ij": [int(row), int(column)],
                "topology": kind,
                "four_neighbor_degree": int(len(neighbors)),
            })
    return rows


def cell_center(native, ij: list[int]) -> np.ndarray:
    row, column = (int(value) for value in ij)
    return np.asarray(
        [
            column * float(native._maze_unit) - float(native._offset_x),
            row * float(native._maze_unit) - float(native._offset_y),
        ],
        np.float64,
    )


def select_hard_pairs(native, *, base_routes: int) -> tuple[list[dict], list[dict]]:
    cells = terminal_cells(np.asarray(native.maze_map))
    geometry = r41.RouteMetricGeometry(native)
    candidates = []
    for first in range(len(cells)):
        for second in range(first + 1, len(cells)):
            first_xy = cell_center(native, cells[first]["ij"])
            second_xy = cell_center(native, cells[second]["ij"])
            geodesic, turns = geometry.route_metrics(first_xy, second_xy)
            euclidean = float(np.linalg.norm(second_xy - first_xy))
            candidates.append({
                "terminal_cell_a": cells[first],
                "terminal_cell_b": cells[second],
                "cell_a_center_xy": first_xy.tolist(),
                "cell_b_center_xy": second_xy.tolist(),
                "euclidean_distance_m": euclidean,
                "geometry_only_maze_geodesic_m": float(geodesic),
                "geometry_only_detour_gap_m": float(geodesic - euclidean),
                "geometry_only_visibility_turns": int(turns),
            })
    candidates.sort(key=lambda row: (
        -row["geometry_only_detour_gap_m"],
        -row["geometry_only_visibility_turns"],
        -row["geometry_only_maze_geodesic_m"],
        row["terminal_cell_a"]["ij"],
        row["terminal_cell_b"]["ij"],
    ))
    selected = candidates[: int(base_routes)]
    tasks = []
    for base_route, route in enumerate(selected):
        endpoints = (
            (
                route["terminal_cell_a"], route["terminal_cell_b"],
                route["cell_a_center_xy"], route["cell_b_center_xy"],
                "a_to_b",
            ),
            (
                route["terminal_cell_b"], route["terminal_cell_a"],
                route["cell_b_center_xy"], route["cell_a_center_xy"],
                "b_to_a",
            ),
        )
        for start, goal, start_xy, goal_xy, direction in endpoints:
            tasks.append({
                "task_id": int(len(tasks)),
                "base_route": int(base_route),
                "direction": direction,
                "start_ij": list(start["ij"]),
                "goal_ij": list(goal["ij"]),
                "start_topology": start["topology"],
                "goal_topology": goal["topology"],
                "dead_end_involved": bool(
                    start["topology"] == "dead_end"
                    or goal["topology"] == "dead_end"
                ),
                "start_cell_center_xy": list(start_xy),
                "goal_cell_center_xy": list(goal_xy),
                "euclidean_distance_m": route["euclidean_distance_m"],
                "geometry_only_maze_geodesic_m": route[
                    "geometry_only_maze_geodesic_m"
                ],
                "geometry_only_detour_gap_m": route[
                    "geometry_only_detour_gap_m"
                ],
                "geometry_only_visibility_turns": route[
                    "geometry_only_visibility_turns"
                ],
            })
    return tasks, candidates


def freeze_panel(args) -> dict:
    protocol = load_protocol(args.protocol)
    contract = protocol["panel"]
    env = r36.r29.RewardFreeLargeEnv()
    try:
        tasks, candidates = select_hard_pairs(
            env.native, base_routes=int(contract["base_routes"])
        )
        terminal = terminal_cells(np.asarray(env.native.maze_map))
    finally:
        env.close()
    payload = {
        "schema_version": 1,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": r39.sha256(args.protocol),
        "evaluation_revision": EVALUATION_REVISION,
        "method_revision_under_test": METHOD_REVISION,
        "claim_level": protocol["claim_level"],
        "selection_rule": contract["selection_rule"],
        "endpoint_cell_definition": contract["endpoint_cell_definition"],
        "route_noise": contract["route_noise"],
        "terminal_cells": terminal,
        "terminal_cell_count": int(len(terminal)),
        "candidate_unordered_routes": int(len(candidates)),
        "base_routes": int(contract["base_routes"]),
        "directions_per_base_route": int(contract["directions_per_base_route"]),
        "maze_geometry_role": "panel_selection_and_posthoc_diagnostic_only",
        "native_ogbench_task_rows_loaded": False,
        "native_ogbench_task_coordinates_loaded": False,
        "native_ogbench_evaluation_goals_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "outcomes_observed_during_selection": False,
        "tasks": tasks,
    }
    if args.panel.is_file():
        saved = json.loads(args.panel.read_text())
        if saved != payload:
            raise RuntimeError("frozen R44 panel differs from deterministic draw")
    else:
        args.panel.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(args.panel, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def load_panel(args, protocol: dict) -> dict:
    if not args.panel.is_file():
        raise FileNotFoundError("freeze the R44 panel before audit or evaluation")
    panel = json.loads(args.panel.read_text())
    tasks = panel.get("tasks", [])
    routes: dict[int, list[dict]] = {}
    for task in tasks:
        routes.setdefault(int(task["base_route"]), []).append(task)
    checks = {
        "protocol_hash": panel.get("protocol_sha256")
        == r39.sha256(args.protocol),
        "method_revision": panel.get("method_revision_under_test")
        == METHOD_REVISION,
        "forty_tasks": len(tasks) == int(protocol["panel"]["tasks"]),
        "twenty_bidirectional_routes": len(routes) == 20
        and all(
            {row["direction"] for row in rows} == {"a_to_b", "b_to_a"}
            for rows in routes.values()
        ),
        "all_endpoints_are_topological_terminal_cells": all(
            row["start_topology"] in {"dead_end", "corner"}
            and row["goal_topology"] in {"dead_end", "corner"}
            for row in tasks
        ),
        "native_rows_absent": panel.get("native_ogbench_task_rows_loaded")
        is False,
        "native_coordinates_absent": panel.get(
            "native_ogbench_task_coordinates_loaded"
        ) is False,
        "sealed_hidden_absent": panel.get("sealed_hidden_goal_panel_loaded")
        is False,
        "selection_outcome_free": panel.get("outcomes_observed_during_selection")
        is False,
    }
    if not all(checks.values()):
        raise RuntimeError(f"R44 panel contract failed: {checks}")
    return panel


def audit(args) -> dict:
    protocol = load_protocol(args.protocol)
    panel = load_panel(args, protocol)
    r40_protocol = r40.load_protocol(args.r40_protocol)
    hidden = json.loads(resolve(
        protocol["pinned_artifacts"]["R43_hidden_regression"]["path"]
    ).read_text())
    checks = {
        "R40_protocol_argument_matches_pin": args.r40_protocol.resolve()
        == resolve(protocol["pinned_artifacts"]["R40_protocol"]["path"]).resolve(),
        "R40_adoption_argument_matches_pin": args.adoption.resolve()
        == resolve(
            protocol["pinned_artifacts"]["R40_transition_adoption"]["path"]
        ).resolve(),
        "R40_adoption_passed": json.loads(args.adoption.read_text()).get("passed")
        is True,
        "R40_revision_matches": r40_protocol["method_revision"] == METHOD_REVISION,
        "R43_hidden_regression_passed": hidden.get("acquired_tasks") == 5
        and hidden.get("posterior_collapse_count") == 0,
        "forty_tasks": len(panel["tasks"]) == 40,
        "four_episodes_per_task": int(protocol["panel"]["episodes_per_task"])
        == 4,
        "paired_seeds": protocol["execution"]["paired_reset_seeds"] is True,
        "corrections_reset_per_episode": protocol["execution"][
            "online_correction_scope"
        ] == "reset_every_physical_episode",
        "standard_OGBench_cell_noise": protocol["panel"]["route_noise"].startswith(
            "OGBench_standard_task_reset_noise"
        ),
        "native_rows_not_loaded": panel["native_ogbench_task_rows_loaded"]
        is False,
        "native_coordinates_not_loaded": panel[
            "native_ogbench_task_coordinates_loaded"
        ] is False,
        "sealed_hidden_not_loaded": panel["sealed_hidden_goal_panel_loaded"]
        is False,
        "task_reward_absent": protocol["execution"]["task_reward_used"] is False,
    }
    payload = {
        "schema_version": 1,
        "evaluation_revision": EVALUATION_REVISION,
        "method_revision_under_test": METHOD_REVISION,
        "claim_level": protocol["claim_level"],
        "declared_deviations": protocol["declared_deviations"],
        "oracle_inputs": protocol["oracle_inputs"],
        "panel": str(args.panel.resolve()),
        "panel_sha256": r39.sha256(args.panel),
        "checks": checks,
        "passed": all(checks.values()),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / "preflight.json", payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["passed"]:
        raise RuntimeError(f"R44 preflight failed: {checks}")
    return payload


def reset_self_drawn_task(env, task: dict, seed: int) -> tuple[np.ndarray, np.ndarray]:
    # OGBench's task-cell XY noise is drawn through NumPy's global RNG rather
    # than only Gymnasium's per-environment generator.  Seed both interfaces so
    # the routed and direct members of a pair receive the exact same draw.
    np.random.seed(int(seed))
    task_info = {
        "task_name": "tfsn_r44_self_drawn_terminal_cell_route",
        "init_ij": tuple(int(value) for value in task["start_ij"]),
        "goal_ij": tuple(int(value) for value in task["goal_ij"]),
    }
    observation, info = env.env.reset(
        seed=int(seed), options={"task_info": task_info}
    )
    state = np.asarray(observation, np.float32).reshape(29)
    goal = np.asarray(env.native.cur_goal_xy, np.float32).reshape(2)
    if "goal" not in info:
        raise RuntimeError("R44 self-drawn reset omitted its noisy goal")
    if not np.isfinite(state).all() or not np.isfinite(goal).all():
        raise RuntimeError("R44 self-drawn reset is non-finite")
    return state, goal


def routed_episode_from_reset(
    protocol: dict, planner, executor, env, geodesic, state, goal, seed
) -> dict:
    state = np.asarray(state, np.float32).copy()
    goal = np.asarray(goal, np.float32).copy()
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
            "selected_destination_xy": diagnostic["selected_link_destination_xy"],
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
    progress = r37.annotate_progress(commands, geodesic, goal)
    return {
        "controller": r40.ExplicitUnsupportedPlanner.planner_name,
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
        "selected_command_landing_calibration": (
            r39.selected_command_landing_calibration(planner)
        ),
        "selected_command_unsupported_mass": list(
            planner.selected_unsupported_rows
        ),
        **progress,
        "commands": commands,
    }


def direct_episode_from_reset(
    protocol: dict, executor, env, geodesic, state, goal, seed
) -> dict:
    state = np.asarray(state, np.float32).copy()
    goal = np.asarray(goal, np.float32).copy()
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


def evaluate(args) -> dict:
    protocol = load_protocol(args.protocol)
    audit(args)
    panel = load_panel(args, protocol)
    summary_path = args.output / "summary.json"
    if summary_path.is_file():
        saved = json.loads(summary_path.read_text())
        if saved.get("evaluation_revision") != EVALUATION_REVISION:
            raise RuntimeError("saved R44 summary has another revision")
        print(json.dumps(saved, indent=2, sort_keys=True))
        return saved
    r40_protocol = r40.load_protocol(args.r40_protocol)
    runtime_args = argparse.Namespace(**vars(args))
    runtime_args.protocol = args.r40_protocol
    planner, executor, env, _summary = r40.load_runtime(
        runtime_args, r40_protocol
    )
    geodesic = r37.r34.MazeVisibilityGeodesic(env.native)
    rows = []
    try:
        for task in panel["tasks"]:
            task_id = int(task["task_id"])
            task_path = args.output / f"task_{task_id:03d}.json"
            if task_path.is_file():
                row = json.loads(task_path.read_text())
                if row.get("evaluation_revision") != EVALUATION_REVISION:
                    raise RuntimeError("saved R44 task has another revision")
                rows.append(row)
                continue
            episodes = []
            for episode in range(int(protocol["panel"]["episodes_per_task"])):
                seed = r37.reset_seed(
                    int(protocol["execution"]["evaluation_seed"]), task_id, episode
                )
                routed_state, routed_goal = reset_self_drawn_task(env, task, seed)
                routed = routed_episode_from_reset(
                    protocol, planner, executor, env, geodesic,
                    routed_state, routed_goal, seed,
                )
                direct_state, direct_goal = reset_self_drawn_task(env, task, seed)
                direct = direct_episode_from_reset(
                    protocol, executor, env, geodesic,
                    direct_state, direct_goal, seed,
                )
                if not np.allclose(
                    routed_state, direct_state, rtol=0.0, atol=1e-7
                ):
                    raise RuntimeError("paired R44 controller starts differ")
                if not np.allclose(
                    routed_goal, direct_goal, rtol=0.0, atol=1e-7
                ):
                    raise RuntimeError("paired R44 controller noisy goals differ")
                episodes.append({
                    "episode": int(episode),
                    "reset_seed": int(seed),
                    "initial_states_match": True,
                    "noisy_goals_match": True,
                    "noisy_start_xy": routed_state[:2].tolist(),
                    "noisy_goal_xy": routed_goal.tolist(),
                    "R40": routed,
                    "direct_XY": direct,
                })
            row = {
                "schema_version": 1,
                "evaluation_revision": EVALUATION_REVISION,
                "method_revision_under_test": METHOD_REVISION,
                **task,
                "episodes": episodes,
                "paired_summary": r41.paired_summary(episodes),
            }
            atomic_json(task_path, row)
            rows.append(row)
            print(
                f"R44 task={task_id + 1}/40 base={task['base_route']} "
                f"direction={task['direction']} "
                f"R40={row['paired_summary']['R40_success_rate']:.3f} "
                f"direct={row['paired_summary']['direct_XY_success_rate']:.3f}",
                flush=True,
            )
    finally:
        env.close()
    episodes = [episode for row in rows for episode in row["episodes"]]
    overall = r41.paired_summary(episodes)
    by_direction = {
        direction: r41.paired_summary([
            episode for row in rows if row["direction"] == direction
            for episode in row["episodes"]
        ])
        for direction in ("a_to_b", "b_to_a")
    }
    by_dead_end = {
        name: r41.paired_summary([
            episode
            for row in rows
            if bool(row["dead_end_involved"]) is required
            for episode in row["episodes"]
        ])
        for name, required in (
            ("dead_end_involved", True), ("corner_to_corner", False)
        )
        if any(bool(row["dead_end_involved"]) is required for row in rows)
    }
    unsupported = [
        item["unsupported_mass_mean"]
        for episode in episodes
        for item in episode["R40"]["selected_command_unsupported_mass"]
    ]
    development_gate = (
        int(overall["R40_only"]) >= int(overall["direct_XY_only"])
    )
    checks = {
        "forty_tasks": len(rows) == 40,
        "one_hundred_sixty_paired_episodes": len(episodes) == 160,
        "every_initial_state_matches": all(
            episode["initial_states_match"] for episode in episodes
        ),
        "every_noisy_goal_matches": all(
            episode["noisy_goals_match"] for episode in episodes
        ),
        "corrections_reset_each_episode": protocol["execution"][
            "online_correction_scope"
        ] == "reset_every_physical_episode",
        "all_R40_values_bounded": all(
            episode["R40"]["value_table_maximum"] <= 1.0 + 1e-6
            and episode["R40"]["value_table_minimum"] >= -1e-6
            for episode in episodes
        ),
        "selected_unsupported_mass_reported": len(unsupported) > 0,
        "native_rows_not_loaded": True,
        "native_coordinates_not_loaded": True,
        "sealed_hidden_not_loaded": True,
    }
    payload = {
        "schema_version": 1,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": r39.sha256(args.protocol),
        "panel": str(args.panel.resolve()),
        "panel_sha256": r39.sha256(args.panel),
        "evaluation_revision": EVALUATION_REVISION,
        "method_revision_under_test": METHOD_REVISION,
        "claim_level": protocol["claim_level"],
        "tasks": len(rows),
        "episodes_per_task": int(protocol["panel"]["episodes_per_task"]),
        "paired_episodes": len(episodes),
        "overall": overall,
        "by_direction": by_direction,
        "by_endpoint_topology": by_dead_end,
        "development_gate_rule": protocol["inference"]["development_gate"],
        "development_gate_passed": bool(development_gate),
        "selected_command_unsupported_mass_mean": float(np.mean(unsupported)),
        "checks": checks,
        "passed": all(checks.values()),
        "native_ogbench_task_rows_loaded": False,
        "native_ogbench_task_coordinates_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
        "rows": rows,
    }
    atomic_json(summary_path, payload)
    print(json.dumps({
        "tasks": payload["tasks"],
        "paired_episodes": payload["paired_episodes"],
        "overall": overall,
        "by_direction": by_direction,
        "by_endpoint_topology": by_dead_end,
        "development_gate_passed": development_gate,
        "passed": payload["passed"],
    }, indent=2, sort_keys=True))
    return payload


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser()
    value.add_argument("command", choices=("freeze-panel", "audit", "evaluate"))
    value.add_argument("--protocol", type=Path, default=PROTOCOL)
    value.add_argument("--r40-protocol", type=Path, required=True)
    value.add_argument("--preparation", type=Path, required=True)
    value.add_argument("--preparation-protocol", type=Path, required=True)
    value.add_argument("--preparation-seed", type=int, default=0)
    value.add_argument("--executor-freeze", type=Path, required=True)
    value.add_argument("--train-dataset", type=Path, required=True)
    value.add_argument("--validation-dataset", type=Path, required=True)
    value.add_argument("--adoption", type=Path, required=True)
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
