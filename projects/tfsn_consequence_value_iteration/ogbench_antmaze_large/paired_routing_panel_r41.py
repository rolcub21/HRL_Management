#!/usr/bin/env python3
"""Frozen stratified paired R40-versus-direct-XY routing panel."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import shortest_path

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    long_route_paired_r37 as r37,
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
PROTOCOL = HERE / "PAIRED_ROUTING_PANEL_PROTOCOL_R41.json"
EVALUATION_REVISION = "tfsn_ogbench_antmaze_large_paired_routing_panel_r41"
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
        "native_task_rows_loaded_by_r41": False,
        "sealed_hidden_goal_panel_loaded_by_r41": False,
    }
    for key, item in expected.items():
        if value.get(key) != item:
            raise RuntimeError(f"R41 protocol has another {key}")
    panel = value["panel"]
    if int(panel["tasks"]) != (
        int(panel["length_rank_groups"])
        * len(panel["turn_strata"])
        * int(panel["tasks_per_length_turn_cell"])
    ):
        raise RuntimeError("R41 stratification does not produce 40 tasks")
    execution = value["execution"]
    if int(execution["commands_per_episode"]) != (
        int(execution["primitive_steps_per_episode"])
        // int(execution["fixed_command_duration"])
    ):
        raise RuntimeError("R41 horizon is not T/tau")
    if execution["online_correction_scope"] != "reset_every_physical_episode":
        raise RuntimeError("R41 online corrections are not episode independent")
    if value["inference"]["confirmatory_family"] != [
        "all_160_paired_episodes",
        "hardest_geodesic_length_group_q4_40_paired_episodes",
    ]:
        raise RuntimeError("R41 confirmatory test family changed")
    reference = resolve(value["method_reference"])
    if r40.r39.sha256(reference) != value["method_reference_sha256"]:
        raise RuntimeError("R41 method reference changed")
    for item in value["pinned_artifacts"].values():
        pinned = resolve(item["path"])
        if r40.r39.sha256(pinned) != item["sha256"]:
            raise RuntimeError(f"R41 pinned artifact changed: {pinned}")
    return value


def excluded_rows(protocol: dict) -> tuple[set[int], list[dict]]:
    excluded: set[int] = set()
    records = []
    for contract in protocol["panel"]["excluded_panels"]:
        path = resolve(contract["path"])
        if r40.r39.sha256(path) != contract["sha256"]:
            raise RuntimeError(f"R41 excluded panel changed: {path}")
        panel = json.loads(path.read_text())
        if panel.get("native_ogbench_task_rows_loaded"):
            raise RuntimeError("R41 excluded panel contains native rows")
        for task in panel["tasks"]:
            excluded.add(int(task["start_validation_index"]))
            excluded.add(int(task["goal_validation_index"]))
        records.append({
            "path": str(path.resolve()),
            "sha256": contract["sha256"],
            "excluded_selected_rows": int(2 * len(panel["tasks"])),
        })
    return excluded, records


class RouteMetricGeometry:
    """Geometry-only route length and deterministic visibility turns."""

    def __init__(self, unwrapped):
        self.base = r37.r34.MazeVisibilityGeodesic(unwrapped)
        nodes = self.base.nodes
        graph = np.full((len(nodes), len(nodes)), np.inf, np.float64)
        for index, node in enumerate(nodes):
            visible = self.base.visible(nodes, node)
            graph[index, visible] = np.linalg.norm(
                nodes[visible] - node[None], axis=1
            )
        np.fill_diagonal(graph, 0.0)
        distance, predecessor = shortest_path(
            graph, directed=False, return_predecessors=True
        )
        if not np.allclose(distance, self.base.all_pairs, rtol=1e-12, atol=1e-12):
            raise RuntimeError("R41 visibility reconstruction changed distances")
        self.predecessor = predecessor

    @staticmethod
    def _turns(polyline: np.ndarray) -> int:
        vectors = np.diff(np.asarray(polyline, np.float64), axis=0)
        norms = np.linalg.norm(vectors, axis=1)
        vectors = vectors[norms > 0.0]
        norms = norms[norms > 0.0]
        if len(vectors) < 2:
            return 0
        cross = (
            vectors[:-1, 0] * vectors[1:, 1]
            - vectors[:-1, 1] * vectors[1:, 0]
        )
        dot = np.sum(vectors[:-1] * vectors[1:], axis=1)
        scale = norms[:-1] * norms[1:]
        tolerance = np.finfo(np.float64).eps * scale
        return int(np.sum((np.abs(cross) > tolerance) | (dot < 0.0)))

    def route_metrics(self, start: np.ndarray, goal: np.ndarray) -> tuple[float, int]:
        start = np.asarray(start, np.float64).reshape(2)
        goal = np.asarray(goal, np.float64).reshape(2)
        if bool(self.base.visible(start[None], goal)[0]):
            return float(np.linalg.norm(start - goal)), 0
        start_visible = np.flatnonzero(self.base.visible(self.base.nodes, start))
        goal_visible = np.flatnonzero(self.base.visible(self.base.nodes, goal))
        if not len(start_visible) or not len(goal_visible):
            raise RuntimeError("R41 route endpoint has no visibility vertex")
        start_cost = np.linalg.norm(
            self.base.nodes[start_visible] - start[None], axis=1
        )
        goal_cost = np.linalg.norm(
            self.base.nodes[goal_visible] - goal[None], axis=1
        )
        total = (
            start_cost[:, None]
            + self.base.all_pairs[np.ix_(start_visible, goal_visible)]
            + goal_cost[None]
        )
        local = np.unravel_index(int(np.argmin(total)), total.shape)
        source = int(start_visible[local[0]])
        target = int(goal_visible[local[1]])
        node_path = [target]
        while node_path[-1] != source:
            previous = int(self.predecessor[source, node_path[-1]])
            if previous < 0:
                raise RuntimeError("R41 could not reconstruct visibility path")
            node_path.append(previous)
        node_path.reverse()
        polyline = np.concatenate((
            start[None], self.base.nodes[node_path], goal[None]
        ))
        return float(total[local]), self._turns(polyline)


def select_stratified_pairs(
    observations: np.ndarray,
    excluded: set[int],
    geometry,
    *,
    seed: int,
    candidate_pairs: int,
    length_groups: int,
    tasks_per_cell: int,
) -> tuple[list[dict], list[dict]]:
    observations = np.asarray(observations, np.float32)
    allowed = np.setdiff1d(
        np.arange(len(observations), dtype=np.int64),
        np.asarray(sorted(excluded), np.int64),
        assume_unique=True,
    )
    required = 2 * int(candidate_pairs)
    if required > len(allowed):
        raise ValueError("R41 candidate draw exceeds unused validation rows")
    rng = np.random.default_rng(int(seed))
    selected = rng.choice(allowed, size=required, replace=False)
    start_index = selected[:candidate_pairs]
    goal_index = selected[candidate_pairs:]
    start_xy = observations[start_index, :2]
    goal_xy = observations[goal_index, :2]
    metrics = [
        geometry.route_metrics(start_xy[index], goal_xy[index])
        for index in range(int(candidate_pairs))
    ]
    length = np.asarray([row[0] for row in metrics], np.float64)
    turns = np.asarray([row[1] for row in metrics], np.int64)
    stable_length_order = np.lexsort((np.arange(candidate_pairs), length))
    group_of = np.empty(candidate_pairs, np.int64)
    for rank, candidate in enumerate(stable_length_order):
        group_of[candidate] = min(
            int(length_groups) - 1,
            int(rank * int(length_groups) // int(candidate_pairs)),
        )
    rows = []
    group_records = []
    task_id = 0
    for group in range(int(length_groups)):
        members = np.flatnonzero(group_of == group)
        ordered = members[np.lexsort((members, turns[members]))]
        if len(ordered) < 2 * int(tasks_per_cell):
            raise RuntimeError("R41 length group cannot fill both turn strata")
        cells = {
            "low_turn": ordered[:int(tasks_per_cell)],
            "high_turn": ordered[-int(tasks_per_cell):],
        }
        group_records.append({
            "length_group": f"q{group + 1}",
            "candidate_count": int(len(members)),
            "candidate_geodesic_min_m": float(length[members].min()),
            "candidate_geodesic_max_m": float(length[members].max()),
            "candidate_turn_min": int(turns[members].min()),
            "candidate_turn_max": int(turns[members].max()),
        })
        for turn_stratum, candidates in cells.items():
            for candidate in candidates:
                candidate = int(candidate)
                rows.append({
                    "task_id": int(task_id),
                    "candidate_pair_index": candidate,
                    "length_group": f"q{group + 1}",
                    "turn_stratum": turn_stratum,
                    "start_validation_index": int(start_index[candidate]),
                    "goal_validation_index": int(goal_index[candidate]),
                    "start_xy": start_xy[candidate].astype(float).tolist(),
                    "goal_xy": goal_xy[candidate].astype(float).tolist(),
                    "euclidean_distance_m": float(np.linalg.norm(
                        goal_xy[candidate] - start_xy[candidate]
                    )),
                    "geometry_only_maze_geodesic_m": float(length[candidate]),
                    "geometry_only_visibility_turns": int(turns[candidate]),
                })
                task_id += 1
    return rows, group_records


def freeze_panel(args) -> dict:
    protocol = load_protocol(args.protocol)
    contract = protocol["panel"]
    if r40.r39.sha256(args.validation_dataset) != contract[
        "validation_dataset_sha256"
    ]:
        raise RuntimeError("R41 validation dataset changed")
    excluded, excluded_records = excluded_rows(protocol)
    with np.load(args.validation_dataset, allow_pickle=False) as stored:
        observations = np.asarray(stored["observations"], np.float32)
    env = r37.r36.r29.RewardFreeLargeEnv()
    try:
        geometry = RouteMetricGeometry(env.native)
        rows, groups = select_stratified_pairs(
            observations,
            excluded,
            geometry,
            seed=int(contract["selection_seed"]),
            candidate_pairs=int(contract["candidate_pairs"]),
            length_groups=int(contract["length_rank_groups"]),
            tasks_per_cell=int(contract["tasks_per_length_turn_cell"]),
        )
    finally:
        env.close()
    payload = {
        "schema_version": 1,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": r40.r39.sha256(args.protocol),
        "evaluation_revision": EVALUATION_REVISION,
        "method_revision_under_test": METHOD_REVISION,
        "claim_level": protocol["claim_level"],
        "selection_seed": int(contract["selection_seed"]),
        "selection_rule": contract["selection_rule"],
        "turn_definition": contract["turn_definition"],
        "candidate_pairs": int(contract["candidate_pairs"]),
        "excluded_panels": excluded_records,
        "excluded_validation_rows": int(len(excluded)),
        "length_group_boundaries": groups,
        "validation_dataset": str(args.validation_dataset.resolve()),
        "validation_dataset_sha256": r40.r39.sha256(args.validation_dataset),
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
            raise RuntimeError("frozen R41 panel differs from deterministic draw")
    else:
        args.panel.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(args.panel, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def load_panel(args, protocol: dict) -> dict:
    if not args.panel.is_file():
        raise FileNotFoundError("freeze the R41 panel before audit or evaluation")
    panel = json.loads(args.panel.read_text())
    tasks = panel.get("tasks", [])
    selected_rows = [
        int(index)
        for task in tasks
        for index in (task["start_validation_index"], task["goal_validation_index"])
    ]
    cells = {
        (task["length_group"], task["turn_stratum"]): 0 for task in tasks
    }
    for task in tasks:
        cells[(task["length_group"], task["turn_stratum"])] += 1
    checks = {
        "protocol_hash": panel.get("protocol_sha256")
        == r40.r39.sha256(args.protocol),
        "method_revision": panel.get("method_revision_under_test")
        == METHOD_REVISION,
        "forty_tasks": len(tasks) == int(protocol["panel"]["tasks"]),
        "all_selected_rows_disjoint": len(selected_rows) == len(set(selected_rows)),
        "eight_cells_of_five": len(cells) == 8 and set(cells.values()) == {5},
        "native_rows_absent": panel.get("native_ogbench_task_rows_loaded") is False,
        "native_goals_absent": panel.get(
            "native_ogbench_evaluation_goals_loaded"
        ) is False,
        "sealed_hidden_absent": panel.get("sealed_hidden_goal_panel_loaded") is False,
        "selection_outcome_free": panel.get("outcomes_observed_during_selection")
        is False,
    }
    excluded, _records = excluded_rows(protocol)
    checks["no_consumed_row_reused"] = not bool(set(selected_rows) & excluded)
    if not all(checks.values()):
        raise RuntimeError(f"R41 panel contract failed: {checks}")
    return panel


def audit(args) -> dict:
    protocol = load_protocol(args.protocol)
    panel = load_panel(args, protocol)
    r40_protocol = r40.load_protocol(args.r40_protocol)
    checks = {
        "R40_protocol_argument_matches_pin": args.r40_protocol.resolve()
        == resolve(protocol["pinned_artifacts"]["R40_protocol"]["path"]).resolve(),
        "R40_adoption_argument_matches_pin": args.adoption.resolve()
        == resolve(protocol["pinned_artifacts"]["R40_transition_adoption"]["path"]).resolve(),
        "R40_adoption_passed": json.loads(args.adoption.read_text()).get("passed")
        is True,
        "R40_revision_matches": r40_protocol["method_revision"] == METHOD_REVISION,
        "forty_tasks": len(panel["tasks"]) == 40,
        "four_episodes_per_task": int(protocol["panel"]["episodes_per_task"]) == 4,
        "paired_seeds": protocol["execution"]["paired_reset_seeds"] is True,
        "corrections_reset_per_episode": protocol["execution"][
            "online_correction_scope"
        ] == "reset_every_physical_episode",
        "exact_McNemar_predeclared": protocol["inference"]["test"]
        == "exact_two_sided_McNemar_binomial_test_on_discordant_pairs",
        "Holm_family_predeclared": protocol["inference"][
            "multiple_test_correction"
        ] == "Holm_Bonferroni_over_the_two_confirmatory_tests",
        "native_rows_not_loaded": panel["native_ogbench_task_rows_loaded"] is False,
        "sealed_hidden_not_loaded": panel["sealed_hidden_goal_panel_loaded"] is False,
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
        "panel_sha256": r40.r39.sha256(args.panel),
        "checks": checks,
        "passed": all(checks.values()),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / "preflight.json", payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["passed"]:
        raise RuntimeError(f"R41 preflight failed: {checks}")
    return payload


def direct_xy_episode(protocol, executor, env, geodesic, start, goal, seed):
    np.random.seed(int(seed))
    state = env.reset_xy(start, seed)
    initial_state = state.copy()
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
            "command_xy": np.asarray(goal, np.float32).tolist(),
            "endpoint_xy": endpoint[:2].tolist(),
            "minimum_goal_distance_m": float(distance[:local_steps].min()),
            "contact": bool(len(contact)),
        })
        state = trajectory[-1]
    progress = r37.annotate_progress(commands, geodesic, goal)
    return ({
        "controller": "direct_goal_through_TF_SN_synthetic_XY_command_interface",
        "reset_seed": int(seed),
        "success": bool(success),
        "initial_distance_m": initial_distance,
        "minimum_distance_m": float(closest),
        "primitive_steps_to_goal": steps_to_goal,
        "commands_executed": len(commands),
        **progress,
        "commands": commands,
    }, initial_state)


def exact_mcnemar(routed: np.ndarray, direct: np.ndarray) -> dict:
    routed = np.asarray(routed, bool)
    direct = np.asarray(direct, bool)
    routed_only = int(np.sum(routed & ~direct))
    direct_only = int(np.sum(~routed & direct))
    discordant = routed_only + direct_only
    if discordant == 0:
        p_value = 1.0
    else:
        tail = sum(
            math.comb(discordant, index)
            for index in range(min(routed_only, direct_only) + 1)
        ) / (2.0 ** discordant)
        p_value = min(1.0, 2.0 * tail)
    return {
        "R40_only": routed_only,
        "direct_XY_only": direct_only,
        "discordant_pairs": discordant,
        "exact_two_sided_p_value": float(p_value),
    }


def holm_bonferroni(tests: dict[str, dict], alpha: float) -> dict:
    ordered = sorted(
        tests, key=lambda name: (tests[name]["exact_two_sided_p_value"], name)
    )
    rejected = {name: False for name in tests}
    adjusted = {}
    running = 0.0
    active = True
    count = len(ordered)
    for rank, name in enumerate(ordered):
        p_value = float(tests[name]["exact_two_sided_p_value"])
        running = max(running, min(1.0, (count - rank) * p_value))
        adjusted[name] = running
        threshold = float(alpha) / float(count - rank)
        if active and p_value <= threshold:
            rejected[name] = True
        else:
            active = False
    return {
        name: {
            "Holm_adjusted_p_value": float(adjusted[name]),
            "Holm_rejected": bool(rejected[name]),
        }
        for name in tests
    }


def paired_summary(episodes: list[dict]) -> dict:
    routed = np.asarray([row["R40"]["success"] for row in episodes], bool)
    direct = np.asarray([row["direct_XY"]["success"] for row in episodes], bool)
    test = exact_mcnemar(routed, direct)
    test.update({
        "paired_episodes": len(episodes),
        "R40_success_rate": float(routed.mean()),
        "direct_XY_success_rate": float(direct.mean()),
        "both_success": int(np.sum(routed & direct)),
        "both_fail": int(np.sum(~routed & ~direct)),
        "R40_progress_per_100_steps_m": float(np.mean([
            row["R40"]["geodesic_progress_per_100_steps_m"] for row in episodes
        ])),
        "direct_XY_progress_per_100_steps_m": float(np.mean([
            row["direct_XY"]["geodesic_progress_per_100_steps_m"]
            for row in episodes
        ])),
    })
    return test


def conclusion(test: dict) -> str:
    if not test.get("Holm_rejected", False):
        return "no_detectable_difference"
    if test["R40_only"] > test["direct_XY_only"]:
        return "R40_superior"
    if test["direct_XY_only"] > test["R40_only"]:
        return "R40_inferior"
    return "no_detectable_difference"


def evaluate(args) -> dict:
    protocol = load_protocol(args.protocol)
    audit(args)
    panel = load_panel(args, protocol)
    summary_path = args.output / "summary.json"
    if summary_path.is_file():
        saved = json.loads(summary_path.read_text())
        if saved.get("evaluation_revision") != EVALUATION_REVISION:
            raise RuntimeError("saved R41 summary has another revision")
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
                    raise RuntimeError("saved R41 task has another revision")
                rows.append(row)
                continue
            start = np.asarray(task["start_xy"], np.float32)
            goal = np.asarray(task["goal_xy"], np.float32)
            episodes = []
            for episode in range(int(protocol["panel"]["episodes_per_task"])):
                seed = r37.reset_seed(
                    int(protocol["execution"]["evaluation_seed"]), task_id, episode
                )
                routed, routed_start = r37.evaluate_r36_episode(
                    protocol, planner, executor, env, geodesic, start, goal, seed
                )
                routed["controller"] = r40.ExplicitUnsupportedPlanner.planner_name
                routed["selected_command_landing_calibration"] = (
                    r39.selected_command_landing_calibration(planner)
                )
                routed["selected_command_unsupported_mass"] = list(
                    planner.selected_unsupported_rows
                )
                direct, direct_start = direct_xy_episode(
                    protocol, executor, env, geodesic, start, goal, seed
                )
                if not np.allclose(routed_start, direct_start, rtol=0.0, atol=1e-7):
                    raise RuntimeError("paired R41 controller resets differ")
                episodes.append({
                    "episode": int(episode),
                    "reset_seed": int(seed),
                    "initial_states_match": True,
                    "R40": routed,
                    "direct_XY": direct,
                })
            row = {
                "schema_version": 1,
                "evaluation_revision": EVALUATION_REVISION,
                "method_revision_under_test": METHOD_REVISION,
                **task,
                "episodes": episodes,
                "paired_summary": paired_summary(episodes),
            }
            atomic_json(task_path, row)
            rows.append(row)
            print(
                f"R41 task={task_id + 1}/40 "
                f"group={task['length_group']}/{task['turn_stratum']} "
                f"R40={row['paired_summary']['R40_success_rate']:.3f} "
                f"direct={row['paired_summary']['direct_XY_success_rate']:.3f}",
                flush=True,
            )
    finally:
        env.close()
    episodes = [episode for row in rows for episode in row["episodes"]]
    overall = paired_summary(episodes)
    by_length = {
        group: paired_summary([
            episode for row in rows if row["length_group"] == group
            for episode in row["episodes"]
        ])
        for group in ("q1", "q2", "q3", "q4")
    }
    by_cell = {
        f"{group}_{turn}": paired_summary([
            episode
            for row in rows
            if row["length_group"] == group and row["turn_stratum"] == turn
            for episode in row["episodes"]
        ])
        for group in ("q1", "q2", "q3", "q4")
        for turn in ("low_turn", "high_turn")
    }
    confirmatory = {"overall": overall, "hard_q4": by_length["q4"]}
    holm = holm_bonferroni(
        confirmatory, float(protocol["inference"]["familywise_alpha"])
    )
    for name in confirmatory:
        confirmatory[name].update(holm[name])
        confirmatory[name]["conclusion"] = conclusion(confirmatory[name])
    unsupported = [
        item["unsupported_mass_mean"]
        for episode in episodes
        for item in episode["R40"]["selected_command_unsupported_mass"]
    ]
    checks = {
        "forty_tasks": len(rows) == 40,
        "one_hundred_sixty_paired_episodes": len(episodes) == 160,
        "every_initial_state_matches": all(
            episode["initial_states_match"] for episode in episodes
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
        "sealed_hidden_not_loaded": True,
    }
    payload = {
        "schema_version": 1,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": r40.r39.sha256(args.protocol),
        "panel": str(args.panel.resolve()),
        "panel_sha256": r40.r39.sha256(args.panel),
        "evaluation_revision": EVALUATION_REVISION,
        "method_revision_under_test": METHOD_REVISION,
        "claim_level": protocol["claim_level"],
        "tasks": len(rows),
        "episodes_per_task": int(protocol["panel"]["episodes_per_task"]),
        "paired_episodes": len(episodes),
        "confirmatory_tests": confirmatory,
        "difficulty_by_length": by_length,
        "difficulty_by_length_and_turn": by_cell,
        "selected_command_unsupported_mass_mean": float(np.mean(unsupported)),
        "checks": checks,
        "passed": all(checks.values()),
        "native_ogbench_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
        "rows": rows,
    }
    atomic_json(summary_path, payload)
    print(json.dumps({
        "tasks": payload["tasks"],
        "paired_episodes": payload["paired_episodes"],
        "confirmatory_tests": confirmatory,
        "difficulty_by_length": by_length,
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
