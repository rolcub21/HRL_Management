#!/usr/bin/env python3
"""R48: frozen R44 hard-route gate for R40 with R47 preparation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    hard_topological_routing_r44 as r44,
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
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23 import (
    audit_bridges,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_bootstrap import (
    atomic_json,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.prepare_stage import (
    paths,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r47 import (
    bootstrap_stochastic,
)
from projects.tfsn_consequence_value_iteration.shared.stochastic_landing_backup import (
    LandingAlias,
    TorchStochasticFirstArrival,
    first_arrival_endpoint_value,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = HERE / "ROUTING_ALIGNED_GATE_PROTOCOL_R48.json"
EVALUATION_REVISION = "tfsn_ogbench_antmaze_large_r47_hard_routing_gate_r48"
PLANNER_REVISION = r40.METHOD_REVISION
PREPARATION_REVISION = bootstrap_stochastic.METHOD_REVISION


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_protocol(path: Path = PROTOCOL) -> dict:
    value = json.loads(Path(path).read_text())
    expected = {
        "protocol_id": EVALUATION_REVISION,
        "evaluation_revision": EVALUATION_REVISION,
        "planner_revision": PLANNER_REVISION,
        "preparation_revision": PREPARATION_REVISION,
    }
    for key, item in expected.items():
        if value.get(key) != item:
            raise RuntimeError(f"R48 protocol has another {key}")
    reference = resolve(value["method_reference"])
    if r39.sha256(reference) != value["method_reference_sha256"]:
        raise RuntimeError("R48 method reference changed")
    for item in value["pinned_inputs"].values():
        path = resolve(item["path"])
        if r39.sha256(path) != item["sha256"]:
            raise RuntimeError(f"R48 pinned input changed: {path}")
    execution = value["execution"]
    if int(execution["commands_per_episode"]) != (
        int(execution["primitive_steps_per_episode"])
        // int(execution["fixed_command_duration"])
    ):
        raise RuntimeError("R48 horizon is not T/tau")
    if float(value["diagnostic"]["extreme_bridge_weight_threshold"]) != 0.9:
        raise RuntimeError("R48 extreme bridge diagnostic threshold changed")
    return value


class TailDiagnosticPlanner(r40.ExplicitUnsupportedPlanner):
    """R40 planner with read-only attribution of its graph continuation."""

    planner_name = "R40_with_R47_preparation_and_posthoc_tail_attribution"

    def reset_online_correction_task(self):
        super().reset_online_correction_task()
        self.tail_diagnostic_rows = []

    def configure_tail_diagnostic(
        self,
        bridge_target,
        bridge_weight,
        bridge_index,
        bridge_mass,
        recorded_index,
        recorded_mass,
        recorded_alive,
        threshold,
    ):
        self._diagnostic_bridge_target = np.asarray(bridge_target, np.int32)
        self._diagnostic_bridge_weight = np.asarray(bridge_weight, np.float32)
        self._diagnostic_bridge_index = np.asarray(bridge_index, np.int32)
        self._diagnostic_bridge_mass = np.asarray(bridge_mass, np.float32)
        self._diagnostic_recorded_index = np.asarray(recorded_index, np.int32)
        self._diagnostic_recorded_mass = np.asarray(recorded_mass, np.float32)
        self._diagnostic_recorded_alive = np.asarray(recorded_alive, np.float32)
        self._diagnostic_threshold = float(threshold)
        self._diagnostic_boxes = audit_bridges.wall_boxes()
        self._diagnostic_edges_by_source = {}

    def _crosses_wall(self, start, stop) -> bool:
        return bool(audit_bridges.intersects_boxes(
            np.asarray(start, np.float64).reshape(1, 2),
            np.asarray(stop, np.float64).reshape(1, 2),
            self._diagnostic_boxes,
        )[0])

    def _edges_from(self, source: int) -> np.ndarray:
        if source not in self._diagnostic_edges_by_source:
            self._diagnostic_edges_by_source[source] = np.flatnonzero(
                self.graph.source_index == int(source)
            ).astype(np.int32)
        return self._diagnostic_edges_by_source[source]

    def _graph_greedy_action(self, state, command_index: int) -> dict:
        source = int(self.graph.project(
            np.asarray(state, np.float32).reshape(1, 29)
        )[0][0])
        remaining = int(self.horizon) - int(command_index)
        previous = self.values[remaining - 1]
        contact = self.node_field

        bridge_index = self._diagnostic_bridge_index[:, source]
        bridge_mass = self._diagnostic_bridge_mass[:, source]
        bridge_endpoint = first_arrival_endpoint_value(
            contact[bridge_index], previous[bridge_index]
        )
        bridge_member = (bridge_mass * bridge_endpoint).sum(axis=-1)
        bridge_q = bridge_member.min(axis=0)
        bridge_slot = int(np.argmax(bridge_q))
        bridge_best = float(bridge_q[bridge_slot])

        edges = self._edges_from(source)
        recorded_best = -1.0
        recorded_edge = None
        if len(edges):
            recorded_index = self._diagnostic_recorded_index[:, edges]
            model_endpoint = first_arrival_endpoint_value(
                contact[recorded_index], previous[recorded_index]
            )
            model_value = (
                self._diagnostic_recorded_mass[:, edges] * model_endpoint
            ).sum(axis=-1)
            endpoint = self.graph.endpoint_index[edges]
            empirical = first_arrival_endpoint_value(
                contact[endpoint], previous[endpoint]
            ) * self._diagnostic_recorded_alive[edges]
            reliability = self.graph.edge_reliability[edges]
            recorded_member = (
                reliability[None] * empirical[None]
                + (1.0 - reliability[None]) * model_value
            )
            recorded_q = recorded_member.min(axis=0)
            local = int(np.argmax(recorded_q))
            recorded_best = float(recorded_q[local])
            recorded_edge = int(edges[local])

        # The solver initializes each row with the bridge maximum and only
        # replaces it when a recorded action has a strictly larger value.
        if recorded_edge is not None and recorded_best > bridge_best:
            destination = int(self.graph.endpoint_index[recorded_edge])
            return {
                "source_node": source,
                "source_xy": self.graph.nodes[source, :2].astype(float).tolist(),
                "action_kind": "recorded",
                "destination_node": destination,
                "destination_xy": self.graph.nodes[
                    destination, :2
                ].astype(float).tolist(),
                "q": recorded_best,
                "bridge_weight": None,
                "straight_segment_crosses_wall": self._crosses_wall(
                    self.graph.nodes[source, :2],
                    self.graph.nodes[destination, :2],
                ),
                "extreme_wall_crossing_bridge": False,
            }

        destination = int(self._diagnostic_bridge_target[source, bridge_slot])
        weight = float(self._diagnostic_bridge_weight[source, bridge_slot])
        crosses = self._crosses_wall(
            self.graph.nodes[source, :2], self.graph.nodes[destination, :2]
        )
        return {
            "source_node": source,
            "source_xy": self.graph.nodes[source, :2].astype(float).tolist(),
            "action_kind": "model_bridge",
            "bridge_slot": bridge_slot,
            "destination_node": destination,
            "destination_xy": self.graph.nodes[
                destination, :2
            ].astype(float).tolist(),
            "q": bridge_best,
            "bridge_weight": weight,
            "straight_segment_crosses_wall": crosses,
            "extreme_wall_crossing_bridge": bool(
                crosses and weight >= self._diagnostic_threshold
            ),
        }

    def choose(self, *args, **kwargs):
        command, diagnostic = super().choose(*args, **kwargs)
        if not self.acquisition_active:
            state = np.asarray(args[0], np.float32).reshape(29)
            command_index = int(args[1])
            destination = np.asarray(
                diagnostic["selected_link_destination_xy"], np.float32
            )
            graph_action = self._graph_greedy_action(state, command_index)
            source = int(graph_action["source_node"])
            destination_node = int(self.node_xy_tree.query(
                destination, k=1, workers=-1
            )[1])
            slots = np.flatnonzero(
                self._diagnostic_bridge_target[source] == destination_node
            )
            live_weight = (
                float(self._diagnostic_bridge_weight[source, slots].max())
                if len(slots) else None
            )
            live_crosses = self._crosses_wall(state[:2], destination)
            row = {
                "command_index": command_index,
                "actual_start_xy": state[:2].astype(float).tolist(),
                "selected_command_xy": np.asarray(
                    command, np.float32
                ).astype(float).tolist(),
                "selected_destination_xy": destination.astype(float).tolist(),
                "selected_command_crosses_wall": self._crosses_wall(
                    state[:2], command
                ),
                "selected_destination_crosses_wall": live_crosses,
                "selected_destination_matches_bridge_from_projected_source": bool(
                    len(slots)
                ),
                "selected_destination_bridge_weight": live_weight,
                "selected_destination_is_extreme_wall_crossing_bridge": bool(
                    live_crosses
                    and live_weight is not None
                    and live_weight >= self._diagnostic_threshold
                ),
                "graph_greedy_continuation": graph_action,
            }
            self.tail_diagnostic_rows.append(row)
            diagnostic["posthoc_tail_attribution"] = row
        return command, diagnostic


def load_runtime(args, protocol: dict):
    planner, executor, env, summary = r44.r36.r29.load_runtime(
        args,
        protocol,
        planner_class=TailDiagnosticPlanner,
        method_revision=PLANNER_REVISION,
        planner_name=TailDiagnosticPlanner.planner_name,
    )
    arrays = bootstrap_stochastic.load(args.preparation, planner.graph, "final")
    bridge_index, bridge_mass, recorded_index, recorded_mass, alive, report = arrays
    solver = TorchStochasticFirstArrival(
        bridge_index,
        bridge_mass,
        recorded_index,
        recorded_mass,
        planner.graph.source_index,
        planner.graph.endpoint_index,
        alive,
        planner.graph.edge_reliability,
        args.device,
    )
    planner.configure_stochastic_solver(
        solver,
        LandingAlias(
            planner.graph.nodes[:, :2], float(report["landing_alias_radius_m"])
        ),
        report,
    )
    artifact = paths(args.preparation, "final")
    with np.load(artifact["runtime"] / "planner/bridges.npz") as stored:
        bridge_target = np.asarray(stored["target_index"], np.int32)
        bridge_weight = np.asarray(stored["weight"], np.float32)
    planner.configure_tail_diagnostic(
        bridge_target,
        bridge_weight,
        bridge_index,
        bridge_mass,
        recorded_index,
        recorded_mass,
        alive,
        protocol["diagnostic"]["extreme_bridge_weight_threshold"],
    )
    return planner, executor, env, summary


def audit(args) -> dict:
    protocol = load_protocol(args.protocol)
    r44_protocol = r44.load_protocol(args.r44_protocol)
    panel_args = argparse.Namespace(**vars(args))
    panel_args.protocol = args.r44_protocol
    panel = r44.load_panel(panel_args, r44_protocol)
    final = json.loads(args.final_audit.read_text())
    transitions = json.loads(args.transitions.read_text())
    baseline = json.loads(args.r44_summary.read_text())
    pins = protocol["pinned_inputs"]
    checks = {
        "R44_protocol_argument_matches_pin": args.r44_protocol.resolve()
        == resolve(pins["R44_protocol"]["path"]).resolve(),
        "R44_panel_argument_matches_pin": args.panel.resolve()
        == resolve(pins["R44_panel"]["path"]).resolve(),
        "R44_summary_argument_matches_pin": args.r44_summary.resolve()
        == resolve(pins["R44_summary"]["path"]).resolve(),
        "R47_protocol_argument_matches_pin": args.preparation_protocol.resolve()
        == resolve(pins["R47_preparation_protocol"]["path"]).resolve(),
        "R47_final_audit_argument_matches_pin": args.final_audit.resolve()
        == resolve(pins["R47_final_specification_audit"]["path"]).resolve(),
        "R47_transitions_argument_matches_pin": args.transitions.resolve()
        == resolve(pins["R47_final_stochastic_transitions"]["path"]).resolve(),
        "executor_freeze_argument_matches_pin": args.executor_freeze.resolve()
        == resolve(pins["executor_freeze"]["path"]).resolve(),
        "R47_final_specification_passed": final.get("passed") is True,
        "R47_final_stochastic_transitions_passed": transitions.get("passed")
        is True and transitions.get("runtime_stage") == "final",
        "R47_preparation_revision_matches": final.get("method_revision")
        == PREPARATION_REVISION,
        "forty_frozen_R44_tasks": len(panel["tasks"]) == 40,
        "four_episodes_per_task": protocol["panel"]["episodes_per_task"] == 4,
        "baseline_R44_complete": baseline.get("paired_episodes") == 160,
        "corrections_reset_per_episode": protocol["execution"][
            "online_correction_scope"
        ] == "reset_every_physical_episode",
        "wall_geometry_is_posthoc_only": protocol["diagnostic"][
            "wall_geometry_role"
        ] == "posthoc_only_not_planner_or_training_input",
        "native_rows_absent": protocol["panel"]["native_task_rows_loaded"]
        is False,
        "native_coordinates_absent": protocol["panel"][
            "native_task_coordinates_loaded"
        ] is False,
        "sealed_hidden_absent": protocol["panel"][
            "sealed_hidden_goal_panel_loaded"
        ] is False,
        "task_reward_absent": protocol["execution"]["task_reward_used"]
        is False,
    }
    payload = {
        "schema_version": 1,
        "evaluation_revision": EVALUATION_REVISION,
        "planner_revision": PLANNER_REVISION,
        "preparation_revision": PREPARATION_REVISION,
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
        raise RuntimeError(f"R48 preflight failed: {checks}")
    return payload


def tail_summary(episodes: list[dict]) -> dict:
    rows = [
        row
        for episode in episodes
        for row in episode["R40"]["tail_diagnostic"]
    ]
    graph_bridge = [
        row for row in rows
        if row["graph_greedy_continuation"]["action_kind"] == "model_bridge"
    ]
    graph_wall = [
        row for row in graph_bridge
        if row["graph_greedy_continuation"]["straight_segment_crosses_wall"]
    ]
    graph_extreme = [
        row for row in graph_bridge
        if row["graph_greedy_continuation"]["extreme_wall_crossing_bridge"]
    ]
    live_extreme = [
        row for row in rows
        if row["selected_destination_is_extreme_wall_crossing_bridge"]
    ]
    repeated = 0
    for episode in episodes:
        family = {}
        for row in episode["R40"]["tail_diagnostic"]:
            action = row["graph_greedy_continuation"]
            if not action["extreme_wall_crossing_bridge"]:
                continue
            key = (action["source_node"], action["destination_node"])
            family[key] = family.get(key, 0) + 1
        repeated += int(any(count >= 2 for count in family.values()))
    count = len(rows)
    return {
        "commands": count,
        "graph_greedy_model_bridge_commands": len(graph_bridge),
        "graph_greedy_wall_crossing_bridge_commands": len(graph_wall),
        "graph_greedy_extreme_wall_crossing_bridge_commands": len(graph_extreme),
        "graph_greedy_extreme_wall_crossing_bridge_fraction": (
            float(len(graph_extreme) / count) if count else None
        ),
        "live_selected_destination_extreme_wall_crossing_bridge_commands": len(
            live_extreme
        ),
        "episodes_with_repeated_same_extreme_wall_crossing_bridge": repeated,
        "episodes": len(episodes),
    }


def evaluate(args) -> dict:
    protocol = load_protocol(args.protocol)
    audit(args)
    r44_protocol = r44.load_protocol(args.r44_protocol)
    panel_args = argparse.Namespace(**vars(args))
    panel_args.protocol = args.r44_protocol
    panel = r44.load_panel(panel_args, r44_protocol)
    summary_path = args.output / "summary.json"
    if summary_path.is_file():
        saved = json.loads(summary_path.read_text())
        if saved.get("evaluation_revision") != EVALUATION_REVISION:
            raise RuntimeError("saved R48 summary has another revision")
        print(json.dumps(saved, indent=2, sort_keys=True))
        return saved

    planner, executor, env, _summary = load_runtime(args, protocol)
    geodesic = r44.r37.r34.MazeVisibilityGeodesic(env.native)
    rows = []
    try:
        for task in panel["tasks"]:
            task_id = int(task["task_id"])
            task_path = args.output / f"task_{task_id:03d}.json"
            if task_path.is_file():
                row = json.loads(task_path.read_text())
                if row.get("evaluation_revision") != EVALUATION_REVISION:
                    raise RuntimeError("saved R48 task has another revision")
                rows.append(row)
                continue
            episodes = []
            for episode in range(int(protocol["panel"]["episodes_per_task"])):
                seed = r44.r37.reset_seed(
                    int(protocol["execution"]["evaluation_seed"]),
                    task_id,
                    episode,
                )
                routed_state, routed_goal = r44.reset_self_drawn_task(
                    env, task, seed
                )
                routed = r44.routed_episode_from_reset(
                    protocol,
                    planner,
                    executor,
                    env,
                    geodesic,
                    routed_state,
                    routed_goal,
                    seed,
                )
                routed["tail_diagnostic"] = list(planner.tail_diagnostic_rows)
                direct_state, direct_goal = r44.reset_self_drawn_task(
                    env, task, seed
                )
                direct = r44.direct_episode_from_reset(
                    protocol,
                    executor,
                    env,
                    geodesic,
                    direct_state,
                    direct_goal,
                    seed,
                )
                if not np.allclose(
                    routed_state, direct_state, rtol=0.0, atol=1e-7
                ):
                    raise RuntimeError("paired R48 controller starts differ")
                if not np.allclose(
                    routed_goal, direct_goal, rtol=0.0, atol=1e-7
                ):
                    raise RuntimeError("paired R48 noisy goals differ")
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
                "planner_revision": PLANNER_REVISION,
                "preparation_revision": PREPARATION_REVISION,
                **task,
                "episodes": episodes,
                "paired_summary": r41.paired_summary(episodes),
                "tail_summary": tail_summary(episodes),
            }
            atomic_json(task_path, row)
            rows.append(row)
            print(
                f"R48 task={task_id + 1}/40 "
                f"R47_R40={row['paired_summary']['R40_success_rate']:.3f} "
                f"direct={row['paired_summary']['direct_XY_success_rate']:.3f} "
                f"extreme={row['tail_summary']['graph_greedy_extreme_wall_crossing_bridge_commands']}",
                flush=True,
            )
    finally:
        env.close()

    episodes = [episode for row in rows for episode in row["episodes"]]
    overall = r41.paired_summary(episodes)
    baseline = json.loads(args.r44_summary.read_text())
    tails = tail_summary(episodes)
    development_gate = int(overall["R40_only"]) >= int(
        overall["direct_XY_only"]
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
        "direct_replay_matches_R44": overall["direct_XY_success_rate"]
        == baseline["overall"]["direct_XY_success_rate"],
        "all_R40_values_bounded": all(
            episode["R40"]["value_table_maximum"] <= 1.0 + 1e-6
            and episode["R40"]["value_table_minimum"] >= -1e-6
            for episode in episodes
        ),
        "tail_attribution_for_every_routed_command": tails["commands"]
        == sum(
            episode["R40"]["commands_executed"] for episode in episodes
        ),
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
        "planner_revision": PLANNER_REVISION,
        "preparation_revision": PREPARATION_REVISION,
        "claim_level": protocol["claim_level"],
        "tasks": len(rows),
        "episodes_per_task": int(protocol["panel"]["episodes_per_task"]),
        "paired_episodes": len(episodes),
        "overall": overall,
        "R44_baseline_overall": baseline["overall"],
        "tail_attribution": tails,
        "development_gate_rule": protocol["inference"]["development_gate"],
        "development_gate_passed": bool(development_gate),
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
        "R44_baseline_overall": baseline["overall"],
        "tail_attribution": tails,
        "development_gate_passed": development_gate,
        "passed": payload["passed"],
    }, indent=2, sort_keys=True))
    return payload


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser()
    value.add_argument("command", choices=("audit", "evaluate"))
    value.add_argument("--protocol", type=Path, default=PROTOCOL)
    value.add_argument("--r44-protocol", type=Path, required=True)
    value.add_argument("--preparation", type=Path, required=True)
    value.add_argument("--preparation-protocol", type=Path, required=True)
    value.add_argument("--preparation-seed", type=int, default=0)
    value.add_argument("--executor-freeze", type=Path, required=True)
    value.add_argument("--train-dataset", type=Path, required=True)
    value.add_argument("--validation-dataset", type=Path, required=True)
    value.add_argument("--panel", type=Path, required=True)
    value.add_argument("--r44-summary", type=Path, required=True)
    value.add_argument("--final-audit", type=Path, required=True)
    value.add_argument("--transitions", type=Path, required=True)
    value.add_argument("--output", type=Path, required=True)
    value.add_argument("--device", default="cuda")
    return value


def main() -> None:
    args = parser().parse_args()
    if args.command == "audit":
        audit(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
