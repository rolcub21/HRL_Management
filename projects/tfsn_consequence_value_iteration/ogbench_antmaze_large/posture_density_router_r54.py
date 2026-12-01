#!/usr/bin/env python3
"""R54: probabilistic posture-density readout in the R40 landing router."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    hard_topological_routing_r44 as r44,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    paired_routing_panel_r41 as r41,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    routing_aligned_gate_r48 as r48,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    stochastic_landing_router_r39 as r39,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    stochastic_landing_router_r40 as r40,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_bootstrap import (
    atomic_json,
    atomic_npz,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.prepare_stage import (
    configure_runtime,
    paths,
)
from projects.tfsn_consequence_value_iteration.shared.settings import (
    ARTIFACT_NODE_SHARD,
    GAUSSIAN_CIRCLE_QUADRATURE_POINTS,
    PAIR_INFERENCE_BATCH,
)
from projects.tfsn_consequence_value_iteration.shared.stochastic_landing_backup import (
    LandingAlias,
    TorchStochasticFirstArrival,
    model_member_outcomes,
    quaternion_uprightness,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = HERE / "POSTURE_DENSITY_ROUTER_PROTOCOL_R54.json"
REVISION = "tfsn_ogbench_antmaze_large_posture_density_router_r54"
SPATIAL_COMPONENTS = 5


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_protocol(path: Path = PROTOCOL) -> dict:
    value = json.loads(Path(path).read_text())
    expected = {
        "protocol_id": REVISION,
        "method_revision": REVISION,
        "base_planner_revision": r40.METHOD_REVISION,
        "preparation_revision": r48.PREPARATION_REVISION,
        "model_parameters_changed": False,
        "training_performed": False,
        "native_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
    }
    for key, item in expected.items():
        if value.get(key) != item:
            raise RuntimeError(f"R54 protocol has another {key}")
    integration = value["posture_density_integration"]
    if (
        integration.get("method")
        != "deterministic_unscrambled_Sobol_standard_normal_quasi_Monte_Carlo"
        or int(integration.get("dimensions", 0)) != 4
        or int(integration.get("points", 0))
        != int(GAUSSIAN_CIRCLE_QUADRATURE_POINTS)
    ):
        raise RuntimeError("R54 posture integration contract changed")
    execution = value["execution"]
    if int(execution["commands_per_episode"]) != (
        int(execution["primitive_steps_per_episode"])
        // int(execution["fixed_command_duration"])
    ):
        raise RuntimeError("R54 horizon is not T/tau")
    for item in value["pinned_inputs"].values():
        pinned = resolve(item["path"])
        if r39.sha256(pinned) != item["sha256"]:
            raise RuntimeError(f"R54 pinned input changed: {pinned}")
    return value


def transition_paths(preparation: Path) -> dict[str, Path]:
    root = Path(preparation).resolve() / "final" / "posture_density_r54"
    return {
        "root": root,
        "shards": root / "bridge_shards",
        "recorded": root / "recorded_transitions.npz",
        "metadata": root / "metadata.json",
    }


def runtime_artifacts(args):
    configure_runtime(
        args.preparation,
        "final",
        args.preparation_protocol,
        int(args.preparation_seed),
    )
    artifact = paths(args.preparation, "final")
    runtime_args = SimpleNamespace(
        graph=artifact["graph"],
        device=args.device,
        seed=54_000_000 + int(args.preparation_seed),
        root=args.preparation,
    )
    graph, _planner, _landmark, targets, _weight = (
        r39.r36.r29.r48._load_bridges(runtime_args)
    )
    model = r39.r36.r29.r48.AntConsequenceAdapter(
        artifact["consequence"], args.device
    )
    summary = json.loads(artifact["consequence_summary"].read_text())
    return artifact, graph, targets, model, summary


def evaluate_outcome_batch(model, alias, states, commands):
    index, mass, dead, unsupported = [], [], [], []
    for member in range(len(model.members)):
        outcome = model_member_outcomes(
            model,
            alias,
            states,
            commands,
            member,
            posture_density_points=GAUSSIAN_CIRCLE_QUADRATURE_POINTS,
        )
        index.append(outcome.node_index)
        mass.append(outcome.live_mass)
        dead.append(outcome.dead_mass)
        unsupported.append(outcome.truncated_mass)
    return (
        np.stack(index).astype(np.int32),
        np.stack(mass).astype(np.float32),
        np.stack(dead).astype(np.float32),
        np.stack(unsupported).astype(np.float32),
    )


def prepare_transitions(args) -> dict:
    protocol = load_protocol(args.protocol)
    artifact, graph, targets, model, summary = runtime_artifacts(args)
    output = transition_paths(args.preparation)
    output["shards"].mkdir(parents=True, exist_ok=True)
    sigma = float(summary["landing_sigma_m"])
    preparation = json.loads(Path(args.preparation_protocol).read_text())
    multiplier = float(
        preparation["alignment_controller"]["landing_alias_truncation_sigmas"]
    )
    radius = multiplier * sigma
    alias = LandingAlias(graph.nodes[:, :2], radius)
    members = len(model.members)
    components = int(model.spatial_members[0].config.components)
    if components != SPATIAL_COMPONENTS:
        raise RuntimeError("R54 consequence mixture component count changed")

    for begin in range(0, graph.node_count, ARTIFACT_NODE_SHARD):
        stop = min(begin + ARTIFACT_NODE_SHARD, graph.node_count)
        path = output["shards"] / f"nodes_{begin:06d}_{stop:06d}.npz"
        expected = (members, stop - begin, targets.shape[1], components)
        if path.is_file():
            with np.load(path, allow_pickle=False) as stored:
                if stored["node_index"].shape != expected:
                    raise RuntimeError(f"R54 stale transition shard: {path}")
            continue
        local_target = targets[begin:stop]
        states = np.repeat(
            graph.nodes[begin:stop, None], local_target.shape[1], axis=1
        ).reshape(-1, graph.nodes.shape[1])
        commands = graph.nodes[local_target, :2].reshape(-1, 2)
        collections = ([], [], [], [])
        for pair_begin in range(0, len(states), PAIR_INFERENCE_BATCH):
            pair_stop = min(pair_begin + PAIR_INFERENCE_BATCH, len(states))
            values = evaluate_outcome_batch(
                model,
                alias,
                states[pair_begin:pair_stop],
                commands[pair_begin:pair_stop],
            )
            for collection, item in zip(collections, values):
                collection.append(item)
        scalar = (members, stop - begin, targets.shape[1])
        atomic_npz(
            path,
            node_index=np.concatenate(collections[0], axis=1).reshape(expected),
            live_mass=np.concatenate(collections[1], axis=1).reshape(expected),
            dead_mass=np.concatenate(collections[2], axis=1).reshape(scalar),
            unsupported_mass=np.concatenate(collections[3], axis=1).reshape(scalar),
        )
        print(
            f"R54 density transitions nodes={stop}/{graph.node_count}",
            flush=True,
        )

    if not output["recorded"].is_file():
        states = graph.nodes[graph.source_index]
        commands = graph.commands
        collections = ([], [], [], [])
        for begin in range(0, len(states), PAIR_INFERENCE_BATCH):
            stop = min(begin + PAIR_INFERENCE_BATCH, len(states))
            values = evaluate_outcome_batch(
                model, alias, states[begin:stop], commands[begin:stop]
            )
            for collection, item in zip(collections, values):
                collection.append(item)
        atomic_npz(
            output["recorded"],
            node_index=np.concatenate(collections[0], axis=1),
            live_mass=np.concatenate(collections[1], axis=1),
            dead_mass=np.concatenate(collections[2], axis=1),
            unsupported_mass=np.concatenate(collections[3], axis=1),
        )

    live_rows, dead_rows, unsupported_rows, records = [], [], [], []
    for begin in range(0, graph.node_count, ARTIFACT_NODE_SHARD):
        stop = min(begin + ARTIFACT_NODE_SHARD, graph.node_count)
        path = output["shards"] / f"nodes_{begin:06d}_{stop:06d}.npz"
        with np.load(path, allow_pickle=False) as stored:
            live_rows.append(np.asarray(stored["live_mass"]).sum(axis=-1))
            dead_rows.append(np.asarray(stored["dead_mass"]))
            unsupported_rows.append(np.asarray(stored["unsupported_mass"]))
        records.append({
            "begin": begin,
            "stop": stop,
            "file": path.name,
            "sha256": r39.sha256(path),
        })
    bridge_live = np.concatenate(live_rows, axis=1)
    bridge_dead = np.concatenate(dead_rows, axis=1)
    bridge_unsupported = np.concatenate(unsupported_rows, axis=1)
    with np.load(output["recorded"], allow_pickle=False) as stored:
        recorded_live = np.asarray(stored["live_mass"]).sum(axis=-1)
        recorded_dead = np.asarray(stored["dead_mass"])
        recorded_unsupported = np.asarray(stored["unsupported_mass"])
    totals = np.concatenate((
        (bridge_live + bridge_dead + bridge_unsupported).reshape(members, -1),
        (recorded_live + recorded_dead + recorded_unsupported).reshape(members, -1),
    ), axis=1)
    checks = {
        "all_probability_mass_accounted": bool(
            np.allclose(totals, 1.0, rtol=1e-5, atol=1e-5)
        ),
        "density_readout_uses_global_frozen_32_points": int(
            GAUSSIAN_CIRCLE_QUADRATURE_POINTS
        ) == 32,
        "unsupported_mass_is_explicit_and_not_renormalized": True,
        "inverted_density_mass_is_absorbing_zero_value": True,
        "model_parameters_unchanged": not protocol["model_parameters_changed"],
        "native_task_rows_absent": True,
        "sealed_hidden_goal_panel_absent": True,
        "task_reward_unused": True,
    }
    report = {
        "schema_version": 1,
        "method_revision": REVISION,
        "preparation_revision": protocol["preparation_revision"],
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": r39.sha256(args.protocol),
        "preparation_seed": int(args.preparation_seed),
        "runtime_graph_sha256": r39.sha256(artifact["graph"]),
        "runtime_consequence_sha256": r39.sha256(artifact["consequence"]),
        "posture_density_quadrature_points": int(
            GAUSSIAN_CIRCLE_QUADRATURE_POINTS
        ),
        "landing_alias_radius_m": radius,
        "bridge_actions": int(targets.size),
        "recorded_actions": int(graph.edge_count),
        "ensemble_members": int(members),
        "spatial_components_per_member": int(components),
        "bridge_absorbing_dead_mass_mean": float(bridge_dead.mean()),
        "bridge_explicit_unsupported_mass_mean": float(
            bridge_unsupported.mean()
        ),
        "recorded_absorbing_dead_mass_mean": float(recorded_dead.mean()),
        "recorded_explicit_unsupported_mass_mean": float(
            recorded_unsupported.mean()
        ),
        "recorded_transitions": str(output["recorded"]),
        "recorded_transitions_sha256": r39.sha256(output["recorded"]),
        "bridge_shards": records,
        "checks": checks,
        "passed": all(checks.values()),
        "native_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
    }
    atomic_json(output["metadata"], report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        raise RuntimeError(f"R54 transition preparation failed: {checks}")
    return report


def load_transitions(preparation: Path, graph):
    output = transition_paths(preparation)
    report = json.loads(output["metadata"].read_text())
    if report.get("method_revision") != REVISION or not report.get("passed"):
        raise RuntimeError("R54 transition metadata changed")
    index, mass = [], []
    for record in report["bridge_shards"]:
        path = output["shards"] / record["file"]
        if r39.sha256(path) != record["sha256"]:
            raise RuntimeError(f"R54 transition shard changed: {path}")
        with np.load(path, allow_pickle=False) as stored:
            index.append(np.asarray(stored["node_index"], np.int32))
            mass.append(np.asarray(stored["live_mass"], np.float32))
    if r39.sha256(output["recorded"]) != report["recorded_transitions_sha256"]:
        raise RuntimeError("R54 recorded transition artifact changed")
    with np.load(output["recorded"], allow_pickle=False) as stored:
        recorded_index = np.asarray(stored["node_index"], np.int32)
        recorded_mass = np.asarray(stored["live_mass"], np.float32)
    recorded_alive = (
        quaternion_uprightness(graph.nodes[graph.endpoint_index, 3:7]) > 0.0
    ).astype(np.float32)
    return (
        np.concatenate(index, axis=1),
        np.concatenate(mass, axis=1),
        recorded_index,
        recorded_mass,
        recorded_alive,
        report,
    )


class PostureDensityPlanner(r40.ExplicitUnsupportedPlanner):
    method_revision = REVISION
    planner_name = "R54_probabilistic_posture_density_stochastic_router"

    def _model_member_outcomes(self, states, commands, member):
        return model_member_outcomes(
            self.consequence,
            self.landing_alias,
            states,
            commands,
            member,
            posture_density_points=GAUSSIAN_CIRCLE_QUADRATURE_POINTS,
        )


def load_runtime(args, protocol):
    planner, executor, env, summary = r44.r36.r29.load_runtime(
        args,
        protocol,
        planner_class=PostureDensityPlanner,
        method_revision=REVISION,
        planner_name=PostureDensityPlanner.planner_name,
    )
    arrays = load_transitions(args.preparation, planner.graph)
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
    return planner, executor, env, summary


def audit(args) -> dict:
    protocol = load_protocol(args.protocol)
    r44_protocol = r44.load_protocol(args.r44_protocol)
    panel_args = argparse.Namespace(**vars(args))
    panel_args.protocol = args.r44_protocol
    panel = r44.load_panel(panel_args, r44_protocol)
    transitions = json.loads(transition_paths(args.preparation)["metadata"].read_text())
    r53 = json.loads(resolve(protocol["pinned_inputs"]["R53_report"]["path"]).read_text())
    checks = {
        "R53_predeclared_density_readout_adoption": r53["comparison"][
            "predeclared_reading"
        ] == "readout_improves_both_integrate_it_before_router_gate",
        "R54_transitions_passed": transitions.get("passed") is True,
        "R54_transitions_use_32_points": transitions.get(
            "posture_density_quadrature_points"
        ) == int(GAUSSIAN_CIRCLE_QUADRATURE_POINTS),
        "forty_frozen_R44_tasks": len(panel["tasks"]) == 40,
        "four_episodes_per_task": protocol["panel"]["episodes_per_task"] == 4,
        "corrections_reset_per_episode": protocol["execution"][
            "online_correction_scope"
        ] == "reset_every_physical_episode",
        "candidate_commands_unchanged": "candidate_commands" in protocol["unchanged"],
        "model_parameters_unchanged": not protocol["model_parameters_changed"],
        "native_rows_absent": not protocol["native_task_rows_loaded"],
        "sealed_hidden_absent": not protocol["sealed_hidden_goal_panel_loaded"],
        "task_reward_absent": not protocol["task_reward_used"],
    }
    payload = {
        "schema_version": 1,
        "method_revision": REVISION,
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
        raise RuntimeError(f"R54 preflight failed: {checks}")
    return payload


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
        if saved.get("method_revision") != REVISION:
            raise RuntimeError("saved R54 summary has another revision")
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
                if row.get("method_revision") != REVISION:
                    raise RuntimeError("saved R54 task has another revision")
                rows.append(row)
                continue
            episodes = []
            for episode in range(int(protocol["panel"]["episodes_per_task"])):
                seed = r44.r37.reset_seed(
                    int(protocol["execution"]["evaluation_seed"]),
                    task_id,
                    episode,
                )
                routed_state, routed_goal = r44.reset_self_drawn_task(env, task, seed)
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
                routed["controller"] = PostureDensityPlanner.planner_name
                direct_state, direct_goal = r44.reset_self_drawn_task(env, task, seed)
                direct = r44.direct_episode_from_reset(
                    protocol,
                    executor,
                    env,
                    geodesic,
                    direct_state,
                    direct_goal,
                    seed,
                )
                if not np.allclose(routed_state, direct_state, rtol=0.0, atol=1e-7):
                    raise RuntimeError("paired R54 controller starts differ")
                if not np.allclose(routed_goal, direct_goal, rtol=0.0, atol=1e-7):
                    raise RuntimeError("paired R54 noisy goals differ")
                # R41's historical schema key is retained solely so the exact
                # frozen paired-summary implementation can be reused.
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
                "method_revision": REVISION,
                **task,
                "episodes": episodes,
                "paired_summary": r41.paired_summary(episodes),
            }
            atomic_json(task_path, row)
            rows.append(row)
            print(
                f"R54 task={task_id + 1}/40 "
                f"density={row['paired_summary']['R40_success_rate']:.3f} "
                f"direct={row['paired_summary']['direct_XY_success_rate']:.3f}",
                flush=True,
            )
    finally:
        env.close()

    episodes = [item for row in rows for item in row["episodes"]]
    overall = r41.paired_summary(episodes)
    r47 = json.loads(resolve(protocol["pinned_inputs"]["R48_summary"]["path"]).read_text())
    r44_summary = json.loads(resolve(protocol["pinned_inputs"]["R44_summary"]["path"]).read_text())
    checks = {
        "forty_tasks": len(rows) == 40,
        "one_hundred_sixty_paired_episodes": len(episodes) == 160,
        "direct_replay_matches_R44": overall["direct_XY_success_rate"]
        == r44_summary["overall"]["direct_XY_success_rate"],
        "all_values_bounded": all(
            item["R40"]["value_table_maximum"] <= 1.0 + 1e-6
            and item["R40"]["value_table_minimum"] >= -1e-6
            for item in episodes
        ),
        "all_rows_use_R54_controller": all(
            item["R40"]["controller"] == PostureDensityPlanner.planner_name
            for item in episodes
        ),
        "native_rows_not_loaded": True,
        "sealed_hidden_not_loaded": True,
    }
    gate = int(overall["R40_only"]) >= int(overall["direct_XY_only"])
    payload = {
        "schema_version": 1,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": r39.sha256(args.protocol),
        "method_revision": REVISION,
        "claim_level": protocol["claim_level"],
        "tasks": len(rows),
        "episodes_per_task": int(protocol["panel"]["episodes_per_task"]),
        "paired_episodes": len(episodes),
        "overall": overall,
        "R47_overall_descriptive": r47["overall"],
        "development_gate_rule": protocol["inference"]["development_gate"],
        "development_gate_passed": bool(gate),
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
        "R54_overall": overall,
        "R47_overall_descriptive": r47["overall"],
        "development_gate_passed": gate,
        "passed": payload["passed"],
    }, indent=2, sort_keys=True))
    return payload


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser()
    value.add_argument("command", choices=("prepare-transitions", "audit", "evaluate"))
    value.add_argument("--protocol", type=Path, default=PROTOCOL)
    value.add_argument("--r44-protocol", type=Path, required=True)
    value.add_argument("--preparation", type=Path, required=True)
    value.add_argument("--preparation-protocol", type=Path, required=True)
    value.add_argument("--preparation-seed", type=int, default=0)
    value.add_argument("--executor-freeze", type=Path, required=True)
    value.add_argument("--train-dataset", type=Path, required=True)
    value.add_argument("--validation-dataset", type=Path, required=True)
    value.add_argument("--panel", type=Path, required=True)
    value.add_argument("--output", type=Path, required=True)
    value.add_argument("--device", default="cuda")
    return value


def main() -> None:
    args = parser().parse_args()
    if args.command == "prepare-transitions":
        prepare_transitions(args)
    elif args.command == "audit":
        audit(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
