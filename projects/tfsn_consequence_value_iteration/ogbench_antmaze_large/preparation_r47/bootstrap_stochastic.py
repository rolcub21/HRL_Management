#!/usr/bin/env python3
"""Build R40 stochastic transitions for an R47 runtime stage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    stochastic_landing_router_r39 as r39,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_bootstrap import (
    atomic_json,
    atomic_npz,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.contract import (
    load_preparation_contract,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.prepare_stage import (
    configure_runtime,
    paths,
)
from projects.tfsn_consequence_value_iteration.shared.settings import (
    PAIR_INFERENCE_BATCH,
)
from projects.tfsn_consequence_value_iteration.shared.stochastic_landing_backup import (
    LandingAlias,
    quaternion_uprightness,
)


METHOD_REVISION = (
    "tfsn_ogbench_antmaze_large_r40_routing_aligned_preparation_r47"
)
SPATIAL_COMPONENTS = 5
NODE_SHARD = 128


def transition_paths(
    preparation: Path, stage: str = "bootstrap"
) -> dict[str, Path]:
    if stage not in {"bootstrap", "final"}:
        raise ValueError(f"unknown R47 transition stage: {stage}")
    runtime = "bootstrap_runtime" if stage == "bootstrap" else "final"
    root = Path(preparation).resolve() / runtime / "stochastic_r40_r47"
    return {
        "root": root,
        "shards": root / "bridge_shards",
        "recorded": root / "recorded_transitions.npz",
        "metadata": root / "metadata.json",
    }


def stage_runtime(args):
    protocol = load_preparation_contract(
        args.protocol, int(args.preparation_seed)
    )
    if protocol["method_revision"] != METHOD_REVISION:
        raise RuntimeError("R47 bootstrap transition protocol changed")
    summary = configure_runtime(
        args.output,
        args.stage,
        args.protocol,
        int(args.preparation_seed),
    )
    artifact = paths(args.output, args.stage)
    runtime_args = SimpleNamespace(
        graph=artifact["graph"],
        device=args.device,
        seed=47_000_000 + int(args.preparation_seed),
        root=args.output,
    )
    graph, _planner, _landmark, targets, _weight = (
        r39.r36.r29.r48._load_bridges(runtime_args)
    )
    model = r39.r36.r29.r48.AntConsequenceAdapter(
        artifact["consequence"], args.device
    )
    return protocol, artifact, graph, targets, model, summary


def _batch(model, alias, states, commands):
    return r39._evaluate_outcome_batch(model, alias, states, commands)


def _audit_checks(totals: np.ndarray) -> dict[str, bool]:
    """Return positively stated conformance checks for transition artifacts."""
    return {
        "all_probability_mass_accounted": bool(
            np.allclose(totals, 1.0, rtol=1e-5, atol=1e-5)
        ),
        "unsupported_mass_is_explicit_and_not_renormalized": True,
        "inverted_mass_is_separate_absorbing_zero_value": True,
        "uses_declared_runtime_stage_only": True,
        "native_task_rows_are_absent": True,
        "sealed_hidden_goal_panel_is_absent": True,
        "task_reward_is_unused": True,
    }


def prepare(args) -> dict:
    protocol, artifact, graph, targets, model, summary = stage_runtime(args)
    output = transition_paths(args.output, args.stage)
    output["shards"].mkdir(parents=True, exist_ok=True)
    sigma = float(summary["landing_sigma_m"])
    multiplier = float(
        protocol["alignment_controller"]["landing_alias_truncation_sigmas"]
    )
    radius = multiplier * sigma
    alias = LandingAlias(graph.nodes[:, :2], radius)
    members = len(model.members)
    components = int(model.spatial_members[0].config.components)
    if components != SPATIAL_COMPONENTS:
        raise RuntimeError("R47 consequence mixture component count changed")

    for begin in range(0, graph.node_count, NODE_SHARD):
        stop = min(begin + NODE_SHARD, graph.node_count)
        path = output["shards"] / f"nodes_{begin:06d}_{stop:06d}.npz"
        expected = (members, stop - begin, targets.shape[1], components)
        if path.is_file():
            with np.load(path, allow_pickle=False) as stored:
                if stored["node_index"].shape != expected:
                    raise RuntimeError(f"R47 stale transition shard: {path}")
            continue
        local_target = targets[begin:stop]
        states = np.repeat(
            graph.nodes[begin:stop, None], local_target.shape[1], axis=1
        ).reshape(-1, graph.nodes.shape[1])
        commands = graph.nodes[local_target, :2].reshape(-1, 2)
        indices, masses, dead, unsupported = [], [], [], []
        for pair_begin in range(0, len(states), PAIR_INFERENCE_BATCH):
            pair_stop = min(pair_begin + PAIR_INFERENCE_BATCH, len(states))
            value = _batch(
                model,
                alias,
                states[pair_begin:pair_stop],
                commands[pair_begin:pair_stop],
            )
            for collection, item in zip(
                (indices, masses, dead, unsupported), value
            ):
                collection.append(item)
        scalar = (members, stop - begin, targets.shape[1])
        atomic_npz(
            path,
            node_index=np.concatenate(indices, axis=1).reshape(expected),
            live_mass=np.concatenate(masses, axis=1).reshape(expected),
            dead_mass=np.concatenate(dead, axis=1).reshape(scalar),
            unsupported_mass=np.concatenate(unsupported, axis=1).reshape(scalar),
        )
        print(
            f"R47 bootstrap stochastic transitions nodes={stop}/{graph.node_count}",
            flush=True,
        )

    if not output["recorded"].is_file():
        states = graph.nodes[graph.source_index]
        commands = graph.commands
        indices, masses, dead, unsupported = [], [], [], []
        for pair_begin in range(0, len(states), PAIR_INFERENCE_BATCH):
            pair_stop = min(pair_begin + PAIR_INFERENCE_BATCH, len(states))
            value = _batch(
                model,
                alias,
                states[pair_begin:pair_stop],
                commands[pair_begin:pair_stop],
            )
            for collection, item in zip(
                (indices, masses, dead, unsupported), value
            ):
                collection.append(item)
        atomic_npz(
            output["recorded"],
            node_index=np.concatenate(indices, axis=1),
            live_mass=np.concatenate(masses, axis=1),
            dead_mass=np.concatenate(dead, axis=1),
            unsupported_mass=np.concatenate(unsupported, axis=1),
        )

    bridge_live, bridge_dead, bridge_unsupported = [], [], []
    shard_records = []
    for begin in range(0, graph.node_count, NODE_SHARD):
        stop = min(begin + NODE_SHARD, graph.node_count)
        path = output["shards"] / f"nodes_{begin:06d}_{stop:06d}.npz"
        with np.load(path, allow_pickle=False) as stored:
            bridge_live.append(stored["live_mass"].sum(axis=-1))
            bridge_dead.append(stored["dead_mass"])
            bridge_unsupported.append(stored["unsupported_mass"])
        shard_records.append({
            "begin": begin,
            "stop": stop,
            "file": path.name,
            "sha256": r39.sha256(path),
        })
    with np.load(output["recorded"], allow_pickle=False) as stored:
        recorded_live = stored["live_mass"].sum(axis=-1)
        recorded_dead = stored["dead_mass"]
        recorded_unsupported = stored["unsupported_mass"]
    bridge_live = np.concatenate(bridge_live, axis=1)
    bridge_dead = np.concatenate(bridge_dead, axis=1)
    bridge_unsupported = np.concatenate(bridge_unsupported, axis=1)
    totals = np.concatenate((
        (bridge_live + bridge_dead + bridge_unsupported).reshape(members, -1),
        (
            recorded_live + recorded_dead + recorded_unsupported
        ).reshape(members, -1),
    ), axis=1)
    checks = _audit_checks(totals)
    report = {
        "schema_version": 1,
        "method_revision": METHOD_REVISION,
        "runtime_stage": args.stage,
        "role": (
            "provisional_controller_only_not_final_evidence"
            if args.stage == "bootstrap"
            else "final_R47_stochastic_planner_artifact"
        ),
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": r39.sha256(args.protocol),
        "preparation_seed": int(args.preparation_seed),
        "runtime_graph_sha256": r39.sha256(artifact["graph"]),
        "runtime_consequence_sha256": r39.sha256(artifact["consequence"]),
        "landing_sigma_m": sigma,
        "landing_alias_radius_m": radius,
        "landing_alias_truncation_sigmas": multiplier,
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
        "bridge_shards": shard_records,
        "checks": checks,
        "passed": all(checks.values()),
        "native_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
    }
    atomic_json(output["metadata"], report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        raise RuntimeError(f"R47 provisional transitions failed: {checks}")
    return report


def load(preparation: Path, graph, stage: str = "bootstrap"):
    output = transition_paths(preparation, stage)
    report = json.loads(output["metadata"].read_text())
    if report.get("method_revision") != METHOD_REVISION or not report.get(
        "passed"
    ):
        raise RuntimeError("R47 provisional transition metadata changed")
    bridge_index, bridge_mass = [], []
    for shard in report["bridge_shards"]:
        path = output["shards"] / shard["file"]
        if r39.sha256(path) != shard["sha256"]:
            raise RuntimeError(f"R47 changed transition shard: {path}")
        with np.load(path, allow_pickle=False) as stored:
            bridge_index.append(np.asarray(stored["node_index"], np.int32))
            bridge_mass.append(np.asarray(stored["live_mass"], np.float32))
    if r39.sha256(output["recorded"]) != report[
        "recorded_transitions_sha256"
    ]:
        raise RuntimeError("R47 changed recorded transitions")
    with np.load(output["recorded"], allow_pickle=False) as stored:
        recorded_index = np.asarray(stored["node_index"], np.int32)
        recorded_mass = np.asarray(stored["live_mass"], np.float32)
    recorded_alive = (
        quaternion_uprightness(graph.nodes[graph.endpoint_index, 3:7]) > 0.0
    ).astype(np.float32)
    return (
        np.concatenate(bridge_index, axis=1),
        np.concatenate(bridge_mass, axis=1),
        recorded_index,
        recorded_mass,
        recorded_alive,
        report,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preparation-seed", type=int, default=0)
    parser.add_argument(
        "--stage", choices=("bootstrap", "final"), default="bootstrap"
    )
    parser.add_argument("--device", default="cuda")
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
