#!/usr/bin/env python3
"""Fit provisional or final frozen-R74 artifacts from R23 collection."""

from __future__ import annotations

import argparse
import json
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np

# Reused Ant model/planning modules import gymnasium_robotics solely to
# register the historical Gymnasium environment. R23 never constructs that
# environment; it executes only OGBench dynamics. Keep the OGBench environment
# isolated instead of adding a second robotics package to this Python env.
if "gymnasium_robotics" not in sys.modules:
    sys.modules["gymnasium_robotics"] = types.ModuleType("gymnasium_robotics")

from projects.tfsn_consequence_value_iteration.antmaze import (
    aligned_factorized_consequence_r30 as r30,
)
from projects.tfsn_consequence_value_iteration.antmaze import (
    r48_rule_free_r39 as r48,
)
from projects.tfsn_consequence_value_iteration.antmaze import (
    r52_e549_preparation as r52,
)
from projects.tfsn_consequence_value_iteration.antmaze.factorized_consequence import (
    FactorizedConsequenceEnsemble,
    _train_head,
)
from projects.tfsn_consequence_value_iteration.antmaze.recorded_transition_planning import (
    consequence_inputs,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_bootstrap import (
    COMMANDS,
    TASKS,
    atomic_json,
    sha256,
    validate_shard,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.contract import (
    load_preparation_contract,
    stream_seed,
)
from projects.tfsn_consequence_value_iteration.shared.reliability import (
    recorded_transition_reliability,
)
from projects.tfsn_consequence_value_iteration.shared.settings import (
    BATCH_SIZE,
    BRIDGE_CANDIDATES,
    EPOCHS,
    LEARNING_RATE,
    RECORDED_EVIDENCE_PRIOR_WEIGHT,
    RECORDED_RELIABILITY_NEIGHBORS,
    VALIDATION_FRACTION,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PROTOCOL = HERE.parent / "PREPARATION_PROTOCOL.json"
STATE_DIM = 29
METHOD_REVISION = "tfsn_frozen_r74_ogbench_antmaze_large_preparation_r23"
CLAIM_LEVEL = "reward_free_ogbench_antmaze_large_seed0_preparation_and_development_only"
PHASES = {
    "bootstrap": (TASKS, COMMANDS),
    "acquisition": (80, 75),
    "return": (80, 75),
}


def paths(output: Path, stage: str) -> dict[str, Path]:
    root = Path(output).resolve()
    artifact = root / ("bootstrap_runtime" if stage == "bootstrap" else "final")
    return {
        "root": root,
        "artifact": artifact,
        "consequence": artifact / "consequence/consequence.pt",
        "consequence_summary": artifact / "consequence/summary.json",
        "runtime": artifact / "runtime",
        "graph": artifact / "runtime/recorded_transition_graph.npz",
    }


def phase_directory(output: Path, phase: str) -> Path:
    if phase == "bootstrap":
        return Path(output) / "collection/bootstrap"
    return Path(output) / f"collection/alignment/{phase}"


def stage_phases(stage: str) -> tuple[str, ...]:
    return ("bootstrap",) if stage == "bootstrap" else (
        "bootstrap", "acquisition", "return"
    )


def validate_generic_shard(path: Path, task: int, commands: int) -> dict:
    if commands == COMMANDS:
        return validate_shard(path, task)
    with np.load(path, allow_pickle=False) as stored:
        arrays = {name: stored[name] for name in stored.files}
    required = {
        "states": (commands, 101, STATE_DIM),
        "commands": (commands, 2),
        "task_id": (commands,),
        "episode_id": (commands,),
        "command_index": (commands,),
        "reset_seed": (commands,),
    }
    if set(arrays) != set(required):
        raise RuntimeError(f"R23 aligned shard keys changed in {path}")
    for name, shape in required.items():
        if arrays[name].shape != shape or not np.isfinite(arrays[name]).all():
            raise RuntimeError(f"invalid R23 aligned {name} in {path}")
    if not np.all(arrays["task_id"] == int(task)):
        raise RuntimeError(f"R23 aligned task id changed in {path}")
    index = np.arange(commands)
    if not np.array_equal(arrays["episode_id"], index // 10):
        raise RuntimeError(f"R23 aligned episode ids changed in {path}")
    if not np.array_equal(arrays["command_index"], index % 10):
        raise RuntimeError(f"R23 aligned command ids changed in {path}")
    return arrays


def load_rows(output: Path, stage: str):
    starts, commands, endpoints, task_ids, source_ids = [], [], [], [], []
    phases = stage_phases(stage)
    for source, phase in enumerate(phases):
        tasks, count = PHASES[phase]
        directory = phase_directory(output, phase)
        for task in range(tasks):
            shard = validate_generic_shard(
                directory / f"part_{task:05d}.npz", task, count
            )
            starts.append(shard["states"][:, 0])
            commands.append(shard["commands"])
            endpoints.append(shard["states"][:, -1])
            task_ids.append(np.full(count, source * 1_000_000 + task, np.int64))
            source_ids.append(np.full(count, source, np.int16))
    return (
        np.concatenate(starts),
        np.concatenate(commands),
        np.concatenate(endpoints),
        np.concatenate(task_ids),
        np.concatenate(source_ids),
        phases,
    )


def grouped_split(task_id, source_id, source_count: int, seed: int):
    rng = np.random.default_rng(int(seed))
    held = []
    for source in range(source_count):
        groups = rng.permutation(np.unique(task_id[source_id == source]))
        count = max(1, int(round(VALIDATION_FRACTION * len(groups))))
        held.extend(groups[:count].tolist())
    validation = np.isin(task_id, held)
    return np.flatnonzero(~validation), np.flatnonzero(validation), held


def configure_runtime(
    output: Path, stage: str, protocol_path: Path = PROTOCOL,
    preparation_seed: int = 0,
) -> dict:
    artifact = paths(output, stage)
    summary = json.loads(artifact["consequence_summary"].read_text())
    if summary["checkpoint_sha256"] != sha256(artifact["consequence"]):
        raise RuntimeError("R23 consequence checkpoint changed")
    protocol = load_preparation_contract(protocol_path, preparation_seed)
    r48.REFERENCE = (ROOT / protocol["method_reference"]).resolve()
    r48.METHOD_REVISION = protocol["method_revision"]
    r48.PREPARATION_CLAIM_LEVEL = protocol["claim_level"]
    r48.R30_CHECKPOINT = artifact["consequence"]
    r48.R30_SUMMARY = artifact["consequence_summary"]
    r48.SIGMA = float(summary["landing_sigma_m"])
    r48.CANDIDATE_BUDGET = int(BRIDGE_CANDIDATES)
    r48.configure_result_directory(artifact["runtime"])
    r48._bind_adapter()
    return summary


def train_consequence(args: argparse.Namespace) -> dict:
    protocol = load_preparation_contract(
        args.protocol, args.preparation_seed
    )
    artifact = paths(args.output, args.stage)
    r48.REFERENCE = (ROOT / protocol["method_reference"]).resolve()
    if artifact["consequence"].is_file() and artifact["consequence_summary"].is_file():
        configure_runtime(
            args.output, args.stage, args.protocol, args.preparation_seed
        )
        report = json.loads(artifact["consequence_summary"].read_text())
        print(json.dumps({**report, "resumed": True}, indent=2))
        return report
    states, commands, endpoints, task_id, source_id, phases = load_rows(
        args.output, args.stage
    )
    train_index, validation_index, held = grouped_split(
        task_id, source_id, len(phases),
        stream_seed(74_000, args.preparation_seed),
    )
    inputs = consequence_inputs(states, commands)
    spatial_target = endpoints[:, :2] - commands
    posture_input = np.concatenate((inputs, endpoints[:, :2]), axis=1)
    posture_target = endpoints[:, 2:]
    started = time.time()
    spatial = _train_head(
        inputs, spatial_target, train_index, validation_index,
        stream_seed(75_001, args.preparation_seed),
        args.device, EPOCHS, BATCH_SIZE, LEARNING_RATE,
        f"OGBench R23 {args.stage} spatial",
    )
    posture = _train_head(
        posture_input, posture_target, train_index, validation_index,
        stream_seed(75_002, args.preparation_seed),
        args.device, EPOCHS, BATCH_SIZE, LEARNING_RATE,
        f"OGBench R23 {args.stage} posture",
    )
    payload = {
        "artifact_type": "factorized_ant_consequence",
        "method_revision": protocol["method_revision"],
        "artifact_stage": args.stage,
        "claim_level": protocol["claim_level"],
        "method_reference": str(r48.REFERENCE),
        "preparation_seed": int(args.preparation_seed),
        "executor_checkpoint_sha256": args.executor_checkpoint_sha256,
        "spatial_parameterization": "endpoint_xy_minus_command",
        "posture_parameterization": "absolute_endpoint_posture",
        "factorization": "P(endpoint_xy-command|state,command) times P(endpoint_posture|state,command,endpoint_xy)",
        "training_source": list(phases),
        "training_commands": int(len(train_index)),
        "validation_commands": int(len(validation_index)),
        "split_seed": stream_seed(74_000, args.preparation_seed),
        "training_seed": stream_seed(75_000, args.preparation_seed),
        "split": "grouped_by_collection_task_within_source",
        "held_out_task_groups": [int(value) for value in held],
        "base_input_mean": spatial["input_mean"],
        "base_input_std": spatial["input_std"],
        "spatial_target_mean": spatial["target_mean"],
        "spatial_target_std": spatial["target_std"],
        "posture_input_mean": posture["input_mean"],
        "posture_input_std": posture["input_std"],
        "posture_target_mean": posture["target_mean"],
        "posture_target_std": posture["target_std"],
        "spatial_config": spatial["config"],
        "posture_config": posture["config"],
        "spatial_member_states": spatial["member_states"],
        "posture_member_states": posture["member_states"],
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
    }
    r52.atomic_torch(artifact["consequence"], payload)
    model = FactorizedConsequenceEnsemble(artifact["consequence"], args.device)
    sigma, sigma_rows = r30.landing_precision(
        model, states[validation_index], commands[validation_index]
    )
    predicted = r52._spatial_expected_endpoint(
        model, states[validation_index], commands[validation_index]
    )
    error = np.linalg.norm(predicted - endpoints[validation_index, :2], axis=1)
    report = {
        "schema_version": 1,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256(args.protocol),
        "method_reference": str(r48.REFERENCE),
        "method_reference_sha256": sha256(r48.REFERENCE),
        "method_revision": protocol["method_revision"],
        "artifact_stage": args.stage,
        "claim_level": protocol["claim_level"],
        "declared_deviations": protocol["declared_deviations"],
        "preparation_seed": int(args.preparation_seed),
        "oracle_inputs": [],
        "checkpoint": str(artifact["consequence"]),
        "checkpoint_sha256": sha256(artifact["consequence"]),
        "executor_checkpoint_sha256": args.executor_checkpoint_sha256,
        "rows": int(len(states)),
        "training_commands": int(len(train_index)),
        "validation_commands": int(len(validation_index)),
        "source_names": list(phases),
        "landing_sigma_m": float(sigma),
        "landing_sigma_estimator": "held_out_mean_ensemble_and_mixture_weighted_within_mode_radial_scale",
        "endpoint_error_mean_m": float(error.mean()),
        "endpoint_error_median_m": float(np.median(error)),
        "endpoint_error_p90_m": float(np.quantile(error, 0.9)),
        "landing_scale_p90_m": float(np.quantile(sigma_rows, 0.9)),
        "native_task_rows_accessed": False,
        "native_task_goals_accessed": False,
        "task_reward_used": False,
        "wall_clock_seconds": time.time() - started,
    }
    atomic_json(artifact["consequence_summary"], report)
    print(json.dumps(report, indent=2))
    return report


def ensure_phase_manifests(
    output: Path, stage: str, protocol: dict
) -> list[Path]:
    directories = []
    for phase in stage_phases(stage):
        tasks, count = PHASES[phase]
        directory = phase_directory(output, phase)
        parts = []
        for task in range(tasks):
            path = directory / f"part_{task:05d}.npz"
            validate_generic_shard(path, task, count)
            parts.append({"file": path.name, "commands": count, "sha256": sha256(path)})
        atomic_json(directory / "manifest.json", {
            "schema_version": 1,
            "method_revision": protocol["method_revision"],
            "preparation_seed": int(protocol["preparation_seed"]),
            "phase": phase,
            "tasks": tasks,
            "commands_per_task": count,
            "commands": tasks * count,
            "parts": parts,
            "executor_checkpoint_sha256": args_executor_hash(output),
            "task_reward_used": False,
            "hidden_goals_used": False,
        })
        directories.append(directory.resolve())
    return directories


def args_executor_hash(output: Path) -> str:
    freeze = json.loads((HERE.parent / "EXECUTOR_FREEZE.json").read_text())
    return freeze["checkpoint_sha256"]


def prepare_graph(args: argparse.Namespace) -> dict:
    protocol = load_preparation_contract(
        args.protocol, args.preparation_seed
    )
    summary = configure_runtime(
        args.output, args.stage, args.protocol, args.preparation_seed
    )
    artifact = paths(args.output, args.stage)
    if artifact["graph"].is_file() and artifact["graph"].with_suffix(".json").is_file():
        graph = r48.verify_graph(artifact["graph"])
        report = {"artifact": str(artifact["graph"]), "nodes": graph.node_count, "edges": graph.edge_count, "resumed": True}
        print(json.dumps(report, indent=2))
        return report
    states, commands, endpoints, _task, _source, phases = load_rows(
        args.output, args.stage
    )
    reward_free_rounds = ensure_phase_manifests(
        args.output, args.stage, protocol
    )
    model = FactorizedConsequenceEnsemble(artifact["consequence"], args.device)
    state_scale = model.input_std[:STATE_DIM].copy()
    state_scale[:2] = float(r48.SIGMA)
    nodes, inverse = np.unique(
        np.concatenate((states, endpoints), axis=0), axis=0, return_inverse=True
    )
    count = len(states)
    source_index, endpoint_index = inverse[:count], inverse[count:]
    reliability, empirical, support = recorded_transition_reliability(
        states, commands, endpoints, state_scale, r48.SIGMA
    )
    out_degree = np.bincount(source_index, minlength=len(nodes))
    graph = r48.ManifestRecordedTransitionGraph(
        nodes, source_index, endpoint_index, commands, reliability, state_scale,
        metadata={
            "method_revision": protocol["method_revision"],
            **r48.manifest_contract(),
            "artifact_stage": args.stage,
            "claim_level": protocol["claim_level"],
            "preparation_seed": int(args.preparation_seed),
            "node_source": "all_exact_reward_free_command_boundary_states",
            "edge_source": "all_exact_reward_free_recorded_transitions",
            "reward_free_rounds": [str(path) for path in reward_free_rounds],
            "executor_checkpoint_sha256": args.executor_checkpoint_sha256,
            "recorded_reliability_neighbors": RECORDED_RELIABILITY_NEIGHBORS,
            "recorded_evidence_prior_weight": RECORDED_EVIDENCE_PRIOR_WEIGHT,
            "recorded_reliability_estimator": "shared_kernel_posterior_of_repeatable_realized_deltas",
            "reliability_empirical_mean": float(empirical.mean()),
            "reliability_support_median": float(np.median(support)),
            "deployed_consequence_sha256": sha256(artifact["consequence"]),
            "field_sigma_m": float(r48.SIGMA),
            "node_count": int(len(nodes)),
            "edge_count": int(count),
            "fraction_edges_with_recorded_continuation": float(np.mean(out_degree[endpoint_index] > 0)),
            "exact_recorded_start_reconstruction_max_error": float(np.abs(nodes[source_index] - states).max()),
            "exact_recorded_endpoint_reconstruction_max_error": float(np.abs(nodes[endpoint_index] - endpoints).max()),
            "task_reward_used": False,
            "hidden_goals_used": False,
            "oracle_inputs": [],
        },
    )
    graph.save(artifact["graph"])
    r48.verify_graph(artifact["graph"])
    report = {
        "artifact": str(artifact["graph"]),
        "artifact_sha256": sha256(artifact["graph"]),
        "nodes": graph.node_count,
        "edges": graph.edge_count,
        "collection_phases": list(phases),
        "reliability_mean": float(reliability.mean()),
        "landing_sigma_m": float(r48.SIGMA),
        "executor_checkpoint_sha256": args.executor_checkpoint_sha256,
    }
    print(json.dumps(report, indent=2))
    return report


def preparation_args(args: argparse.Namespace):
    configure_runtime(
        args.output, args.stage, args.protocol, args.preparation_seed
    )
    artifact = paths(args.output, args.stage)
    return SimpleNamespace(
        graph=artifact["graph"], device=args.device,
        seed=stream_seed(75_000, args.preparation_seed), root=args.output,
    )


def prepare_runtime(args: argparse.Namespace) -> None:
    train_consequence(args)
    prepare_graph(args)
    runtime_args = preparation_args(args)
    r48.command_prepare_mobility(runtime_args)
    r48.command_prepare_bridges(runtime_args)
    r48.command_prepare_passage(runtime_args)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("bootstrap", "final"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--executor-checkpoint-sha256", required=True)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--preparation-seed", type=int, default=0)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("train-consequence").set_defaults(func=train_consequence)
    commands.add_parser("prepare-graph").set_defaults(func=prepare_graph)
    commands.add_parser("prepare-runtime").set_defaults(func=prepare_runtime)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
