#!/usr/bin/env python3
"""R60: exact R59 bridge lineage and external consequence calibration.

This is an offline diagnostic.  It reconstructs the deployed seed-0 R55/R59
stochastic first-arrival values, follows exact value-maximizing actions through
their exact limiting ensemble-member ties, and evaluates the maximizing model
bridges against all completed seed-1 routing-aligned transitions.  It performs
no rollout, training, model update, or planner choice.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = HERE / "R55_BRIDGE_LINEAGE_PROTOCOL_R60.json"
REVISION = "tfsn_ogbench_antmaze_large_r55_bridge_lineage_r60"
TABLE_NAMES = ("full_graph", "recorded_only", "target_recursive")
PHASES = ("acquisition", "return", "pooled")


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def atomic_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def distribution(values) -> dict:
    array = np.asarray(values, np.float64).reshape(-1)
    array = array[np.isfinite(array)]
    if not len(array):
        return {
            "count": 0, "mean": None, "minimum": None,
            "q10": None, "q50": None, "q90": None, "maximum": None,
        }
    return {
        "count": int(len(array)),
        "mean": float(array.mean()),
        "minimum": float(array.min()),
        "q10": float(np.quantile(array, 0.1)),
        "q50": float(np.quantile(array, 0.5)),
        "q90": float(np.quantile(array, 0.9)),
        "maximum": float(array.max()),
    }


def command_key(command: np.ndarray) -> bytes:
    return np.asarray(command, np.float32).reshape(2).astype(
        "<f4", copy=False
    ).tobytes()


def group_equivalent_bridge_columns(
    commands: np.ndarray, columns: np.ndarray
) -> list[list[int]]:
    groups: dict[bytes, list[int]] = {}
    for raw in np.asarray(columns, np.int64).reshape(-1):
        column = int(raw)
        groups.setdefault(command_key(commands[column]), []).append(column)
    return [sorted(groups[key]) for key in sorted(groups)]


def consequence_kernel_log_weight(
    starts_xy: np.ndarray,
    executed_commands: np.ndarray,
    source_xy: np.ndarray,
    command_xy: np.ndarray,
    sigma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Two-factor consequence-input kernel, explicitly not R39's link kernel."""
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise ValueError("R60 sigma must be positive and finite")
    starts = np.asarray(starts_xy, np.float64).reshape(-1, 2)
    commands = np.asarray(executed_commands, np.float64).reshape(-1, 2)
    source = np.asarray(source_xy, np.float64).reshape(2)
    command = np.asarray(command_xy, np.float64).reshape(2)
    if len(starts) != len(commands):
        raise ValueError("R60 external starts and commands do not align")
    squared = np.square((starts - source[None]) / sigma).sum(axis=1)
    squared += np.square((commands - command[None]) / sigma).sum(axis=1)
    return -0.5 * squared, squared


def kernel_calibration_summary(
    log_weight: np.ndarray,
    squared_distance: np.ndarray,
    outcome_value: np.ndarray,
    observed_dead: np.ndarray,
    observed_alive_unaliased: np.ndarray,
    model_q_member: np.ndarray,
    prior_weight: float = 1.0,
) -> dict:
    """No-cutoff support, raw endpoint outcome, and exact prior-one posterior."""
    logw = np.asarray(log_weight, np.float64).reshape(-1)
    distance = np.asarray(squared_distance, np.float64).reshape(-1)
    outcome = np.asarray(outcome_value, np.float64).reshape(-1)
    dead = np.asarray(observed_dead, np.float64).reshape(-1)
    unaliased = np.asarray(observed_alive_unaliased, np.float64).reshape(-1)
    prior = np.asarray(model_q_member, np.float64).reshape(-1)
    if not (
        len(logw) == len(distance) == len(outcome) == len(dead)
        == len(unaliased) and len(logw) > 0
    ):
        raise ValueError("R60 calibration arrays do not align")
    if not all(np.isfinite(row).all() for row in (
        logw, distance, outcome, dead, unaliased, prior
    )):
        raise ValueError("R60 calibration input is non-finite")
    if prior_weight <= 0.0:
        raise ValueError("R60 prior weight must be positive")
    raw_weight = np.exp(logw)
    positive_weight_rows = int(np.count_nonzero(raw_weight > 0.0))
    maximum_log = float(logw.max())
    scaled = np.exp(logw - maximum_log)
    scaled_sum = float(scaled.sum())
    normalized = scaled / scaled_sum
    log_support = maximum_log + math.log(scaled_sum)
    support = float(math.exp(log_support)) if log_support > -745.0 else 0.0
    maximum_weight = float(math.exp(maximum_log)) if maximum_log > -745.0 else 0.0
    empirical_q = float(np.dot(normalized, outcome))
    dead_mass = float(np.dot(normalized, dead))
    unaliased_mass = float(np.dot(normalized, unaliased))
    alive_aliased_mass = float(1.0 - dead_mass - unaliased_mass)
    if abs(alive_aliased_mass + dead_mass + unaliased_mass - 1.0) > 1e-12:
        raise RuntimeError("R60 external endpoint mass is incomplete")
    if support > 0.0:
        evidence_sum = support * empirical_q
        posterior = (
            float(prior_weight) * prior + evidence_sum
        ) / (float(prior_weight) + support)
    else:
        posterior = prior.copy()
    return {
        "rows": int(len(logw)),
        "kernel_support": support,
        "log_kernel_support": float(log_support),
        "maximum_kernel_weight": maximum_weight,
        "positive_float64_kernel_rows": positive_weight_rows,
        "effective_sample_size": float(
            scaled_sum**2 / np.square(scaled).sum()
        ),
        "nearest_standardized_kernel_distance": float(
            np.sqrt(distance.min())
        ),
        "raw_kernel_weighted_realized_Q": empirical_q,
        "kernel_weighted_alive_aliased_mass": alive_aliased_mass,
        "kernel_weighted_dead_mass": dead_mass,
        "kernel_weighted_alive_unaliased_mass": unaliased_mass,
        "mass_accounting_sum": float(
            alive_aliased_mass + dead_mass + unaliased_mass
        ),
        "model_pessimistic_Q": float(prior.min()),
        "model_minus_external_Q": float(prior.min() - empirical_q),
        "posterior_member_Q": posterior.astype(float).tolist(),
        "posterior_pessimistic_Q": float(posterior.min()),
    }


def load_contract(path: Path = PROTOCOL) -> tuple[dict, dict[str, Path]]:
    protocol = json.loads(Path(path).read_text())
    expected = {
        "protocol_id": REVISION,
        "audit_revision": REVISION,
        "method_revision_under_diagnosis": (
            "tfsn_ogbench_antmaze_large_target_candidate_router_r55"
        ),
        "preparation_revision_under_diagnosis": (
            "tfsn_ogbench_antmaze_large_r40_routing_aligned_preparation_r47"
        ),
        "preparation_seed_under_diagnosis": 0,
        "external_evidence_preparation_seed": 1,
        "acceptance_gate": None,
        "model_parameters_changed": False,
        "planner_choices_changed": False,
        "training_performed": False,
        "rollouts_performed": False,
        "native_task_rows_loaded": False,
        "native_task_coordinates_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
        "environment_reward_consumed": False,
        "task_gradient_updates": 0,
    }
    for key, value in expected.items():
        if protocol.get(key) != value:
            raise RuntimeError(f"R60 protocol has another {key}")
    external = protocol["external_evidence"]
    if not (
        "consequence-model_input_kernel" in external["kernel_role"]
        and "not_the_deployed_three-factor" in external["kernel_role"]
        and "executed_command-command" in external["calibration_kernel"]
        and external["model_prior_weight"] == 1.0
        and external["no_support_cutoff"] is True
    ):
        raise RuntimeError("R60 external consequence calibration changed")
    selected = [tuple(map(int, row)) for row in protocol["selected_episode_keys"]]
    primary = [
        tuple(map(int, row))
        for row in protocol["primary_continuation_dominant_episode_keys"]
    ]
    negative = [tuple(map(int, row)) for row in protocol[
        "negative_control_episode_keys"
    ]]
    if (
        len(selected) != 9 or len(set(selected)) != 9
        or len(primary) != 8 or len(set(primary)) != 8
        or len(negative) != 1 or set(primary) | set(negative) != set(selected)
    ):
        raise RuntimeError("R60 R59 population changed")
    pinned: dict[str, Path] = {}
    for name, row in protocol["pinned_inputs"].items():
        source = resolve(row["path"])
        if not source.is_file() or sha256(source) != row["sha256"]:
            raise RuntimeError(f"R60 pinned input changed: {name}")
        pinned[name] = source
    if sha256(resolve(protocol["method_reference"])) != protocol[
        "method_reference_sha256"
    ]:
        raise RuntimeError("R60 method reference changed")
    return protocol, pinned


def _validate_external_shard(path: Path, task: int) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as stored:
        required = {
            "states", "commands", "task_id", "episode_id",
            "command_index", "reset_seed",
        }
        if set(stored.files) != required:
            raise RuntimeError(f"R60 seed1 shard schema changed: {path}")
        rows = {name: np.asarray(stored[name]) for name in stored.files}
    expected = {
        "states": (75, 101, 29), "commands": (75, 2),
        "task_id": (75,), "episode_id": (75,),
        "command_index": (75,), "reset_seed": (75,),
    }
    for name, shape in expected.items():
        if rows[name].shape != shape or not np.isfinite(rows[name]).all():
            raise RuntimeError(f"R60 invalid seed1 {name}: {path}")
    index = np.arange(75)
    if not (
        np.all(rows["task_id"] == int(task))
        and np.array_equal(rows["episode_id"], index // 10)
        and np.array_equal(rows["command_index"], index % 10)
    ):
        raise RuntimeError(f"R60 seed1 shard indexing changed: {path}")
    return rows


def load_external_phase(
    manifest_path: Path,
    phase: str,
    executor_checkpoint_sha256: str,
) -> dict[str, np.ndarray]:
    manifest = json.loads(Path(manifest_path).read_text())
    expected = {
        "commands": 6000, "commands_per_task": 75, "tasks": 80,
        "phase": phase, "preparation_seed": 1,
        "method_revision": (
            "tfsn_ogbench_antmaze_large_r40_routing_aligned_preparation_r47"
        ),
        "hidden_goals_used": False, "task_reward_used": False,
        "executor_checkpoint_sha256": executor_checkpoint_sha256,
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise RuntimeError(f"R60 seed1 {phase} manifest changed {key}")
    if len(manifest.get("parts", [])) != 80:
        raise RuntimeError(f"R60 seed1 {phase} part count changed")
    starts, commands, endpoints = [], [], []
    for task, row in enumerate(manifest["parts"]):
        path = Path(manifest_path).parent / row["file"]
        if not (
            row["file"] == f"part_{task:05d}.npz"
            and int(row["commands"]) == 75
            and sha256(path) == row["sha256"]
        ):
            raise RuntimeError(f"R60 seed1 {phase} part changed: {task}")
        arrays = _validate_external_shard(path, task)
        starts.append(arrays["states"][:, 0].astype(np.float32, copy=False))
        commands.append(arrays["commands"].astype(np.float32, copy=False))
        endpoints.append(arrays["states"][:, -1].astype(np.float32, copy=False))
    return {
        "starts": np.concatenate(starts),
        "commands": np.concatenate(commands),
        "endpoints": np.concatenate(endpoints),
    }


def load_external_evidence(pinned: dict[str, Path]) -> dict[str, dict]:
    seed0_audit = json.loads(
        pinned["seed0_final_specification_audit"].read_text()
    )
    seed1_audit = json.loads(
        pinned["seed1_final_specification_audit"].read_text()
    )
    if not (
        seed0_audit.get("passed") is True
        and int(seed0_audit.get("preparation_seed", -1)) == 0
        and seed1_audit.get("passed") is True
        and int(seed1_audit.get("preparation_seed", -1)) == 1
    ):
        raise RuntimeError("R60 seed0/seed1 final specification audit failed")
    executor_checkpoint_sha256 = seed1_audit.get(
        "executor_checkpoint_sha256"
    )
    if not (
        isinstance(executor_checkpoint_sha256, str)
        and len(executor_checkpoint_sha256) == 64
        and seed0_audit.get("executor_checkpoint_sha256")
        == executor_checkpoint_sha256
    ):
        raise RuntimeError("R60 seed0/seed1 executor checkpoint changed")
    acquisition = load_external_phase(
        pinned["seed1_acquisition_manifest"], "acquisition",
        executor_checkpoint_sha256,
    )
    returning = load_external_phase(
        pinned["seed1_return_manifest"], "return",
        executor_checkpoint_sha256,
    )
    pooled = {
        key: np.concatenate((acquisition[key], returning[key]), axis=0)
        for key in acquisition
    }
    return {
        "acquisition": acquisition,
        "return": returning,
        "pooled": pooled,
        "executor_checkpoint_sha256": executor_checkpoint_sha256,
    }


def load_r59(protocol: dict, pinned: dict[str, Path]) -> tuple[dict, dict]:
    report = json.loads(pinned["R59_report"].read_text())
    if not (
        report.get("passed") is True
        and report.get("replay_acceptance_passed") is True
        and int(report.get("exactly_reproduced_episodes", -1)) == 9
        and report.get("diagnostic_tables") == list(TABLE_NAMES)
    ):
        raise RuntimeError("R60 pinned R59 report changed its premise")
    expected = [tuple(map(int, row)) for row in protocol["selected_episode_keys"]]
    actual = [(int(row["task_id"]), int(row["episode"])) for row in report["rows"]]
    if actual != expected:
        raise RuntimeError("R60 R59 report population or order changed")
    with np.load(pinned["R59_artifact"], allow_pickle=False) as stored:
        artifact = {name: np.asarray(stored[name]) for name in stored.files}
    if artifact["table_names"].tolist() != list(TABLE_NAMES):
        raise RuntimeError("R60 R59 table order changed")
    artifact_keys = list(zip(
        artifact["task_id"].astype(int).tolist(),
        artifact["episode"].astype(int).tolist(),
    ))
    if artifact_keys != expected or artifact["component_alias_node"].shape != (
        9, 2, 3, 5
    ):
        raise RuntimeError("R60 R59 decision artifact changed")
    return report, artifact


def node_field(nodes_xy: np.ndarray, goal_xy: np.ndarray, sigma: float) -> np.ndarray:
    xy = np.asarray(nodes_xy, np.float32).reshape(-1, 2)
    goal = np.asarray(goal_xy, np.float32).reshape(2)
    squared = np.square(xy - goal).sum(axis=1)
    return np.exp(-squared / (2 * float(sigma) ** 2)).astype(np.float32)


def load_bridge_auxiliary(preparation: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load dead/unsupported tensors while validating every R54 shard hash."""
    metadata_path = Path(preparation) / "final/posture_density_r54/metadata.json"
    metadata = json.loads(metadata_path.read_text())
    shard_root = metadata_path.parent / "bridge_shards"
    dead, unsupported = [], []
    for row in metadata["bridge_shards"]:
        path = shard_root / row["file"]
        if sha256(path) != row["sha256"]:
            raise RuntimeError(f"R60 R54 bridge shard changed: {path}")
        with np.load(path, allow_pickle=False) as stored:
            dead.append(np.asarray(stored["dead_mass"], np.float32))
            unsupported.append(np.asarray(stored["unsupported_mass"], np.float32))
    return np.concatenate(dead, axis=1), np.concatenate(unsupported, axis=1)


def recorded_edge_index(source_index: np.ndarray, node_count: int):
    source = np.asarray(source_index, np.int64)
    order = np.argsort(source, kind="stable")
    count = np.bincount(source, minlength=int(node_count))
    offset = np.concatenate((np.zeros(1, np.int64), np.cumsum(count)))
    return order, offset


def bitwise_float32_equal(left: float, right: float) -> bool:
    return np.asarray([left], np.float32).tobytes() == np.asarray(
        [right], np.float32
    ).tobytes()


def maximizing_actions(
    solver,
    graph,
    targets: np.ndarray,
    contact_tensor,
    previous_tensor,
    expected_value: float,
    source_node: int,
    edge_order: np.ndarray,
    edge_offset: np.ndarray,
    bridge_dead: np.ndarray,
    bridge_unsupported: np.ndarray,
) -> tuple[list[dict], dict]:
    """Every non-equivalent exact action maximizer and its limiting members."""
    import torch

    node = int(source_node)
    with torch.inference_mode():
        bridge_members = []
        for member in range(int(solver.members)):
            endpoint = solver._endpoint_value(
                contact_tensor,
                previous_tensor,
                solver.bridge_index[member, node],
            )
            bridge_members.append(
                (solver.bridge_mass[member, node] * endpoint).sum(dim=-1)
            )
        bridge_member_tensor = torch.stack(bridge_members)
        bridge_q_tensor = bridge_member_tensor.amin(dim=0)
        begin, stop = int(edge_offset[node]), int(edge_offset[node + 1])
        recorded_edges = np.asarray(edge_order[begin:stop], np.int64)
        recorded_member_tensor = None
        recorded_q_tensor = None
        if len(recorded_edges):
            edge_tensor = torch.as_tensor(
                recorded_edges, dtype=torch.long, device=solver.device
            )
            empirical = solver._endpoint_value(
                contact_tensor,
                previous_tensor,
                solver.recorded_endpoint[edge_tensor],
            ) * solver.recorded_endpoint_alive[edge_tensor]
            recorded_members = []
            for member in range(int(solver.members)):
                model_endpoint = solver._endpoint_value(
                    contact_tensor,
                    previous_tensor,
                    solver.recorded_index[member, edge_tensor],
                )
                model_value = (
                    solver.recorded_mass[member, edge_tensor]
                    * model_endpoint
                ).sum(dim=-1)
                recorded_members.append(
                    solver.recorded_reliability[edge_tensor] * empirical
                    + (1.0 - solver.recorded_reliability[edge_tensor])
                    * model_value
                )
            recorded_member_tensor = torch.stack(recorded_members)
            recorded_q_tensor = recorded_member_tensor.amin(dim=0)
            maximum = torch.maximum(
                bridge_q_tensor.max(), recorded_q_tensor.max()
            )
        else:
            maximum = bridge_q_tensor.max()
    recovered = float(maximum.clamp(0.0, 1.0).detach().cpu().numpy())
    if not bitwise_float32_equal(recovered, expected_value):
        raise RuntimeError(
            "R60 exact action maximum does not recover V bitwise: "
            f"node={node}, expected={expected_value}, recovered={recovered}"
        )
    raw_maximum = np.float32(maximum.detach().cpu().numpy())
    bridge_q = bridge_q_tensor.detach().cpu().numpy().astype(np.float32)
    bridge_member_q = bridge_member_tensor.detach().cpu().numpy().astype(np.float32)
    bridge_columns = np.flatnonzero(bridge_q == raw_maximum)
    commands = graph.nodes[targets[node], :2].astype(np.float32)
    groups = group_equivalent_bridge_columns(commands, bridge_columns)
    actions: list[dict] = []
    duplicates = 0
    for columns in groups:
        representative = int(columns[0])
        for duplicate in columns[1:]:
            duplicates += 1
            if not (
                np.array_equal(
                    solver.bridge_index[:, node, representative].detach().cpu().numpy(),
                    solver.bridge_index[:, node, duplicate].detach().cpu().numpy(),
                )
                and np.array_equal(
                    solver.bridge_mass[:, node, representative].detach().cpu().numpy(),
                    solver.bridge_mass[:, node, duplicate].detach().cpu().numpy(),
                )
                and np.array_equal(
                    bridge_member_q[:, representative],
                    bridge_member_q[:, duplicate],
                )
                and np.array_equal(
                    bridge_dead[:, node, representative],
                    bridge_dead[:, node, duplicate],
                )
                and np.array_equal(
                    bridge_unsupported[:, node, representative],
                    bridge_unsupported[:, node, duplicate],
                )
            ):
                raise RuntimeError(
                    "R60 duplicate bridge command has non-equivalent tensors"
                )
        member_q = bridge_member_q[:, representative]
        limiting = np.flatnonzero(member_q == member_q.min()).astype(np.int16)
        actions.append({
            "kind": "bridge",
            "index": representative,
            "equivalent_columns": columns,
            "command_xy": commands[representative].copy(),
            "Q": float(bridge_q[representative]),
            "member_Q": member_q.copy(),
            "limiting_members": limiting,
            "dead_member": bridge_dead[:, node, representative].copy(),
            "unsupported_member": bridge_unsupported[
                :, node, representative
            ].copy(),
        })
    if recorded_q_tensor is not None:
        recorded_q = recorded_q_tensor.detach().cpu().numpy().astype(np.float32)
        recorded_member_q = recorded_member_tensor.detach().cpu().numpy().astype(
            np.float32
        )
        for local in np.flatnonzero(recorded_q == raw_maximum):
            edge = int(recorded_edges[int(local)])
            member_q = recorded_member_q[:, int(local)]
            actions.append({
                "kind": "recorded",
                "index": edge,
                "equivalent_columns": [edge],
                "command_xy": np.asarray(graph.commands[edge], np.float32).copy(),
                "Q": float(recorded_q[int(local)]),
                "member_Q": member_q.copy(),
                "limiting_members": np.flatnonzero(
                    member_q == member_q.min()
                ).astype(np.int16),
                "dead_member": None,
                "unsupported_member": None,
            })
    if not actions:
        raise RuntimeError("R60 found no exact action maximizer")
    actions.sort(key=lambda row: (
        0 if row["kind"] == "bridge" else 1,
        command_key(row["command_xy"]), int(row["index"]),
    ))
    return actions, {
        "raw_exact_maximizing_bridge_columns": int(len(bridge_columns)),
        "collapsed_duplicate_bridge_columns": int(duplicates),
        "non_equivalent_maximizers": int(len(actions)),
    }


def action_successors(
    action: dict,
    solver,
    graph,
    source_node: int,
    contact: np.ndarray,
    previous: np.ndarray,
    *,
    all_members: bool,
) -> list[int]:
    """Successors with strictly positive continuation contribution."""
    node = int(source_node)
    field = np.asarray(contact, np.float32)
    value = np.asarray(previous, np.float32)
    member = (
        np.arange(int(solver.members), dtype=np.int64)
        if all_members else np.asarray(action["limiting_members"], np.int64)
    )
    if action["kind"] == "bridge":
        column = int(action["index"])
        index = solver.bridge_index[member, node, column].detach().cpu().numpy()
        mass = solver.bridge_mass[member, node, column].detach().cpu().numpy()
        contribution = mass * (1.0 - field[index]) * value[index]
        return sorted(set(index[contribution > 0.0].astype(int).tolist()))
    edge = int(action["index"])
    successors: set[int] = set()
    reliability = float(solver.recorded_reliability[edge].detach().cpu())
    alive = float(solver.recorded_endpoint_alive[edge].detach().cpu())
    endpoint = int(graph.endpoint_index[edge])
    empirical_contribution = (
        reliability * alive * (1.0 - float(field[endpoint]))
        * float(value[endpoint])
    )
    if empirical_contribution > 0.0:
        successors.add(endpoint)
    if reliability < 1.0:
        index = solver.recorded_index[member, edge].detach().cpu().numpy()
        mass = solver.recorded_mass[member, edge].detach().cpu().numpy()
        contribution = (
            (1.0 - reliability) * mass
            * (1.0 - field[index]) * value[index]
        )
        successors.update(index[contribution > 0.0].astype(int).tolist())
    return sorted(successors)


def r59_root_nodes(
    report_row: dict, artifact: dict, case: int
) -> tuple[set[int], set[int], dict]:
    """Primary limiting-member roots plus descriptive all-member roots."""
    begin = int(artifact["candidate_offsets"][case])
    stop = int(artifact["candidate_offsets"][case + 1])
    selected_mask = artifact["candidate_selected"][begin:stop]
    if int(selected_mask.sum()) != 1:
        raise RuntimeError("R60 R59 segment does not have one selected candidate")
    local_selected = int(np.flatnonzero(selected_mask)[0])
    selected = begin + local_selected
    selected_member_q = artifact["candidate_corrected_Q"][selected, 0]
    limiting = np.flatnonzero(
        selected_member_q == selected_member_q.min()
    ).astype(np.int16)
    live = artifact["component_live_mass"][case, 0]
    valid = artifact["component_alias_valid"][case, 0]
    node = artifact["component_alias_node"][case, 0]
    contact = artifact["component_contact_field"][case, 0]
    continuation = artifact["component_continuation_value"][case, 0, ..., 0]
    contribution = live * (1.0 - contact) * continuation
    primary_model = set()
    for member in limiting:
        mask = (contribution[int(member)] > 0.0) & valid[int(member)]
        primary_model.update(node[int(member), mask].astype(int).tolist())
    all_model = set(node[(contribution > 0.0) & valid].astype(int).tolist())

    source = report_row["first_flip"]["continuation_source"]
    if int(source["selected"]["candidate_index"]) != local_selected:
        raise RuntimeError("R60 R59 selected candidate index changed")
    online_nodes: set[int] = set()
    positive_online = 0
    for row in source["online_evidence"]:
        similarity = np.asarray(row["similarity_by_candidate"], np.float32)
        if (
            bool(row["represented"])
            and bool(row["alive"])
            and float(similarity[local_selected]) > 0.0
            and (
                (1.0 - float(row["contact_field"]))
                * float(row["continuation_value"]["full_graph"])
            ) > 0.0
        ):
            online_nodes.add(int(row["aliased_node"]))
            positive_online += 1
    primary = primary_model | online_nodes
    descriptive = all_model | online_nodes
    if not primary:
        raise RuntimeError("R60 selected continuation has no primary root")
    return primary, descriptive, {
        "current_selected_limiting_members": limiting.astype(int).tolist(),
        "primary_limiting_member_component_root_nodes": int(len(primary_model)),
        "descriptive_all_member_component_root_nodes": int(len(all_model)),
        "positive_similarity_online_root_observations": int(positive_online),
        "unique_online_root_nodes": int(len(online_nodes)),
        "primary_union_root_nodes": int(len(primary)),
        "descriptive_all_member_union_root_nodes": int(len(descriptive)),
    }


def trace_case(
    case: int,
    report_row: dict,
    artifact: dict,
    graph,
    targets: np.ndarray,
    solver,
    values: np.ndarray,
    contact: np.ndarray,
    edge_order: np.ndarray,
    edge_offset: np.ndarray,
    bridge_dead: np.ndarray,
    bridge_unsupported: np.ndarray,
) -> tuple[dict, list[dict], list[dict]]:
    """Exact union over maximizers and limiting-member successor ties."""
    import torch

    remaining = int(report_row["first_flip"]["remaining_horizon_commands"])
    root_layer = remaining - 1
    if root_layer <= 0:
        raise RuntimeError("R60 continuation has no remaining Bellman layer")
    roots, descriptive_roots, root_summary = r59_root_nodes(
        report_row, artifact, case
    )
    reachable: dict[int, set[int]] = {root_layer: set(roots)}
    canonical: dict[int, set[int]] = {root_layer: set(roots)}
    action_rows: list[dict] = []
    contexts: dict[tuple[int, int, bytes], dict] = {}
    zero_value = 0
    tie_states = 0
    duplicate_columns = 0
    descriptive_extra_roots = len(descriptive_roots - roots)
    contact_tensor = torch.as_tensor(
        contact, dtype=torch.float32, device=solver.device
    )
    for layer in range(root_layer, 0, -1):
        previous_tensor = torch.as_tensor(
            values[layer - 1], dtype=torch.float32, device=solver.device
        )
        canonical_nodes = canonical.get(layer, set())
        for node in sorted(reachable.get(layer, set())):
            if float(values[layer, node]) == 0.0:
                zero_value += 1
                continue
            actions, local = maximizing_actions(
                solver, graph, targets, contact_tensor, previous_tensor,
                float(values[layer, node]), node, edge_order, edge_offset,
                bridge_dead, bridge_unsupported,
            )
            tie_states += int(len(actions) > 1)
            duplicate_columns += int(local[
                "collapsed_duplicate_bridge_columns"
            ])
            canonical_action = actions[0]
            for action in actions:
                primary_successors = action_successors(
                    action, solver, graph, node, contact, values[layer - 1],
                    all_members=False,
                )
                all_successors = action_successors(
                    action, solver, graph, node, contact, values[layer - 1],
                    all_members=True,
                )
                if not set(primary_successors).issubset(all_successors):
                    raise RuntimeError("R60 limiting successors escaped all members")
                if layer > 1:
                    reachable.setdefault(layer - 1, set()).update(
                        primary_successors
                    )
                canonical_action_here = (
                    node in canonical_nodes and action is canonical_action
                )
                if canonical_action_here and layer > 1:
                    canonical.setdefault(layer - 1, set()).update(
                        primary_successors
                    )
                row = {
                    "case": int(case), "layer": int(layer),
                    "source_node": int(node), "kind": action["kind"],
                    "index": int(action["index"]),
                    "equivalent_columns": list(action["equivalent_columns"]),
                    "command_xy": np.asarray(action["command_xy"], np.float32),
                    "Q": float(action["Q"]),
                    "member_Q": np.asarray(action["member_Q"], np.float32),
                    "limiting_members": np.asarray(
                        action["limiting_members"], np.int16
                    ),
                    "canonical_trace_action": bool(canonical_action_here),
                    "primary_limiting_successors": primary_successors,
                    "descriptive_all_member_successors": all_successors,
                }
                action_rows.append(row)
                if action["kind"] == "bridge":
                    key = (layer, node, command_key(action["command_xy"]))
                    context = dict(row)
                    context["dead_member"] = np.asarray(
                        action["dead_member"], np.float32
                    )
                    context["unsupported_member"] = np.asarray(
                        action["unsupported_member"], np.float32
                    )
                    previous = contexts.get(key)
                    if previous is not None and not (
                        previous["index"] == context["index"]
                        and np.array_equal(
                            previous["member_Q"], context["member_Q"]
                        )
                    ):
                        raise RuntimeError("R60 repeated bridge context changed")
                    contexts[key] = context
    summary = {
        "case": int(case),
        "task_id": int(report_row["task_id"]),
        "episode": int(report_row["episode"]),
        "primary_continuation_dominant": bool(
            report_row["first_flip"]["continuation_source"][
                "source_category"
            ] != "declared_negative_control_local_tie"
        ),
        "remaining_horizon_at_current_decision": remaining,
        "lineage_root_layer": root_layer,
        **root_summary,
        "descriptive_nonlimiting_extra_root_nodes_not_propagated": int(
            descriptive_extra_roots
        ),
        "primary_reachable_layer_node_pairs": int(sum(
            len(nodes) for nodes in reachable.values()
        )),
        "canonical_reachable_layer_node_pairs": int(sum(
            len(nodes) for nodes in canonical.values()
        )),
        "zero_value_terminal_layer_node_pairs": int(zero_value),
        "states_with_non_equivalent_exact_ties": int(tie_states),
        "collapsed_duplicate_maximizing_bridge_columns": int(
            duplicate_columns
        ),
        "maximizing_action_rows": int(len(action_rows)),
        "maximizing_bridge_contexts": int(len(contexts)),
    }
    return summary, action_rows, list(contexts.values())


def calibrate_context(
    context: dict,
    graph,
    alias,
    contact: np.ndarray,
    values: np.ndarray,
    sigma: float,
    evidence: dict[str, dict],
    quaternion_uprightness,
) -> dict:
    source_xy = np.asarray(
        graph.nodes[int(context["source_node"]), :2], np.float32
    )
    command = np.asarray(context["command_xy"], np.float32)
    layer = int(context["layer"])
    external = {}
    for phase in PHASES:
        rows = evidence[phase]
        endpoint_node = rows["endpoint_node"]
        valid = rows["endpoint_valid"]
        alive = rows["endpoint_alive"]
        represented_alive = valid & alive
        outcome = np.zeros(len(rows["endpoints"]), np.float32)
        carried = (
            contact[endpoint_node]
            + (1.0 - contact[endpoint_node])
            * values[layer - 1, endpoint_node]
        )
        outcome[represented_alive] = carried[represented_alive]
        logw, distance = consequence_kernel_log_weight(
            rows["starts"][:, :2], rows["commands"],
            source_xy, command, sigma,
        )
        external[phase] = kernel_calibration_summary(
            logw, distance, outcome, ~alive, alive & ~valid,
            context["member_Q"], prior_weight=1.0,
        )
    result = dict(context)
    result["source_xy"] = source_xy
    result["external"] = external
    result["model_pessimistic_Q"] = float(np.min(context["member_Q"]))
    result["model_dead_ensemble_mean"] = float(
        np.mean(context["dead_member"])
    )
    result["model_dead_ensemble_maximum"] = float(
        np.max(context["dead_member"])
    )
    return result


def summarize_calibration(contexts: list[dict]) -> dict:
    result = {"bridge_contexts": int(len(contexts)), "phases": {}}
    for phase in PHASES:
        rows = [row["external"][phase] for row in contexts]
        support_at_least_prior = [
            row for row in rows if row["kernel_support"] >= 1.0
        ]
        result["phases"][phase] = {
            "kernel_support": distribution([
                row["kernel_support"] for row in rows
            ]),
            "log_kernel_support": distribution([
                row["log_kernel_support"] for row in rows
            ]),
            "maximum_kernel_weight": distribution([
                row["maximum_kernel_weight"] for row in rows
            ]),
            "positive_float64_kernel_rows": distribution([
                row["positive_float64_kernel_rows"] for row in rows
            ]),
            "effective_sample_size": distribution([
                row["effective_sample_size"] for row in rows
            ]),
            "nearest_standardized_kernel_distance": distribution([
                row["nearest_standardized_kernel_distance"] for row in rows
            ]),
            "model_minus_external_Q": distribution([
                row["model_minus_external_Q"] for row in rows
            ]),
            "external_dead_mass": distribution([
                row["kernel_weighted_dead_mass"] for row in rows
            ]),
            "external_alive_unaliased_mass": distribution([
                row["kernel_weighted_alive_unaliased_mass"] for row in rows
            ]),
            "posterior_minus_model_pessimistic_Q": distribution([
                row["posterior_pessimistic_Q"]
                - row["model_pessimistic_Q"] for row in rows
            ]),
            "kernel_mass_relative_to_model_as_one_prior": {
                "interpretation": (
                    "S>=1 means external kernel mass exceeds the "
                    "model-as-one prior; it is not a sufficiency threshold"
                ),
                "contexts": int(len(rows)),
                "S_at_least_1": int(len(support_at_least_prior)),
                "S_below_1": int(len(rows) - len(support_at_least_prior)),
                "among_S_at_least_1_model_minus_external_Q_positive": int(
                    sum(
                        row["model_minus_external_Q"] > 0.0
                        for row in support_at_least_prior
                    )
                ),
                "among_S_at_least_1_posterior_pessimistic_Q_below_model": int(
                    sum(
                        row["posterior_pessimistic_Q"]
                        < row["model_pessimistic_Q"]
                        for row in support_at_least_prior
                    )
                ),
            },
        }
    return result


def summarize_calibration_by_case(
    case_summaries: list[dict], contexts: list[dict]
) -> dict:
    """Predeclared per-root breakdown without selecting on endpoint outcomes."""
    result = {}
    for summary in case_summaries:
        case = int(summary["case"])
        rows = [row for row in contexts if int(row["case"]) == case]
        key = (
            f"case_{case:02d}_task_{int(summary['task_id']):02d}_"
            f"episode_{int(summary['episode']):02d}"
        )
        result[key] = {
            "case": case,
            "task_id": int(summary["task_id"]),
            "episode": int(summary["episode"]),
            "primary_continuation_dominant": bool(
                summary["primary_continuation_dominant"]
            ),
            "all_exact_limiting_member_bridge_contexts": (
                summarize_calibration(rows)
            ),
            "canonical_representative_trace": summarize_calibration([
                row for row in rows if row["canonical_trace_action"]
            ]),
        }
    return result


def prepare_external_outcomes(
    evidence: dict[str, dict], alias, quaternion_uprightness
) -> None:
    for phase in PHASES:
        rows = evidence[phase]
        endpoint_node, valid = alias.query(rows["endpoints"][:, :2])
        rows["endpoint_node"] = np.asarray(endpoint_node, np.int32)
        rows["endpoint_valid"] = np.asarray(valid, bool)
        rows["endpoint_alive"] = np.asarray(
            quaternion_uprightness(rows["endpoints"][:, 3:7]) > 0.0,
            bool,
        )


def _flatten_offsets(rows: list[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    counts = [len(row[key]) for row in rows]
    offsets = np.concatenate((
        np.zeros(1, np.int64), np.cumsum(counts, dtype=np.int64)
    ))
    flat = np.asarray([value for row in rows for value in row[key]], np.int32)
    return offsets, flat


def save_artifact(
    path: Path,
    case_summaries: list[dict],
    action_rows: list[dict],
    contexts: list[dict],
) -> None:
    successor_offsets, successors = _flatten_offsets(
        action_rows, "primary_limiting_successors"
    )
    all_successor_offsets, all_successors = _flatten_offsets(
        action_rows, "descriptive_all_member_successors"
    )
    limiting_offsets, limiting = _flatten_offsets(action_rows, "limiting_members")
    equivalent_offsets, equivalent = _flatten_offsets(
        action_rows, "equivalent_columns"
    )
    context_limiting_offsets, context_limiting = _flatten_offsets(
        contexts, "limiting_members"
    )
    context_equivalent_offsets, context_equivalent = _flatten_offsets(
        contexts, "equivalent_columns"
    )
    arrays = {
        "case_task_id": np.asarray([
            row["task_id"] for row in case_summaries
        ], np.int16),
        "case_episode": np.asarray([
            row["episode"] for row in case_summaries
        ], np.int16),
        "action_case": np.asarray([row["case"] for row in action_rows], np.int16),
        "action_layer": np.asarray([row["layer"] for row in action_rows], np.int16),
        "action_source_node": np.asarray([
            row["source_node"] for row in action_rows
        ], np.int32),
        "action_kind": np.asarray([row["kind"] for row in action_rows], "U10"),
        "action_index": np.asarray([row["index"] for row in action_rows], np.int32),
        "action_command_xy": np.asarray([
            row["command_xy"] for row in action_rows
        ], np.float32),
        "action_Q": np.asarray([row["Q"] for row in action_rows], np.float32),
        "action_member_Q": np.asarray([
            row["member_Q"] for row in action_rows
        ], np.float32),
        "action_canonical_trace": np.asarray([
            row["canonical_trace_action"] for row in action_rows
        ], bool),
        "action_limiting_member_offsets": limiting_offsets,
        "action_limiting_member": limiting.astype(np.int16),
        "action_primary_successor_offsets": successor_offsets,
        "action_primary_successor_node": successors,
        "action_descriptive_all_member_successor_offsets": all_successor_offsets,
        "action_descriptive_all_member_successor_node": all_successors,
        "action_equivalent_column_offsets": equivalent_offsets,
        "action_equivalent_column": equivalent,
        "context_case": np.asarray([row["case"] for row in contexts], np.int16),
        "context_layer": np.asarray([row["layer"] for row in contexts], np.int16),
        "context_source_node": np.asarray([
            row["source_node"] for row in contexts
        ], np.int32),
        "context_bridge_column": np.asarray([
            row["index"] for row in contexts
        ], np.int16),
        "context_command_xy": np.asarray([
            row["command_xy"] for row in contexts
        ], np.float32),
        "context_member_Q": np.asarray([
            row["member_Q"] for row in contexts
        ], np.float32),
        "context_dead_member": np.asarray([
            row["dead_member"] for row in contexts
        ], np.float32),
        "context_unsupported_member": np.asarray([
            row["unsupported_member"] for row in contexts
        ], np.float32),
        "context_canonical_trace": np.asarray([
            row["canonical_trace_action"] for row in contexts
        ], bool),
        "context_limiting_member_offsets": context_limiting_offsets,
        "context_limiting_member": context_limiting.astype(np.int16),
        "context_equivalent_column_offsets": context_equivalent_offsets,
        "context_equivalent_column": context_equivalent,
        "external_phase_names": np.asarray(PHASES, "U12"),
    }
    scalar_fields = {
        "support": "kernel_support",
        "log_support": "log_kernel_support",
        "maximum_weight": "maximum_kernel_weight",
        "effective_sample_size": "effective_sample_size",
        "nearest_standardized_distance": "nearest_standardized_kernel_distance",
        "raw_realized_Q": "raw_kernel_weighted_realized_Q",
        "alive_aliased_mass": "kernel_weighted_alive_aliased_mass",
        "dead_mass": "kernel_weighted_dead_mass",
        "alive_unaliased_mass": "kernel_weighted_alive_unaliased_mass",
        "mass_accounting_sum": "mass_accounting_sum",
        "posterior_pessimistic_Q": "posterior_pessimistic_Q",
    }
    for output_name, field in scalar_fields.items():
        arrays[f"external_{output_name}"] = np.asarray([
            [row["external"][phase][field] for phase in PHASES]
            for row in contexts
        ], np.float64)
    arrays["external_posterior_member_Q"] = np.asarray([
        [row["external"][phase]["posterior_member_Q"] for phase in PHASES]
        for row in contexts
    ], np.float32)
    arrays["external_positive_float64_kernel_rows"] = np.asarray([
        [
            row["external"][phase]["positive_float64_kernel_rows"]
            for phase in PHASES
        ]
        for row in contexts
    ], np.int32)
    atomic_npz(path, **arrays)


def audit(args: argparse.Namespace) -> dict:
    protocol, pinned = load_contract(args.protocol)
    report, artifact = load_r59(protocol, pinned)
    evidence = load_external_evidence(pinned)
    checks = {
        "all_pinned_inputs_match": True,
        "R59_report_passed_and_reproduced_nine_cases": len(report["rows"]) == 9,
        "R59_artifact_has_frozen_table_order": artifact["table_names"].tolist()
        == list(TABLE_NAMES),
        "seed1_acquisition_rows_6000": len(evidence["acquisition"]["commands"])
        == 6000,
        "seed1_return_rows_6000": len(evidence["return"]["commands"]) == 6000,
        "seed1_pooled_rows_12000": len(evidence["pooled"]["commands"]) == 12000,
        "seed1_final_specification_audit_passed": True,
        "seed0_and_seed1_executor_checkpoint_match": isinstance(
            evidence["executor_checkpoint_sha256"], str
        ) and len(evidence["executor_checkpoint_sha256"]) == 64,
        "seed2_is_explicitly_excluded": protocol["excluded_preparation_seeds"]
        == [{"seed": 2, "reason": "collection_incomplete_at_protocol_freeze"}],
        "primary_kernel_is_two_factor_consequence_input_not_link_kernel": (
            "executed_command-command" in protocol["external_evidence"][
                "calibration_kernel"
            ]
            and "not_the_deployed_three-factor" in protocol[
                "external_evidence"
            ]["kernel_role"]
        ),
        "limiting_member_primary_lineage_is_declared": (
            "only_members_tied_bitwise" in protocol["maximizing_lineage"][
                "primary_member_semantics"
            ]
        ),
        "diagnostic_has_no_acceptance_gate": protocol["acceptance_gate"] is None,
        "no_rollout_training_or_planner_change": not any((
            protocol["rollouts_performed"], protocol["training_performed"],
            protocol["planner_choices_changed"],
            protocol["model_parameters_changed"],
        )),
        "native_and_sealed_rows_absent": not any((
            protocol["native_task_rows_loaded"],
            protocol["native_task_coordinates_loaded"],
            protocol["sealed_hidden_goal_panel_loaded"],
        )),
        "task_reward_absent": not protocol["task_reward_used"],
    }
    payload = {
        "schema_version": 1,
        "audit_revision": REVISION,
        "claim_level": protocol["claim_level"],
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256(args.protocol),
        "evidence_status": protocol["status"],
        "external_rows": {
            phase: int(len(evidence[phase]["commands"])) for phase in PHASES
        },
        "checks": checks,
        "passed": all(checks.values()),
        "native_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / protocol["outputs"]["preflight"], payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["passed"]:
        raise RuntimeError(f"R60 preflight failed: {checks}")
    return payload


def run(args: argparse.Namespace) -> dict:
    preflight = audit(args)
    protocol, pinned = load_contract(args.protocol)
    r59_report, r59_artifact = load_r59(protocol, pinned)
    evidence = load_external_evidence(pinned)

    # Heavy runtime imports remain local so static tests of the pure kernel and
    # tie helpers do not require JAX, MuJoCo, or the OGBench vendor tree.
    from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
        posture_density_router_r54 as r54,
    )
    from projects.tfsn_consequence_value_iteration.shared.stochastic_landing_backup import (
        LandingAlias,
        TorchStochasticFirstArrival,
        quaternion_uprightness,
    )

    runtime_args = SimpleNamespace(
        preparation=args.preparation,
        preparation_protocol=args.preparation_protocol,
        preparation_seed=0,
        # The model is loaded only because the shared artifact loader returns
        # it.  R60 never evaluates it, so keep that unused object on CPU.
        device="cpu",
    )
    _runtime_artifact, graph, targets, unused_model, summary = (
        r54.runtime_artifacts(runtime_args)
    )
    del unused_model
    (
        bridge_index, bridge_mass, recorded_index, recorded_mass,
        recorded_alive, transition_report,
    ) = r54.load_transitions(args.preparation, graph)
    solver = TorchStochasticFirstArrival(
        bridge_index, bridge_mass, recorded_index, recorded_mass,
        graph.source_index, graph.endpoint_index, recorded_alive,
        graph.edge_reliability, args.device,
    )
    expected_bridge_auxiliary_shape = tuple(bridge_mass.shape[:-1])
    del bridge_index, bridge_mass, recorded_index, recorded_mass, recorded_alive
    alias = LandingAlias(
        graph.nodes[:, :2], float(transition_report["landing_alias_radius_m"])
    )
    bridge_dead, bridge_unsupported = load_bridge_auxiliary(args.preparation)
    if bridge_dead.shape != expected_bridge_auxiliary_shape:
        raise RuntimeError("R60 bridge auxiliary tensors do not align")
    prepare_external_outcomes(evidence, alias, quaternion_uprightness)
    sigma = float(summary["landing_sigma_m"])
    edge_order, edge_offset = recorded_edge_index(
        graph.source_index, graph.node_count
    )

    all_actions: list[dict] = []
    all_contexts: list[dict] = []
    case_summaries: list[dict] = []
    case_values: dict[int, np.ndarray] = {}
    case_contacts: dict[int, np.ndarray] = {}
    identity_errors = []
    for case, report_row in enumerate(r59_report["rows"]):
        first_flip = report_row["first_flip"]
        horizon = int(first_flip["command_index"]) + int(
            first_flip["remaining_horizon_commands"]
        )
        if horizon != 10:
            raise RuntimeError("R60 inherited R55 horizon is not H=T/tau=10")
        goal = np.asarray(
            first_flip["continuation_source"]["target"]["command_xy"],
            np.float32,
        )
        contact = node_field(graph.nodes[:, :2], goal, sigma)
        values = solver.solve(contact, horizon)
        remaining = int(first_flip["remaining_horizon_commands"])
        nodes = r59_artifact["component_alias_node"][case]
        saved_value = r59_artifact[
            "component_continuation_value"
        ][case, ..., 0]
        recovered_value = values[remaining - 1, nodes]
        saved_contact = r59_artifact["component_contact_field"][case]
        recovered_contact = contact[nodes]
        if not np.array_equal(recovered_value, saved_value):
            raise RuntimeError(
                f"R60 case {case} changed R59 full-graph component values"
            )
        if not np.array_equal(recovered_contact, saved_contact):
            raise RuntimeError(f"R60 case {case} changed R59 contact fields")
        identity_errors.append(float(np.max(np.abs(
            recovered_value - saved_value
        ))))
        case_summary, actions, contexts = trace_case(
            case, report_row, r59_artifact, graph, targets, solver,
            values, contact, edge_order, edge_offset,
            bridge_dead, bridge_unsupported,
        )
        case_summaries.append(case_summary)
        all_actions.extend(actions)
        all_contexts.extend(contexts)
        case_values[case] = values
        case_contacts[case] = contact
        print(
            f"R60 lineage {case + 1}/9 task={case_summary['task_id']} "
            f"episode={case_summary['episode']} "
            f"states={case_summary['primary_reachable_layer_node_pairs']} "
            f"bridges={case_summary['maximizing_bridge_contexts']}",
            flush=True,
        )

    calibrated: list[dict] = []
    for index, context in enumerate(all_contexts):
        case = int(context["case"])
        calibrated.append(calibrate_context(
            context, graph, alias, case_contacts[case], case_values[case],
            sigma, evidence, quaternion_uprightness,
        ))
        if (index + 1) % 100 == 0 or index + 1 == len(all_contexts):
            print(
                f"R60 seed1 calibration {index + 1}/{len(all_contexts)}",
                flush=True,
            )
    if not calibrated:
        raise RuntimeError("R60 lineage contains no maximizing model bridge")

    primary_cases = {
        row["case"] for row in case_summaries
        if row["primary_continuation_dominant"]
    }
    negative_cases = {
        row["case"] for row in case_summaries
        if not row["primary_continuation_dominant"]
    }
    calibration = {
        "all_nine_cases": summarize_calibration(calibrated),
        "eight_primary_continuation_dominant_cases": summarize_calibration([
            row for row in calibrated if int(row["case"]) in primary_cases
        ]),
        "one_predeclared_negative_control_case": summarize_calibration([
            row for row in calibrated if int(row["case"]) in negative_cases
        ]),
        "canonical_representative_trace": summarize_calibration([
            row for row in calibrated if row["canonical_trace_action"]
        ]),
        "per_case": summarize_calibration_by_case(
            case_summaries, calibrated
        ),
    }
    artifact_path = args.output / protocol["outputs"]["artifact"]
    save_artifact(artifact_path, case_summaries, all_actions, calibrated)

    mass_error = max(
        abs(row["external"][phase]["mass_accounting_sum"] - 1.0)
        for row in calibrated for phase in PHASES
    )
    finite_fields = (
        "log_kernel_support", "effective_sample_size",
        "nearest_standardized_kernel_distance",
        "raw_kernel_weighted_realized_Q", "kernel_weighted_dead_mass",
        "kernel_weighted_alive_unaliased_mass", "posterior_pessimistic_Q",
    )
    checks = {
        "preflight_passed": preflight["passed"],
        "R59_full_graph_component_identity_is_bitwise": max(identity_errors)
        == 0.0,
        "nine_R59_cases_traced": len(case_summaries) == 9,
        "every_action_has_at_least_one_limiting_member": all(
            len(row["limiting_members"]) > 0 for row in all_actions
        ),
        "all_value_carrying_states_recover_exact_action_maximum": True,
        "duplicate_bridge_commands_collapsed_after_exact_tensor_identity": True,
        "limiting_successors_are_subsets_of_all_member_successors": all(
            set(row["primary_limiting_successors"]).issubset(
                row["descriptive_all_member_successors"]
            ) for row in all_actions
        ),
        "maximizing_model_bridge_lineage_is_nonempty": len(calibrated) > 0,
        "all_exact_limiting_member_bridge_contexts_are_calibrated": (
            len(calibrated) == sum(
                row["maximizing_bridge_contexts"] for row in case_summaries
            )
        ),
        "primary_and_negative_control_are_reported_separately": (
            len(primary_cases) == 8
            and len(negative_cases) == 1
            and calibration[
                "eight_primary_continuation_dominant_cases"
            ]["bridge_contexts"] > 0
            and calibration[
                "one_predeclared_negative_control_case"
            ]["bridge_contexts"] > 0
        ),
        "all_12000_external_seed1_rows_used": len(
            evidence["pooled"]["commands"]
        ) == 12000,
        "external_endpoint_mass_is_accounted": mass_error <= 1e-12,
        "calibration_outputs_are_finite": all(
            np.isfinite(row["external"][phase][field])
            for row in calibrated for phase in PHASES for field in finite_fields
        ),
        "no_performance_gate": protocol["acceptance_gate"] is None,
        "no_planner_model_training_or_rollout_change": True,
        "native_and_sealed_rows_absent": True,
        "task_reward_absent": True,
    }
    report = {
        "schema_version": 1,
        "audit_revision": REVISION,
        "claim_level": protocol["claim_level"],
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256(args.protocol),
        "preflight": str((
            args.output / protocol["outputs"]["preflight"]
        ).resolve()),
        "preflight_sha256": sha256(
            args.output / protocol["outputs"]["preflight"]
        ),
        "evidence_status": protocol["status"],
        "interpretation_limits": protocol["interpretation_limits"],
        "landing_sigma_m": sigma,
        "landing_alias_radius_m": float(
            transition_report["landing_alias_radius_m"]
        ),
        "R59_full_graph_identity_max_abs_error": max(identity_errors),
        "external_evidence": {
            "preparation_seed": 1,
            "acquisition_rows": 6000,
            "return_rows": 6000,
            "pooled_rows": 12000,
            "seed0_internal_split_used": False,
            "seed2_used": False,
            "executor_checkpoint_sha256": evidence[
                "executor_checkpoint_sha256"
            ],
            "calibration_kernel": protocol["external_evidence"][
                "calibration_kernel"
            ],
            "kernel_role": protocol["external_evidence"]["kernel_role"],
            "outcome_valuation": protocol["external_evidence"][
                "outcome_valuation"
            ],
            "posterior": protocol["external_evidence"]["posterior"],
            "model_prior_weight": 1.0,
            "support_cutoff": None,
            "maximum_mass_accounting_error": float(mass_error),
        },
        "lineage": {
            "member_semantics": protocol["maximizing_lineage"][
                "primary_member_semantics"
            ],
            "case_summaries": case_summaries,
            "maximizing_action_rows": int(len(all_actions)),
            "maximizing_bridge_contexts": int(len(calibrated)),
            "canonical_bridge_contexts": int(sum(
                row["canonical_trace_action"] for row in calibrated
            )),
            "tie_semantics": protocol["maximizing_lineage"]["ties"],
            "zero_value_semantics": protocol["maximizing_lineage"][
                "zero_value_state"
            ],
        },
        "calibration": calibration,
        "artifact": str(artifact_path.resolve()),
        "artifact_sha256": sha256(artifact_path),
        "checks": checks,
        "passed": all(checks.values()),
        "acceptance_gate": None,
        "model_parameters_changed": False,
        "planner_choices_changed": False,
        "training_performed": False,
        "rollouts_performed": False,
        "native_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
    }
    atomic_json(args.output / protocol["outputs"]["report"], report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        raise RuntimeError(f"R60 diagnostic failed: {checks}")
    return report


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser()
    value.add_argument("command", choices=("audit", "run"))
    value.add_argument("--protocol", type=Path, default=PROTOCOL)
    value.add_argument(
        "--preparation", type=Path,
        default=resolve(
            "projects/tfsn_consequence_value_iteration/results/"
            "ogbench_antmaze_large_r18/preparation_seed0_r47"
        ),
    )
    value.add_argument(
        "--preparation-protocol", type=Path,
        default=HERE / "PREPARATION_ROUTING_ALIGNED_PROTOCOL_R47.json",
    )
    value.add_argument("--output", type=Path, default=None)
    value.add_argument("--device", default="cuda")
    return value


def main() -> None:
    args = parser().parse_args()
    args.protocol = args.protocol.resolve()
    protocol = json.loads(args.protocol.read_text())
    args.output = (
        resolve(protocol["outputs"]["root"])
        if args.output is None else args.output.resolve()
    )
    args.preparation = args.preparation.resolve()
    args.preparation_protocol = args.preparation_protocol.resolve()
    if args.command == "audit":
        audit(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
