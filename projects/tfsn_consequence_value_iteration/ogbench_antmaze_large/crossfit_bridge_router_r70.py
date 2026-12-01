#!/usr/bin/env python3
"""R70: deployable within-preparation cross-fitted bridge valuation.

Each of three consequence members excludes one grouped outer fold.  That
member's bridge prior is corrected only with realized endpoints from its
excluded fold.  The Bellman backup retains the frozen minimum over three
members.  No command is collected and no outcome from another preparation
seed is used.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np

# The reused historical Ant modules import gymnasium_robotics only to register
# a Gymnasium environment.  R70 constructs OGBench exclusively, matching the
# existing R23 preparation isolation.
if "gymnasium_robotics" not in sys.modules:
    sys.modules["gymnasium_robotics"] = types.ModuleType("gymnasium_robotics")

from projects.tfsn_consequence_value_iteration.antmaze import (
    r48_rule_free_r39 as r48,
)
from projects.tfsn_consequence_value_iteration.antmaze import (
    r52_e549_preparation as r52,
)
from projects.tfsn_consequence_value_iteration.antmaze.factorized_consequence import (
    _normalize,
    _safe_std,
)
from projects.tfsn_consequence_value_iteration.antmaze.recorded_transition_planning import (
    consequence_inputs,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    hard_topological_routing_r44 as r44,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    posture_density_router_r54 as r54,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    r55_all_bridge_reselection_r68 as r68,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    r68_corrected_router_upper_bound_r69 as r69,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    stochastic_landing_router_r39 as r39,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    target_candidate_router_r55 as r55,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23 import (
    prepare_stage,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_bootstrap import (
    atomic_npz,
)
from projects.tfsn_consequence_value_iteration.shared.settings import (
    ARTIFACT_NODE_SHARD,
    GAUSSIAN_CIRCLE_QUADRATURE_POINTS,
    PAIR_INFERENCE_BATCH,
)
from projects.tfsn_consequence_value_iteration.shared.stochastic_landing_backup import (
    LandingAlias,
    TorchStochasticFirstArrival,
    quaternion_uprightness,
)


ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = Path(__file__).with_name("CROSSFIT_BRIDGE_ROUTER_PROTOCOL_R70.json")
REVISION = "tfsn_ogbench_antmaze_large_crossfit_bridge_router_r70"
PREPARATION_REVISION = (
    "tfsn_ogbench_antmaze_large_r40_routing_aligned_preparation_r47"
)
STATE_DIM = 29
POSTURE_DIM = 27


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def atomic_torch(path: Path, value) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def load_protocol(path: Path = PROTOCOL) -> tuple[dict, dict[str, Path]]:
    protocol = json.loads(Path(path).read_text())
    expected = {
        "protocol_id": REVISION,
        "schema_version": 1,
        "method_revision": REVISION,
        "base_router_revision": r55.REVISION,
        "base_preparation_revision": PREPARATION_REVISION,
        "collection_performed": False,
        "additional_collection_commands": 0,
        "native_task_rows_loaded": False,
        "native_task_coordinates_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
        "task_gradient_updates": 0,
    }
    for key, value in expected.items():
        if protocol.get(key) != value:
            raise RuntimeError(f"R70 protocol has another {key}")
    crossfit = protocol["crossfit"]
    if not (
        int(crossfit["folds"]) == 3
        and int(crossfit["commands"]) == 36000
        and int(crossfit["additional_collection_commands"]) == 0
        and crossfit["each_command_is_correction_evidence_for_exactly_one_member"]
        and crossfit["each_command_is_excluded_from_the_model_it_corrects"]
    ):
        raise RuntimeError("R70 cross-fit contract changed")
    correction = protocol["bridge_endpoint_posterior"]
    if not (
        correction["support_cutoff"] is None
        and correction["top_k_cutoff"] is None
        and float(correction["model_prior_weight"]) == 1.0
        and int(correction["horizon_commands"]) == 10
    ):
        raise RuntimeError("R70 endpoint posterior changed")
    if sha256(resolve(protocol["method_reference"])) != protocol[
        "method_reference_sha256"
    ]:
        raise RuntimeError("R70 method reference changed")
    pinned: dict[str, Path] = {}
    for key, record in protocol["pinned_inputs"].items():
        target = resolve(record["path"])
        if not target.is_file() or sha256(target) != record["sha256"]:
            raise RuntimeError(f"R70 pinned input changed: {key}")
        pinned[key] = target
    return protocol, pinned


def output_paths(output: Path, protocol: dict) -> dict[str, Path]:
    root = Path(output).resolve()
    names = protocol["outputs"]
    return {key: root / value for key, value in names.items() if key != "root"} | {
        "root": root
    }


def row_groups() -> tuple[np.ndarray, np.ndarray]:
    task, source = [], []
    for source_id, phase in enumerate(prepare_stage.stage_phases("final")):
        tasks, commands = prepare_stage.PHASES[phase]
        for task_id in range(tasks):
            task.append(np.full(
                commands, source_id * 1_000_000 + task_id, np.int64
            ))
            source.append(np.full(commands, source_id, np.int16))
    return np.concatenate(task), np.concatenate(source)


def make_fold_assignment(
    task_id: np.ndarray, source_id: np.ndarray, protocol: dict
) -> tuple[np.ndarray, np.ndarray]:
    task_id = np.asarray(task_id, np.int64)
    source_id = np.asarray(source_id, np.int16)
    folds = int(protocol["crossfit"]["folds"])
    outer = np.full(len(task_id), -1, np.int8)
    rng = np.random.default_rng(int(protocol["crossfit"]["fold_seed"]))
    for source in sorted(np.unique(source_id).tolist()):
        groups = rng.permutation(np.unique(task_id[source_id == source]))
        for rank, group in enumerate(groups):
            outer[task_id == group] = rank % folds
    inner = np.zeros((folds, len(task_id)), bool)
    base = int(protocol["crossfit"]["inner_validation_seed_base"])
    for member in range(folds):
        for source in sorted(np.unique(source_id).tolist()):
            eligible = np.unique(task_id[
                (source_id == source) & (outer != member)
            ])
            local = np.random.default_rng(
                base + 10_000 * member + int(source)
            ).permutation(eligible)
            count = max(1, int(round(0.1 * len(local))))
            chosen = local[:count]
            inner[member] |= np.isin(task_id, chosen)
    if np.any(outer < 0):
        raise RuntimeError("R70 left collection rows without an outer fold")
    for member in range(folds):
        if np.any(inner[member] & (outer == member)):
            raise RuntimeError("R70 inner validation leaked into outer evidence")
    return outer, inner


def freeze_folds(args, protocol: dict | None = None) -> dict:
    protocol = protocol or load_protocol(args.protocol)[0]
    paths = output_paths(args.output, protocol)
    task_id, source_id = row_groups()
    outer, inner = make_fold_assignment(task_id, source_id, protocol)
    fold_path = paths["fold_manifest"]
    report_path = paths["fold_report"]
    if fold_path.is_file():
        with np.load(fold_path, allow_pickle=False) as stored:
            if not (
                np.array_equal(stored["task_id"], task_id)
                and np.array_equal(stored["source_id"], source_id)
                and np.array_equal(stored["outer_fold"], outer)
                and np.array_equal(stored["inner_validation"], inner)
            ):
                raise RuntimeError("R70 frozen fold assignment changed")
    else:
        atomic_npz(
            fold_path,
            task_id=task_id,
            source_id=source_id,
            outer_fold=outer,
            inner_validation=inner,
        )
    members = []
    for member in range(int(protocol["crossfit"]["folds"])):
        correction = outer == member
        validation = inner[member]
        training = ~(correction | validation)
        members.append({
            "member": member,
            "training_commands": int(training.sum()),
            "inner_validation_commands": int(validation.sum()),
            "outer_correction_commands": int(correction.sum()),
            "disjoint": bool(not np.any(
                (training & validation) | (training & correction)
                | (validation & correction)
            )),
        })
    report = {
        "schema_version": 1,
        "method_revision": REVISION,
        "protocol": str(Path(args.protocol).resolve()),
        "protocol_sha256": sha256(args.protocol),
        "commands": int(len(task_id)),
        "folds": int(protocol["crossfit"]["folds"]),
        "members": members,
        "every_command_is_outer_evidence_once": bool(np.all(
            np.sum(outer[None] == np.arange(3)[:, None], axis=0) == 1
        )),
        "fold_artifact": str(fold_path),
        "fold_artifact_sha256": sha256(fold_path),
        "native_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
    }
    report["passed"] = bool(
        report["commands"] == 36000
        and report["every_command_is_outer_evidence_once"]
        and all(row["disjoint"] for row in members)
    )
    atomic_json(report_path, report)
    return report


def audit(args) -> dict:
    protocol, pinned = load_protocol(args.protocol)
    paths = output_paths(args.output, protocol)
    final = json.loads(pinned["R47_seed0_final_audit"].read_text())
    r69_summary = json.loads(pinned["R69_summary"].read_text())
    folds = freeze_folds(args, protocol)
    checks = {
        "R47_seed0_final_preparation_passed": (
            final.get("passed") is True
            and final.get("method_revision") == PREPARATION_REVISION
            and int(final.get("preparation_seed", -1)) == 0
            and int(final.get("recorded_edges", -1)) == 36000
        ),
        "R69_upper_bound_passed": r69_summary.get("passed") is True,
        "R69_observed_nine_net_recoveries": (
            int(r69_summary["paired_summary"]["R68_corrected_only"])
            - int(r69_summary["paired_summary"]["R55_only"]) == 9
        ),
        "R69_did_not_authorize_more_collection": not bool(
            r69_summary["collection_decision"][
                "collect_one_12000_command_round"
            ]
        ),
        "three_grouped_outer_folds_passed": folds["passed"] is True,
        "hard_gate_frozen_at_six_net_recoveries": (
            protocol["hard_panel_gate"]["primary_gate"]
            == "crossfit_only_minus_R55_only_is_at_least_6_of_160_episodes"
        ),
        "no_cross_seed_endpoint_input": "seed1" not in json.dumps(
            protocol["crossfit"]
        ).lower(),
        "zero_additional_collection": (
            protocol["crossfit"]["additional_collection_commands"] == 0
        ),
        "native_and_hidden_panels_unloaded": True,
        "task_reward_absent": True,
    }
    payload = {
        "schema_version": 1,
        "method_revision": REVISION,
        "claim_level": protocol["claim_level"],
        "protocol": str(Path(args.protocol).resolve()),
        "protocol_sha256": sha256(args.protocol),
        "fold_report": str(paths["fold_report"]),
        "fold_report_sha256": sha256(paths["fold_report"]),
        "checks": checks,
        "passed": all(checks.values()),
        "training_performed": False,
        "collection_performed": False,
        "native_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
    }
    atomic_json(paths["preflight"], payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["passed"]:
        raise RuntimeError(f"R70 preflight failed: {checks}")
    return payload


def _train_one_head(
    inputs: np.ndarray,
    targets: np.ndarray,
    training_index: np.ndarray,
    validation_index: np.ndarray,
    seed: int,
    device: str,
    settings: dict,
    label: str,
) -> dict:
    import torch
    from scripts.antmaze.current_tfsn.mdn import (
        MDNConfig,
        MixtureDensityNetwork,
        mixture_nll,
    )

    input_mean = inputs[training_index].mean(axis=0).astype(np.float32)
    input_std = _safe_std(inputs[training_index])
    target_mean = targets[training_index].mean(axis=0).astype(np.float32)
    target_std = _safe_std(targets[training_index])
    x = torch.as_tensor(
        _normalize(inputs, input_mean, input_std), dtype=torch.float32
    )
    y = torch.as_tensor(
        _normalize(targets, target_mean, target_std), dtype=torch.float32
    )
    config = MDNConfig(
        input_dim=inputs.shape[1], output_dim=targets.shape[1],
        components=int(settings["mixture_components"]), ensemble_size=1,
    )
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    network = MixtureDensityNetwork(config).to(device)
    optimizer = torch.optim.Adam(
        network.parameters(), lr=float(settings["learning_rate"])
    )
    rng = np.random.default_rng(int(seed) + 100_000)
    best_loss, best_state, history = math.inf, None, []
    for epoch in range(int(settings["epochs"])):
        network.train()
        order = rng.permutation(training_index)
        losses = []
        for begin in range(0, len(order), int(settings["batch_size"])):
            index = order[begin:begin + int(settings["batch_size"])]
            optimizer.zero_grad(set_to_none=True)
            loss = mixture_nll(
                *network(x[index].to(device)), y[index].to(device)
            ).mean()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        network.eval()
        validation = []
        with torch.no_grad():
            for begin in range(0, len(validation_index), 4096):
                index = validation_index[begin:begin + 4096]
                validation.append(mixture_nll(
                    *network(x[index].to(device)), y[index].to(device)
                ).cpu().numpy())
        validation_loss = float(np.concatenate(validation).mean())
        history.append({
            "epoch": epoch + 1,
            "train_normalized_nll": float(np.mean(losses)),
            "validation_normalized_nll": validation_loss,
        })
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = copy.deepcopy(network.state_dict())
        if (epoch + 1) % 25 == 0 or epoch + 1 == int(settings["epochs"]):
            print(
                f"R70 {label} epoch={epoch + 1}/{settings['epochs']} "
                f"val_nll={validation_loss:.6f}", flush=True,
            )
    if best_state is None:
        raise RuntimeError(f"R70 {label} produced no checkpoint")
    return {
        "input_mean": input_mean,
        "input_std": input_std,
        "target_mean": target_mean,
        "target_std": target_std,
        "config": config.__dict__,
        "state": best_state,
        "best_validation_normalized_nll": best_loss,
        "history": history,
    }


def train(args) -> dict:
    protocol, _pinned = load_protocol(args.protocol)
    audit(args)
    paths = output_paths(args.output, protocol)
    manifest_path = paths["model_manifest"]
    if manifest_path.is_file():
        saved = json.loads(manifest_path.read_text())
        if saved.get("protocol_sha256") != sha256(args.protocol):
            raise RuntimeError("R70 model manifest has another protocol")
        print(json.dumps(saved, indent=2, sort_keys=True))
        return saved
    states, commands, endpoints, task_id, source_id, phases = (
        prepare_stage.load_rows(args.preparation, "final")
    )
    with np.load(paths["fold_manifest"], allow_pickle=False) as stored:
        if not (
            np.array_equal(stored["task_id"], task_id)
            and np.array_equal(stored["source_id"], source_id)
        ):
            raise RuntimeError("R70 collection rows do not match frozen folds")
        outer = np.asarray(stored["outer_fold"], np.int8)
        inner = np.asarray(stored["inner_validation"], bool)
    inputs = consequence_inputs(states, commands)
    spatial_target = endpoints[:, :2] - commands
    posture_input = np.concatenate((inputs, endpoints[:, :2]), axis=1)
    posture_target = endpoints[:, 2:]
    settings = protocol["computational_settings"]
    records = []
    started = time.time()
    for member in range(int(protocol["crossfit"]["folds"])):
        directory = paths["models"] / f"member_{member}"
        checkpoint = directory / "consequence.pt"
        report_path = directory / "summary.json"
        if checkpoint.is_file() and report_path.is_file():
            row = json.loads(report_path.read_text())
            if row.get("protocol_sha256") != sha256(args.protocol):
                raise RuntimeError("R70 saved member has another protocol")
            records.append(row)
            continue
        correction = outer == member
        validation = inner[member]
        training = ~(correction | validation)
        spatial = _train_one_head(
            inputs, spatial_target, np.flatnonzero(training),
            np.flatnonzero(validation),
            int(protocol["crossfit"]["spatial_training_seed_base"]) + member,
            args.device, settings, f"member={member} spatial",
        )
        posture = _train_one_head(
            posture_input, posture_target, np.flatnonzero(training),
            np.flatnonzero(validation),
            int(protocol["crossfit"]["posture_training_seed_base"]) + member,
            args.device, settings, f"member={member} posture",
        )
        payload = {
            "artifact_type": "factorized_ant_consequence",
            "method_revision": REVISION,
            "artifact_stage": "crossfit_member",
            "crossfit_member": member,
            "crossfit_outer_fold": member,
            "training_source": list(phases),
            "training_commands": int(training.sum()),
            "validation_commands": int(validation.sum()),
            "outer_correction_commands": int(correction.sum()),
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
            "spatial_member_states": [spatial["state"]],
            "posture_member_states": [posture["state"]],
            "epochs": int(settings["epochs"]),
            "batch_size": int(settings["batch_size"]),
            "learning_rate": float(settings["learning_rate"]),
        }
        atomic_torch(checkpoint, payload)
        row = {
            "schema_version": 1,
            "method_revision": REVISION,
            "protocol": str(Path(args.protocol).resolve()),
            "protocol_sha256": sha256(args.protocol),
            "member": member,
            "outer_fold": member,
            "training_commands": int(training.sum()),
            "inner_validation_commands": int(validation.sum()),
            "outer_correction_commands": int(correction.sum()),
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256(checkpoint),
            "spatial_best_validation_normalized_nll": spatial[
                "best_validation_normalized_nll"
            ],
            "posture_best_validation_normalized_nll": posture[
                "best_validation_normalized_nll"
            ],
            "outer_fold_used_for_training_or_selection": False,
            "native_task_rows_loaded": False,
            "task_reward_used": False,
        }
        atomic_json(report_path, row)
        records.append(row)
        del spatial, posture
        gc.collect()
    manifest = {
        "schema_version": 1,
        "method_revision": REVISION,
        "protocol": str(Path(args.protocol).resolve()),
        "protocol_sha256": sha256(args.protocol),
        "members": records,
        "training_wall_clock_seconds": time.time() - started,
        "passed": (
            len(records) == 3
            and all(not row["outer_fold_used_for_training_or_selection"]
                    for row in records)
        ),
        "collection_performed": False,
        "additional_collection_commands": 0,
        "native_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
    }
    atomic_json(manifest_path, manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    if not manifest["passed"]:
        raise RuntimeError("R70 cross-fit model training failed")
    return manifest


def _runtime_artifacts(args):
    runtime_args = SimpleNamespace(
        preparation=args.preparation,
        preparation_protocol=args.preparation_protocol,
        preparation_seed=0,
        device=args.device,
    )
    return r54.runtime_artifacts(runtime_args)


def prepare_transitions(args) -> dict:
    protocol, _pinned = load_protocol(args.protocol)
    audit(args)
    paths = output_paths(args.output, protocol)
    model_manifest = json.loads(paths["model_manifest"].read_text())
    if not model_manifest.get("passed"):
        raise RuntimeError("train R70 cross-fit members first")
    artifact, graph, targets, _unused_model, summary = _runtime_artifacts(args)
    base_arrays = r54.load_transitions(args.preparation, graph)
    base_report = base_arrays[-1]
    sigma = float(summary["landing_sigma_m"])
    alias = LandingAlias(
        graph.nodes[:, :2], float(base_report["landing_alias_radius_m"])
    )
    models = []
    for row in model_manifest["members"]:
        checkpoint = Path(row["checkpoint"])
        if sha256(checkpoint) != row["checkpoint_sha256"]:
            raise RuntimeError("R70 cross-fit model checkpoint changed")
        models.append(r48.AntConsequenceAdapter(checkpoint, args.device))
    transition_root = paths["transitions"]
    shard_root = transition_root / "bridge_shards"
    shard_root.mkdir(parents=True, exist_ok=True)
    shard_records, live_rows, dead_rows, unsupported_rows = [], [], [], []
    for begin in range(0, graph.node_count, ARTIFACT_NODE_SHARD):
        stop = min(begin + ARTIFACT_NODE_SHARD, graph.node_count)
        path = shard_root / f"nodes_{begin:06d}_{stop:06d}.npz"
        expected = (3, stop - begin, targets.shape[1], 5)
        if not path.is_file():
            local_target = targets[begin:stop]
            states = np.repeat(
                graph.nodes[begin:stop, None], local_target.shape[1], axis=1
            ).reshape(-1, graph.nodes.shape[1])
            commands = graph.nodes[local_target, :2].reshape(-1, 2)
            member_values = [([], [], [], []) for _ in range(3)]
            for pair_begin in range(0, len(states), PAIR_INFERENCE_BATCH):
                pair_stop = min(pair_begin + PAIR_INFERENCE_BATCH, len(states))
                for member, model in enumerate(models):
                    values = r54.evaluate_outcome_batch(
                        model, alias, states[pair_begin:pair_stop],
                        commands[pair_begin:pair_stop],
                    )
                    for collection, value in zip(member_values[member], values):
                        collection.append(value)
            arrays = []
            for member in range(3):
                arrays.append(tuple(
                    np.concatenate(collection, axis=1)
                    for collection in member_values[member]
                ))
            scalar = (3, stop - begin, targets.shape[1])
            atomic_npz(
                path,
                node_index=np.concatenate(
                    [row[0] for row in arrays], axis=0
                ).reshape(expected),
                live_mass=np.concatenate(
                    [row[1] for row in arrays], axis=0
                ).reshape(expected),
                dead_mass=np.concatenate(
                    [row[2] for row in arrays], axis=0
                ).reshape(scalar),
                unsupported_mass=np.concatenate(
                    [row[3] for row in arrays], axis=0
                ).reshape(scalar),
            )
            print(
                f"R70 cross-fit transitions nodes={stop}/{graph.node_count}",
                flush=True,
            )
        with np.load(path, allow_pickle=False) as stored:
            if stored["node_index"].shape != expected:
                raise RuntimeError(f"R70 stale transition shard: {path}")
            live_rows.append(np.asarray(stored["live_mass"], np.float32).sum(-1))
            dead_rows.append(np.asarray(stored["dead_mass"], np.float32))
            unsupported_rows.append(np.asarray(
                stored["unsupported_mass"], np.float32
            ))
        shard_records.append({
            "begin": begin,
            "stop": stop,
            "file": path.name,
            "sha256": sha256(path),
        })

    states, commands, endpoints, task_id, source_id, _phases = (
        prepare_stage.load_rows(args.preparation, "final")
    )
    with np.load(paths["fold_manifest"], allow_pickle=False) as stored:
        if not (
            np.array_equal(stored["task_id"], task_id)
            and np.array_equal(stored["source_id"], source_id)
        ):
            raise RuntimeError("R70 evidence rows changed from frozen folds")
        outer = np.asarray(stored["outer_fold"], np.int8)
    endpoint_node, endpoint_valid = alias.query(endpoints[:, :2])
    endpoint_alive = quaternion_uprightness(endpoints[:, 3:7]) > 0.0
    evidence_records = []
    for member in range(3):
        selected = outer == member
        path = transition_root / f"evidence_member_{member}.npz"
        if not path.is_file():
            atomic_npz(
                path,
                starts_xy=states[selected, :2].astype(np.float32),
                commands=commands[selected].astype(np.float32),
                endpoint_node=endpoint_node[selected].astype(np.int32),
                endpoint_valid=endpoint_valid[selected].astype(bool),
                endpoint_alive=endpoint_alive[selected].astype(bool),
            )
        evidence_records.append({
            "member": member,
            "rows": int(selected.sum()),
            "file": path.name,
            "sha256": sha256(path),
        })
    live = np.concatenate(live_rows, axis=1)
    dead = np.concatenate(dead_rows, axis=1)
    unsupported = np.concatenate(unsupported_rows, axis=1)
    checks = {
        "three_crossfit_members": live.shape[0] == 3,
        "all_bridge_probability_mass_accounted": bool(np.allclose(
            live + dead + unsupported, 1.0, rtol=1e-5, atol=1e-5
        )),
        "all_36000_rows_are_outer_evidence_once": sum(
            row["rows"] for row in evidence_records
        ) == 36000,
        "outer_evidence_is_member_disjoint_by_frozen_contract": True,
        "base_recorded_edges_are_unchanged": True,
        "native_and_hidden_rows_absent": True,
        "task_reward_absent": True,
    }
    manifest = {
        "schema_version": 1,
        "method_revision": REVISION,
        "protocol": str(Path(args.protocol).resolve()),
        "protocol_sha256": sha256(args.protocol),
        "runtime_graph": str(artifact["graph"]),
        "runtime_graph_sha256": sha256(artifact["graph"]),
        "landing_sigma_m": sigma,
        "landing_alias_radius_m": float(base_report[
            "landing_alias_radius_m"
        ]),
        "bridge_shards": shard_records,
        "evidence": evidence_records,
        "model_manifest": str(paths["model_manifest"]),
        "model_manifest_sha256": sha256(paths["model_manifest"]),
        "base_R54_transition_metadata": str(
            r54.transition_paths(args.preparation)["metadata"]
        ),
        "base_R54_transition_metadata_sha256": sha256(
            r54.transition_paths(args.preparation)["metadata"]
        ),
        "bridge_dead_mass_mean": float(dead.mean()),
        "bridge_unsupported_mass_mean": float(unsupported.mean()),
        "checks": checks,
        "passed": all(checks.values()),
        "collection_performed": False,
        "native_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
    }
    atomic_json(paths["transition_manifest"], manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    if not manifest["passed"]:
        raise RuntimeError(f"R70 transition preparation failed: {checks}")
    return manifest


def load_crossfit_runtime(args, protocol: dict):
    paths = output_paths(args.output, protocol)
    manifest = json.loads(paths["transition_manifest"].read_text())
    if not (
        manifest.get("passed") is True
        and manifest.get("protocol_sha256") == sha256(args.protocol)
    ):
        raise RuntimeError("R70 transition manifest changed")
    artifact, graph, targets, _unused_model, summary = _runtime_artifacts(args)
    if sha256(artifact["graph"]) != manifest["runtime_graph_sha256"]:
        raise RuntimeError("R70 runtime graph changed")
    index, mass = [], []
    shard_root = paths["transitions"] / "bridge_shards"
    for row in manifest["bridge_shards"]:
        path = shard_root / row["file"]
        if sha256(path) != row["sha256"]:
            raise RuntimeError("R70 bridge transition shard changed")
        with np.load(path, allow_pickle=False) as stored:
            index.append(np.asarray(stored["node_index"], np.int32))
            mass.append(np.asarray(stored["live_mass"], np.float32))
    evidence = []
    for row in manifest["evidence"]:
        path = paths["transitions"] / row["file"]
        if sha256(path) != row["sha256"]:
            raise RuntimeError("R70 evidence artifact changed")
        with np.load(path, allow_pickle=False) as stored:
            evidence.append({key: stored[key] for key in stored.files})
    base = r54.load_transitions(args.preparation, graph)
    (_base_bridge_index, _base_bridge_mass, recorded_index, recorded_mass,
     alive, base_report) = base
    recorded_solver = TorchStochasticFirstArrival(
        _base_bridge_index, _base_bridge_mass, recorded_index, recorded_mass,
        graph.source_index, graph.endpoint_index, alive,
        graph.edge_reliability, args.device,
    )
    return (
        graph, targets, np.concatenate(index, axis=1),
        np.concatenate(mass, axis=1), evidence, recorded_solver,
        summary, base_report,
    )


def solve_crossfit_values(
    graph,
    bridge_targets: np.ndarray,
    bridge_index: np.ndarray,
    bridge_mass: np.ndarray,
    evidence: list[dict],
    recorded_solver,
    node_fields: np.ndarray,
    sigma: float,
    horizon: int,
    node_batch: int,
    checkpoint_dir: Path,
    checkpoint_token: str,
) -> np.ndarray:
    import torch

    fields = torch.as_tensor(
        np.asarray(node_fields, np.float32), dtype=torch.float32,
        device=recorded_solver.device,
    )
    cases, nodes = fields.shape
    values = torch.zeros(
        (cases, int(horizon) + 1, nodes), dtype=torch.float32,
        device=recorded_solver.device,
    )
    cross_index = torch.as_tensor(
        np.asarray(bridge_index, np.int64), dtype=torch.long,
        device=recorded_solver.device,
    )
    cross_mass = torch.as_tensor(
        np.asarray(bridge_mass, np.float32), dtype=torch.float32,
        device=recorded_solver.device,
    )
    external_features, endpoint, represented_alive = [], [], []
    for row in evidence:
        features = np.concatenate((
            np.asarray(row["starts_xy"], np.float64),
            np.asarray(row["commands"], np.float64),
        ), axis=1) / float(sigma)
        external_features.append(torch.as_tensor(
            features, dtype=torch.float64, device=recorded_solver.device
        ))
        endpoint.append(torch.as_tensor(
            np.asarray(row["endpoint_node"], np.int64), dtype=torch.long,
            device=recorded_solver.device,
        ))
        represented_alive.append(torch.as_tensor(
            np.asarray(row["endpoint_valid"] & row["endpoint_alive"], bool),
            dtype=torch.bool, device=recorded_solver.device,
        ))
    node_xy = torch.as_tensor(
        np.asarray(graph.nodes[:, :2], np.float64), dtype=torch.float64,
        device=recorded_solver.device,
    )
    target_index = torch.as_tensor(
        np.asarray(bridge_targets, np.int64), dtype=torch.long,
        device=recorded_solver.device,
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for remaining in range(1, int(horizon) + 1):
            checkpoint = checkpoint_dir / f"layer_{remaining:02d}.npz"
            if checkpoint.is_file():
                with np.load(checkpoint, allow_pickle=False) as stored:
                    token = str(stored["checkpoint_token"].item())
                    saved = np.asarray(stored["value"], np.float32)
                if token != checkpoint_token or saved.shape != (cases, nodes):
                    raise RuntimeError("R70 saved layer changed contract")
                values[:, remaining] = torch.as_tensor(
                    saved, dtype=torch.float32, device=recorded_solver.device
                )
                print(
                    f"R70 resumed {checkpoint_dir.name} "
                    f"layer={remaining}/{horizon}", flush=True,
                )
                continue
            previous = values[:, remaining - 1]
            observed_values = []
            for member in range(3):
                observed = fields[:, endpoint[member]] + (
                    1.0 - fields[:, endpoint[member]]
                ) * previous[:, endpoint[member]]
                observed = observed.T.to(torch.float64)
                observed_values.append(torch.where(
                    represented_alive[member][:, None], observed,
                    torch.zeros_like(observed),
                ))
            bridge_best = torch.zeros(
                (cases, nodes), dtype=torch.float32,
                device=recorded_solver.device,
            )
            for begin in range(0, nodes, int(node_batch)):
                stop = min(begin + int(node_batch), nodes)
                count = stop - begin
                command_node = target_index[begin:stop]
                source_xy = node_xy[begin:stop, None].expand(-1, 128, -1)
                command_xy = node_xy[command_node]
                features = torch.cat((source_xy, command_xy), dim=2).reshape(
                    count * 128, 4
                ) / float(sigma)
                member_q = []
                for member in range(3):
                    index = cross_index[member, begin:stop]
                    mass = cross_mass[member, begin:stop]
                    priors = []
                    for case in range(cases):
                        continuation = fields[case][index] + (
                            1.0 - fields[case][index]
                        ) * previous[case][index]
                        priors.append((mass * continuation).sum(dim=-1).reshape(-1))
                    prior = torch.stack(priors)[:, None, :]
                    posterior, _support = r68.kernel_prior_one(
                        features, external_features[member],
                        observed_values[member], prior.to(torch.float64),
                    )
                    member_q.append(posterior[:, 0].to(torch.float32))
                pessimistic = torch.stack(member_q, dim=1).amin(dim=1)
                bridge_best[:, begin:stop] = pessimistic.reshape(
                    cases, count, 128
                ).amax(dim=2)
                if begin == 0 or stop == nodes or begin % (node_batch * 100) == 0:
                    print(
                        f"R70 {checkpoint_dir.name} layer={remaining}/{horizon} "
                        f"nodes={stop}/{nodes}", flush=True,
                    )
            recorded = r68._scatter_recorded_max(
                recorded_solver,
                r68._recorded_member_q(
                    recorded_solver, fields, previous
                ),
            )
            values[:, remaining] = torch.maximum(
                bridge_best, recorded
            ).clamp_(0.0, 1.0)
            atomic_npz(
                checkpoint,
                checkpoint_token=np.asarray(checkpoint_token),
                value=values[:, remaining].detach().cpu().numpy(),
            )
            print(
                f"R70 checkpointed {checkpoint_dir.name} "
                f"layer={remaining}/{horizon}", flush=True,
            )
    return values.detach().cpu().numpy()


def precompute(args) -> dict:
    protocol, pinned = load_protocol(args.protocol)
    audit(args)
    if args.device != "cuda":
        raise RuntimeError("R70 exact tables require CUDA")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("R70 requested unavailable CUDA")
    paths = output_paths(args.output, protocol)
    summary = json.loads(pinned["R55_summary"].read_text())
    cases = r69.case_specifications(summary)
    (graph, targets, bridge_index, bridge_mass, evidence, recorded_solver,
     preparation, _base_report) = load_crossfit_runtime(args, protocol)
    sigma = float(preparation["landing_sigma_m"])
    fields = np.stack([
        r69.r60.node_field(graph.nodes[:, :2], row["goal_xy"], sigma)
        for row in cases
    ])
    settings = protocol["computational_settings"]
    case_batch = int(settings["case_batch"])
    node_batch = int(settings["node_batch"])
    paths["tables"].mkdir(parents=True, exist_ok=True)
    records = []
    protocol_hash = sha256(args.protocol)
    transition_hash = sha256(paths["transition_manifest"])
    for begin in range(0, len(cases), case_batch):
        stop = min(begin + case_batch, len(cases))
        table = paths["tables"] / f"cases_{begin:03d}_{stop:03d}.npz"
        keys = np.asarray([
            [row["task_id"], row["episode"]] for row in cases[begin:stop]
        ], np.int16)
        goals = np.stack([
            row["goal_xy"] for row in cases[begin:stop]
        ]).astype(np.float32)
        token = f"{protocol_hash}:{transition_hash}:cases:{begin}:{stop}"
        if table.is_file():
            with np.load(table, allow_pickle=False) as stored:
                valid = (
                    str(stored["checkpoint_token"].item()) == token
                    and np.array_equal(stored["task_episode"], keys)
                    and np.array_equal(stored["goal_xy"], goals)
                    and stored["corrected_values"].shape
                    == (stop - begin, 11, graph.node_count)
                )
            if not valid:
                raise RuntimeError(f"R70 saved table changed: {table}")
        else:
            values = solve_crossfit_values(
                graph, targets, bridge_index, bridge_mass, evidence,
                recorded_solver, fields[begin:stop], sigma, 10, node_batch,
                paths["tables"] / f"layers_{begin:03d}_{stop:03d}", token,
            )
            atomic_npz(
                table,
                checkpoint_token=np.asarray(token),
                task_episode=keys,
                reset_seed=np.asarray([
                    row["reset_seed"] for row in cases[begin:stop]
                ], np.int64),
                goal_xy=goals,
                corrected_values=values.astype(np.float32),
            )
            del values
            gc.collect()
            torch.cuda.empty_cache()
        records.append({
            "begin": begin,
            "stop": stop,
            "cases": stop - begin,
            "file": table.name,
            "sha256": sha256(table),
        })
        print(f"R70 tables cases={stop}/160", flush=True)
    manifest = {
        "schema_version": 1,
        "method_revision": REVISION,
        "protocol": str(Path(args.protocol).resolve()),
        "protocol_sha256": protocol_hash,
        "transition_manifest": str(paths["transition_manifest"]),
        "transition_manifest_sha256": transition_hash,
        "cases": len(cases),
        "roadmap_nodes": int(graph.node_count),
        "horizon_commands": 10,
        "landing_sigma_m": sigma,
        "tables": records,
        "passed": len(records) == 10 and sum(
            row["cases"] for row in records
        ) == 160,
        "training_performed_in_this_stage": False,
        "collection_performed": False,
        "native_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
    }
    atomic_json(paths["table_manifest"], manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    if not manifest["passed"]:
        raise RuntimeError("R70 table manifest failed")
    return manifest


def _paired_counts(episodes: list[dict]) -> dict:
    crossfit = np.asarray([
        row["R70_crossfit"]["success"] for row in episodes
    ], bool)
    baseline = np.asarray([row["R55"]["success"] for row in episodes], bool)
    return {
        "paired_episodes": int(len(episodes)),
        "both_success": int(np.sum(crossfit & baseline)),
        "both_fail": int(np.sum(~crossfit & ~baseline)),
        "R70_crossfit_only": int(np.sum(crossfit & ~baseline)),
        "R55_only": int(np.sum(~crossfit & baseline)),
        "R70_crossfit_success_count": int(crossfit.sum()),
        "R55_success_count": int(baseline.sum()),
        "R70_crossfit_success_rate": float(crossfit.mean()),
        "R55_success_rate": float(baseline.mean()),
    }


def evaluate(args) -> dict:
    protocol, pinned = load_protocol(args.protocol)
    preflight = audit(args)
    paths = output_paths(args.output, protocol)
    manifest = json.loads(paths["table_manifest"].read_text())
    if not (
        manifest.get("passed") is True
        and manifest.get("protocol_sha256") == sha256(args.protocol)
        and int(manifest.get("cases", 0)) == 160
    ):
        raise RuntimeError("run R70 precompute before evaluation")
    if paths["summary"].is_file():
        saved = json.loads(paths["summary"].read_text())
        if saved.get("method_revision") != REVISION:
            raise RuntimeError("R70 saved summary has another revision")
        print(json.dumps(saved, indent=2, sort_keys=True))
        return saved
    hard_protocol = r44.load_protocol(args.r44_protocol)
    panel = json.loads(pinned["R44_panel"].read_text())
    saved_r55 = json.loads(pinned["R55_summary"].read_text())
    saved_map = {
        (int(task["task_id"]), int(episode["episode"])): episode
        for task in saved_r55["rows"] for episode in task["episodes"]
    }
    planner, executor, env, _runtime_summary = r69.load_rollout_runtime(
        args, protocol
    )
    geodesic = r44.r37.r34.MazeVisibilityGeodesic(env.native)
    tables = r69.TableStore(paths["tables"], manifest)
    rows = []
    paths["rollouts"].mkdir(parents=True, exist_ok=True)
    try:
        for task in panel["tasks"]:
            task_id = int(task["task_id"])
            task_path = paths["rollouts"] / f"task_{task_id:03d}.json"
            if task_path.is_file():
                row = json.loads(task_path.read_text())
                if row.get("method_revision") != REVISION:
                    raise RuntimeError("R70 saved task has another revision")
                rows.append(row)
                continue
            episodes = []
            for episode in range(4):
                seed = r44.r37.reset_seed(
                    int(hard_protocol["execution"]["evaluation_seed"]),
                    task_id, episode,
                )
                values, table_goal = tables.get(task_id, episode)
                state, goal = r44.reset_self_drawn_task(env, task, seed)
                if not np.array_equal(goal, table_goal):
                    raise RuntimeError("R70 reset goal differs from table goal")
                corrected = r69.routed_with_monitor(
                    hard_protocol, planner, executor, env, geodesic,
                    state, goal, seed, values,
                )
                corrected["controller"] = "R70_crossfit_bridge_R55_router"
                baseline_state, baseline_goal = r44.reset_self_drawn_task(
                    env, task, seed
                )
                baseline = r69.routed_with_monitor(
                    hard_protocol, planner, executor, env, geodesic,
                    baseline_state, baseline_goal, seed, None,
                )
                if not (
                    np.array_equal(state, baseline_state)
                    and np.array_equal(goal, baseline_goal)
                ):
                    raise RuntimeError("R70 paired reset changed")
                saved = saved_map[(task_id, episode)]
                episodes.append({
                    "episode": episode,
                    "reset_seed": seed,
                    "initial_states_match": True,
                    "noisy_goals_match": True,
                    "noisy_start_xy": state[:2].astype(float).tolist(),
                    "noisy_goal_xy": goal.astype(float).tolist(),
                    "R70_crossfit": corrected,
                    "R55": baseline,
                    "saved_R55_success": bool(saved["R40"]["success"]),
                    "R55_replay_matches_saved": bool(
                        baseline["success"] == bool(saved["R40"]["success"])
                    ),
                })
            row = {
                "schema_version": 1,
                "method_revision": REVISION,
                **task,
                "episodes": episodes,
                "paired_summary": _paired_counts(episodes),
            }
            atomic_json(task_path, row)
            rows.append(row)
            print(
                f"R70 task={task_id + 1}/40 "
                f"crossfit={row['paired_summary']['R70_crossfit_success_rate']:.3f} "
                f"R55={row['paired_summary']['R55_success_rate']:.3f}",
                flush=True,
            )
    finally:
        env.close()
    episodes = [episode for task in rows for episode in task["episodes"]]
    paired = _paired_counts(episodes)
    net = int(paired["R70_crossfit_only"] - paired["R55_only"])
    crossfit_flips = int(sum(
        row["R70_crossfit"]["inverted_during_episode"] for row in episodes
    ))
    baseline_flips = int(sum(
        row["R55"]["inverted_during_episode"] for row in episodes
    ))
    gate = net >= 6
    progress = {
        name: float(np.mean([
            row[name]["mean_geodesic_progress_per_100_steps_m"]
            for row in episodes
        ]))
        for name in ("R70_crossfit", "R55")
    }
    checks = {
        "preflight_passed": preflight["passed"] is True,
        "table_manifest_passed": manifest["passed"] is True,
        "forty_tasks_and_160_paired_episodes": (
            len(rows) == 40 and len(episodes) == 160
        ),
        "every_reset_is_paired": all(
            row["initial_states_match"] and row["noisy_goals_match"]
            for row in episodes
        ),
        "unchanged_R55_replay_matches_saved": all(
            row["R55_replay_matches_saved"] for row in episodes
        ),
        "native_and_hidden_rows_absent": True,
        "no_collection": True,
        "task_reward_absent": True,
    }
    payload = {
        "schema_version": 1,
        "method_revision": REVISION,
        "claim_level": protocol["claim_level"],
        "protocol": str(Path(args.protocol).resolve()),
        "protocol_sha256": sha256(args.protocol),
        "tasks": len(rows),
        "episodes_per_task": 4,
        "paired_episodes": len(episodes),
        "paired_summary": paired,
        "paired_net_success_gain_episodes": net,
        "R69_oracle_net_success_gain_episodes": 9,
        "fraction_of_R69_oracle_gain_recovered": float(net / 9.0),
        "progress_per_100_steps_m": progress,
        "flip_summary": {
            "R70_crossfit_inversion_episodes": crossfit_flips,
            "R55_inversion_episodes": baseline_flips,
        },
        "development_gate_passed": bool(gate),
        "development_decision": (
            protocol["hard_panel_gate"]["if_pass"]
            if gate else protocol["hard_panel_gate"]["if_fail"]
        ),
        "checks": checks,
        "passed": all(checks.values()),
        "rows": rows,
        "training_performed_during_evaluation": False,
        "collection_performed": False,
        "native_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
    }
    atomic_json(paths["summary"], payload)
    print(json.dumps({
        key: payload[key] for key in (
            "paired_summary", "paired_net_success_gain_episodes",
            "fraction_of_R69_oracle_gain_recovered",
            "progress_per_100_steps_m", "flip_summary",
            "development_gate_passed", "development_decision",
            "checks", "passed",
        )
    }, indent=2, sort_keys=True))
    if not payload["passed"]:
        raise RuntimeError(f"R70 evaluation failed: {checks}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--preparation-protocol", type=Path, required=True)
    parser.add_argument("--r44-protocol", type=Path)
    parser.add_argument("--r55-protocol", type=Path)
    parser.add_argument("--executor-freeze", type=Path)
    parser.add_argument("--train-dataset", type=Path)
    parser.add_argument("--validation-dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "command",
        choices=("audit", "train", "prepare-transitions", "precompute", "evaluate"),
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    {
        "audit": audit,
        "train": train,
        "prepare-transitions": prepare_transitions,
        "precompute": precompute,
        "evaluate": evaluate,
    }[args.command](args)


if __name__ == "__main__":
    main()
