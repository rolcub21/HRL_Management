#!/usr/bin/env python3
"""R61: learn and gate a generic chained-command dead-outcome head.

The head is trained only from the reward-free R47 command chains.  A current
command is labelled dead when the following command, from the state in which
the current command landed, produces no task-space displacement resolvable at
the already-frozen rho_min scale.  Chain ends are censored.

R61 is offline only.  It does not alter the deployed router or consequence
model.  A later revision may consume the checkpoint only if the predeclared
external gate passes.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = HERE / "DEAD_OUTCOME_HEAD_PROTOCOL_R61.json"
REVISION = "tfsn_ogbench_antmaze_large_dead_outcome_head_r61"
PHASES = {
    "bootstrap": "collection/bootstrap",
    "acquisition": "collection/alignment/acquisition",
    "return": "collection/alignment/return",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def atomic_torch(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def features(states: np.ndarray, commands: np.ndarray) -> np.ndarray:
    states = np.asarray(states, np.float32).reshape(-1, 29)
    commands = np.asarray(commands, np.float32).reshape(-1, 2)
    if len(states) != len(commands):
        raise ValueError("states and commands must align")
    delta = commands - states[:, :2]
    return np.concatenate(
        (states, commands, delta, np.abs(delta).sum(axis=1, keepdims=True)),
        axis=1,
    ).astype(np.float32)


def load_protocol(path: Path = PROTOCOL) -> dict:
    protocol = json.loads(Path(path).read_text())
    expected = {
        "protocol_id": REVISION,
        "status": "frozen_before_training_or_reading_any_R61_predictions",
        "claim_level": "posthoc_offline_dead_outcome_head_development_gate_only",
        "preparation_revision": (
            "tfsn_ogbench_antmaze_large_r40_routing_aligned_preparation_r47"
        ),
        "native_task_rows_already_opened": True,
        "sealed_hidden_goal_panel_loaded": False,
        "router_changed": False,
        "rollouts_performed": False,
        "task_reward_used": False,
        "task_gradient_updates": 0,
        "oracle_inputs": [],
    }
    for key, value in expected.items():
        if protocol.get(key) != value:
            raise RuntimeError(f"R61 protocol has another {key}")
    if sha256(resolve(protocol["method_reference"])) != protocol[
        "method_reference_sha256"
    ]:
        raise RuntimeError("R61 method reference changed")
    for name, item in protocol["pinned_inputs"].items():
        path = resolve(item["path"])
        if not path.is_file() or sha256(path) != item["sha256"]:
            raise RuntimeError(f"R61 pinned input changed: {name}")
    specification = json.loads(resolve(
        protocol["pinned_inputs"]["R47_final_specification"]["path"]
    ).read_text())
    if not np.isclose(
        float(specification["rho_min_m"]),
        float(protocol["dead_outcome"]["rho_min_m"]),
        rtol=0.0,
        atol=np.finfo(np.float64).eps,
    ):
        raise RuntimeError("R61 rho_min changed")
    return protocol


def verify_manifest(item: dict) -> tuple[Path, dict]:
    path = resolve(item["path"])
    manifest = json.loads(path.read_text())
    directory = path.parent
    if int(manifest["commands"]) != (
        int(manifest["tasks"]) * int(manifest["commands_per_task"])
    ):
        raise RuntimeError(f"R61 invalid command count in {path}")
    if len(manifest["parts"]) != int(manifest["tasks"]):
        raise RuntimeError(f"R61 incomplete manifest {path}")
    for part in manifest["parts"]:
        source = directory / part["file"]
        if not source.is_file() or sha256(source) != part["sha256"]:
            raise RuntimeError(f"R61 collection shard changed: {source}")
    return directory, manifest


def preflight(protocol_path: Path, output: Path) -> dict:
    protocol = load_protocol(protocol_path)
    checks = {
        "dead_label_uses_no_orientation_rule": not protocol["dead_outcome"][
            "orientation_or_torso_rule_used"
        ],
        "chain_end_is_censored": protocol["dead_outcome"]["last_command"]
        .startswith("censored"),
        "rho_min_is_pinned_before_training": float(
            protocol["dead_outcome"]["rho_min_m"]
        ) > 0.0,
        "unweighted_likelihood": (
            protocol["model"]["objective"]
            == "unweighted_Bernoulli_negative_log_likelihood"
            and not protocol["model"]["class_weighting"]
        ),
        "no_posthoc_calibration": not protocol["model"][
            "posthoc_probability_calibration"
        ],
        "external_gate_is_predeclared": (
            "strictly_lower_absolute_calibration_error"
            in protocol["offline_gate"]["adopt_if"]
            and "strictly_higher_rank_AUC"
            in protocol["offline_gate"]["adopt_if"]
        ),
        "native_rows_are_not_training_data": not protocol[
            "training_population"
        ]["native_task_rows_used_for_training"],
        "planner_selected_alignment_is_in_training": protocol[
            "training_population"
        ]["planner_selected_commands_included"],
        "router_is_unchanged": not protocol["router_changed"],
        "task_reward_is_unused": not protocol["task_reward_used"],
        "sealed_hidden_panel_is_unloaded": not protocol[
            "sealed_hidden_goal_panel_loaded"
        ],
    }
    manifests = {}
    for phase, key in (
        ("bootstrap", "R47_bootstrap_manifest"),
        ("acquisition", "R47_acquisition_manifest"),
        ("return", "R47_return_manifest"),
    ):
        _directory, manifest = verify_manifest(protocol["pinned_inputs"][key])
        manifests[phase] = {
            "tasks": int(manifest["tasks"]),
            "commands": int(manifest["commands"]),
        }
    checks["all_pinned_R47_shards_are_present"] = (
        sum(row["commands"] for row in manifests.values()) == 36_000
    )
    payload = {
        "schema_version": 1,
        "protocol": str(Path(protocol_path).resolve()),
        "protocol_sha256": sha256(protocol_path),
        "checks": checks,
        "collection": manifests,
        "rho_min_m": float(protocol["dead_outcome"]["rho_min_m"]),
        "passed": all(checks.values()),
        "router_changed": False,
        "training_performed": False,
        "rollouts_performed": False,
        "task_reward_used": False,
    }
    atomic_json(Path(output) / "preflight.json", payload)
    if not payload["passed"]:
        raise RuntimeError(f"R61 preflight failed: {checks}")
    print(json.dumps(payload, indent=2))
    return payload


def load_training_rows(protocol: dict):
    rho = float(protocol["dead_outcome"]["rho_min_m"])
    all_x, all_y, all_group, all_source = [], [], [], []
    source_summary = {}
    manifest_keys = {
        "bootstrap": "R47_bootstrap_manifest",
        "acquisition": "R47_acquisition_manifest",
        "return": "R47_return_manifest",
    }
    for source_id, phase in enumerate(PHASES):
        directory, manifest = verify_manifest(
            protocol["pinned_inputs"][manifest_keys[phase]]
        )
        phase_y = []
        for task, part in enumerate(manifest["parts"]):
            with np.load(directory / part["file"], allow_pickle=False) as stored:
                states = np.asarray(stored["states"], np.float32)
                commands = np.asarray(stored["commands"], np.float32)
                command_index = np.asarray(stored["command_index"], np.int64)
            current = []
            labels = []
            for row in range(len(commands) - 1):
                if (
                    command_index[row] != 9
                    and command_index[row + 1] == command_index[row] + 1
                ):
                    if not np.array_equal(states[row, -1], states[row + 1, 0]):
                        raise RuntimeError(
                            f"R61 chain discontinuity in {part['file']} row {row}"
                        )
                    next_displacement = float(np.linalg.norm(
                        states[row + 1, -1, :2] - states[row + 1, 0, :2]
                    ))
                    current.append(row)
                    labels.append(next_displacement <= rho)
            index = np.asarray(current, np.int64)
            y = np.asarray(labels, np.float32)
            all_x.append(features(states[index, 0], commands[index]))
            all_y.append(y)
            all_group.append(np.full(len(index), task, np.int32))
            all_source.append(np.full(len(index), source_id, np.int16))
            phase_y.append(y)
        phase_y = np.concatenate(phase_y)
        source_summary[phase] = {
            "examples": int(len(phase_y)),
            "dead_labels": int(phase_y.sum()),
            "dead_rate": float(phase_y.mean()),
        }
    return (
        np.concatenate(all_x),
        np.concatenate(all_y),
        np.concatenate(all_group),
        np.concatenate(all_source),
        source_summary,
    )


def grouped_split(group: np.ndarray, source: np.ndarray, seed: int):
    rng = np.random.default_rng(int(seed))
    train_groups, validation_groups, test_groups = {}, {}, {}
    train = np.zeros(len(group), bool)
    validation = np.zeros(len(group), bool)
    test = np.zeros(len(group), bool)
    for source_id in np.unique(source):
        groups = rng.permutation(np.unique(group[source == source_id]))
        count = max(1, int(round(0.1 * len(groups))))
        test_g = groups[:count]
        validation_g = groups[count:2 * count]
        train_g = groups[2 * count:]
        test |= (source == source_id) & np.isin(group, test_g)
        validation |= (source == source_id) & np.isin(group, validation_g)
        train |= (source == source_id) & np.isin(group, train_g)
        name = list(PHASES)[int(source_id)]
        train_groups[name] = train_g.astype(int).tolist()
        validation_groups[name] = validation_g.astype(int).tolist()
        test_groups[name] = test_g.astype(int).tolist()
    if np.any(train & validation) or np.any(train & test) or np.any(validation & test):
        raise RuntimeError("R61 split overlaps")
    if not np.all(train | validation | test):
        raise RuntimeError("R61 split omits examples")
    return (
        np.flatnonzero(train),
        np.flatnonzero(validation),
        np.flatnonzero(test),
        {
            "training_groups": train_groups,
            "validation_groups": validation_groups,
            "test_groups": test_groups,
        },
    )


class DeadOutcomeHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, hidden_layers: int):
        super().__init__()
        layers = []
        width = input_dim
        for _ in range(hidden_layers):
            layers.extend((nn.Linear(width, hidden_dim), nn.ReLU()))
            width = hidden_dim
        layers.append(nn.Linear(width, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)


def rank_auc(score: np.ndarray, label: np.ndarray) -> float | None:
    score = np.asarray(score, np.float64).reshape(-1)
    label = np.asarray(label, bool).reshape(-1)
    positive = int(label.sum())
    negative = int(len(label) - positive)
    if not positive or not negative:
        return None
    order = np.argsort(score, kind="stable")
    sorted_score = score[order]
    rank = np.empty(len(score), np.float64)
    start = 0
    while start < len(score):
        stop = start + 1
        while stop < len(score) and sorted_score[stop] == sorted_score[start]:
            stop += 1
        rank[order[start:stop]] = 0.5 * ((start + 1) + stop)
        start = stop
    return float(
        (rank[label].sum() - positive * (positive + 1) / 2.0)
        / (positive * negative)
    )


def metrics(score: np.ndarray, label: np.ndarray) -> dict:
    score = np.asarray(score, np.float64).reshape(-1)
    label = np.asarray(label, bool).reshape(-1)
    clipped = np.clip(score, 1e-7, 1.0 - 1e-7)
    order = np.argsort(score, kind="stable")
    bins = []
    for index, members in enumerate(np.array_split(order, 10)):
        if len(members):
            bins.append({
                "bin": index + 1,
                "commands": int(len(members)),
                "predicted_dead_mean": float(score[members].mean()),
                "observed_dead_rate": float(label[members].mean()),
                "observed_dead": int(label[members].sum()),
            })
    ece = sum(
        row["commands"]
        * abs(row["predicted_dead_mean"] - row["observed_dead_rate"])
        for row in bins
    ) / len(score)
    return {
        "commands": int(len(score)),
        "observed_dead": int(label.sum()),
        "observed_dead_rate": float(label.mean()),
        "predicted_dead_rate": float(score.mean()),
        "absolute_calibration_error": float(abs(score.mean() - label.mean())),
        "equal_count_10_bin_expected_calibration_error": float(ece),
        "Bernoulli_NLL": float(-np.mean(
            label * np.log(clipped) + (~label) * np.log1p(-clipped)
        )),
        "Brier_score": float(np.mean(np.square(score - label.astype(float)))),
        "rank_AUC": rank_auc(score, label),
        "calibration_bins": bins,
    }


def predict_members(
    member_states: list[dict], x: np.ndarray, mean: np.ndarray,
    std: np.ndarray, config: dict, device: str,
) -> np.ndarray:
    normalized = torch.as_tensor(
        (np.asarray(x, np.float32) - mean) / std, dtype=torch.float32
    )
    result = []
    for state in member_states:
        model = DeadOutcomeHead(**config).to(device)
        model.load_state_dict(state)
        model.eval()
        batches = []
        with torch.no_grad():
            for begin in range(0, len(normalized), 4096):
                batches.append(torch.sigmoid(
                    model(normalized[begin:begin + 4096].to(device))
                ).cpu().numpy())
        result.append(np.concatenate(batches))
    return np.stack(result, axis=1).astype(np.float32)


def train_members(
    x: np.ndarray, y: np.ndarray, train_index: np.ndarray,
    validation_index: np.ndarray, protocol: dict, device: str,
):
    spec = protocol["model"]
    input_mean = x[train_index].mean(axis=0).astype(np.float32)
    input_std = np.maximum(x[train_index].std(axis=0), 1e-6).astype(np.float32)
    normalized = torch.as_tensor(
        (x - input_mean) / input_std, dtype=torch.float32
    )
    target = torch.as_tensor(y, dtype=torch.float32)
    config = {
        "input_dim": int(x.shape[1]),
        "hidden_dim": int(spec["hidden_dimension"]),
        "hidden_layers": int(spec["hidden_layers"]),
    }
    states, histories = [], []
    for member in range(int(spec["ensemble_members"])):
        seed = int(protocol["training_population"]["split_seed"]) + 10_000 * (member + 1)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        model = DeadOutcomeHead(**config).to(device)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=float(spec["learning_rate"])
        )
        rng = np.random.default_rng(seed + 100_000)
        best_loss = math.inf
        best_state = None
        history = []
        for epoch in range(int(spec["epochs"])):
            model.train()
            order = rng.permutation(train_index)
            losses = []
            for begin in range(0, len(order), int(spec["batch_size"])):
                index = order[begin:begin + int(spec["batch_size"])]
                logits = model(normalized[index].to(device))
                loss = nn.functional.binary_cross_entropy_with_logits(
                    logits, target[index].to(device)
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
            model.eval()
            val_losses = []
            with torch.no_grad():
                for begin in range(0, len(validation_index), 4096):
                    index = validation_index[begin:begin + 4096]
                    val_losses.append(float(
                        nn.functional.binary_cross_entropy_with_logits(
                            model(normalized[index].to(device)),
                            target[index].to(device),
                        ).cpu()
                    ))
            validation_loss = float(np.mean(val_losses))
            history.append({
                "epoch": epoch + 1,
                "train_Bernoulli_NLL": float(np.mean(losses)),
                "validation_Bernoulli_NLL": validation_loss,
            })
            if validation_loss < best_loss:
                best_loss = validation_loss
                best_state = copy.deepcopy(model.state_dict())
            if (epoch + 1) % 25 == 0 or epoch + 1 == int(spec["epochs"]):
                print(
                    f"R61 member={member + 1}/{spec['ensemble_members']} "
                    f"epoch={epoch + 1}/{spec['epochs']} "
                    f"val_nll={validation_loss:.6f}",
                    flush=True,
                )
        if best_state is None:
            raise RuntimeError("R61 training produced no checkpoint")
        states.append(best_state)
        histories.append({
            "member": member,
            "best_validation_Bernoulli_NLL": best_loss,
            "epochs": history,
        })
    return states, histories, input_mean, input_std, config


def external_population(protocol: dict):
    commands_path = resolve(protocol["pinned_inputs"]["R52_commands"]["path"])
    readout_path = resolve(protocol["pinned_inputs"]["R53_predictions"]["path"])
    with np.load(commands_path, allow_pickle=False) as stored:
        arrays = {name: stored[name] for name in stored.files}
    with np.load(readout_path, allow_pickle=False) as stored:
        baseline = np.asarray(stored["mean_integrated_endpoint_inversion"], np.float32)
    rho = float(protocol["dead_outcome"]["rho_min_m"])
    keep, label = [], []
    for row in range(len(arrays["native_task_id"]) - 1):
        chained = (
            arrays["native_task_id"][row + 1] == arrays["native_task_id"][row]
            and arrays["episode"][row + 1] == arrays["episode"][row]
            and arrays["command_index"][row + 1] == arrays["command_index"][row] + 1
        )
        if chained and not bool(arrays["start_inverted"][row]):
            displacement = float(np.linalg.norm(
                arrays["endpoint_state"][row + 1, :2]
                - arrays["start_state"][row + 1, :2]
            ))
            keep.append(row)
            label.append(displacement <= rho)
    index = np.asarray(keep, np.int64)
    return (
        features(arrays["start_state"][index], arrays["command_xy"][index]),
        np.asarray(label, bool),
        baseline[index],
        index,
    )


def train_and_gate(args: argparse.Namespace) -> dict:
    protocol = load_protocol(args.protocol)
    preflight(args.protocol, args.output)
    x, y, group, source, source_summary = load_training_rows(protocol)
    train_index, validation_index, test_index, split = grouped_split(
        group, source, int(protocol["training_population"]["split_seed"])
    )
    states, histories, input_mean, input_std, config = train_members(
        x, y, train_index, validation_index, protocol, args.device
    )
    test_member = predict_members(
        states, x[test_index], input_mean, input_std, config, args.device
    )
    external_x, external_y, baseline_score, external_index = external_population(
        protocol
    )
    external_member = predict_members(
        states, external_x, input_mean, input_std, config, args.device
    )
    test_summary = metrics(test_member.mean(axis=1), y[test_index].astype(bool))
    baseline_summary = metrics(baseline_score, external_y)
    learned_summary = metrics(external_member.mean(axis=1), external_y)
    calibration_improved = (
        learned_summary["absolute_calibration_error"]
        < baseline_summary["absolute_calibration_error"]
    )
    auc_improved = learned_summary["rank_AUC"] > baseline_summary["rank_AUC"]
    passed = bool(calibration_improved and auc_improved)
    checkpoint = Path(args.output) / "dead_outcome_head.pt"
    payload = {
        "artifact_type": "generic_chained_dead_outcome_head",
        "revision": REVISION,
        "protocol_sha256": sha256(args.protocol),
        "rho_min_m": float(protocol["dead_outcome"]["rho_min_m"]),
        "input_mean": input_mean,
        "input_std": input_std,
        "config": config,
        "member_states": states,
        "split": split,
        "training_examples": int(len(train_index)),
        "validation_examples": int(len(validation_index)),
        "test_examples": int(len(test_index)),
        "training_source": list(PHASES),
        "task_reward_used": False,
    }
    atomic_torch(checkpoint, payload)
    artifact = Path(args.output) / "predictions.npz"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    temporary = artifact.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            test_index=test_index,
            test_label=y[test_index].astype(bool),
            test_member_dead_probability=test_member,
            external_R52_index=external_index,
            external_label=external_y,
            external_R53_integrated_dead_probability=baseline_score,
            external_R61_member_dead_probability=external_member,
        )
    os.replace(temporary, artifact)
    report = {
        "schema_version": 1,
        "revision": REVISION,
        "claim_level": protocol["claim_level"],
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256(args.protocol),
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": sha256(checkpoint),
        "prediction_artifact": str(artifact.resolve()),
        "prediction_artifact_sha256": sha256(artifact),
        "label": protocol["dead_outcome"],
        "source_summary": source_summary,
        "split_examples": {
            "training": int(len(train_index)),
            "validation": int(len(validation_index)),
            "test": int(len(test_index)),
        },
        "internal_held_out_R47_test": test_summary,
        "external_R52_upright_start_chained_population": {
            "R53_integrated_posture_baseline": baseline_summary,
            "R61_generic_dead_head": learned_summary,
        },
        "comparison": {
            "absolute_calibration_error_improved": calibration_improved,
            "rank_AUC_improved": auc_improved,
            "predeclared_gate_passed": passed,
            "reading": (
                "permit_separate_router_integration_revision"
                if passed else "do_not_integrate_dead_head_into_router"
            ),
        },
        "training_histories": histories,
        "native_task_rows_used_for_training": False,
        "native_task_rows_used_for_external_gate": True,
        "sealed_hidden_goal_panel_loaded": False,
        "dead_head_parameters_trained": True,
        "consequence_model_parameters_changed": False,
        "router_changed": False,
        "rollouts_performed": False,
        "task_reward_used": False,
        "passed": passed,
    }
    atomic_json(Path(args.output) / "report.json", report)
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("preflight", "train-and-gate"))
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.command == "preflight":
        preflight(args.protocol, args.output)
    else:
        train_and_gate(args)


if __name__ == "__main__":
    main()
