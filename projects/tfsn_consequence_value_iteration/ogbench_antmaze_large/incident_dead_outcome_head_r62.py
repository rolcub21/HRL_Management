#!/usr/bin/env python3
"""R62: predict incident death only from progress-demonstrating live starts."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    dead_outcome_head_r61 as r61,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = HERE / "INCIDENT_DEAD_OUTCOME_HEAD_PROTOCOL_R62.json"
REVISION = "tfsn_ogbench_antmaze_large_incident_dead_outcome_head_r62"


def load_protocol(path: Path = PROTOCOL) -> dict:
    protocol = json.loads(Path(path).read_text())
    expected = {
        "protocol_id": REVISION,
        "status": (
            "frozen_after_R61_failed_gate_and_before_any_R62_training_or_prediction"
        ),
        "claim_level": (
            "posthoc_offline_incident_dead_outcome_head_development_gate_only"
        ),
        "parent_revision": r61.REVISION,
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
            raise RuntimeError(f"R62 protocol has another {key}")
    if r61.sha256(r61.resolve(protocol["method_reference"])) != protocol[
        "method_reference_sha256"
    ]:
        raise RuntimeError("R62 method reference changed")
    for name, item in protocol["pinned_inputs"].items():
        source = r61.resolve(item["path"])
        if not source.is_file() or r61.sha256(source) != item["sha256"]:
            raise RuntimeError(f"R62 pinned input changed: {name}")
    specification = json.loads(r61.resolve(
        protocol["pinned_inputs"]["R47_final_specification"]["path"]
    ).read_text())
    if not np.isclose(
        float(specification["rho_min_m"]),
        float(protocol["incident_dead_outcome"]["rho_min_m"]),
        rtol=0.0,
        atol=np.finfo(np.float64).eps,
    ):
        raise RuntimeError("R62 rho_min changed")
    parent = json.loads(r61.resolve(
        protocol["pinned_inputs"]["R61_report"]["path"]
    ).read_text())
    if parent["comparison"] != {
        "absolute_calibration_error_improved": True,
        "predeclared_gate_passed": False,
        "rank_AUC_improved": False,
        "reading": "do_not_integrate_dead_head_into_router",
    }:
        raise RuntimeError("R62 parent R61 reading changed")
    return protocol


def preflight(protocol_path: Path, output: Path) -> dict:
    protocol = load_protocol(protocol_path)
    outcome = protocol["incident_dead_outcome"]
    checks = {
        "only_change_is_live_start_censoring": protocol[
            "single_change_from_R61"
        ].startswith("censor_rows"),
        "live_start_uses_progress_not_orientation": (
            "rho_min" in outcome["live_start_evidence"]
            and not outcome["orientation_or_torso_rule_used"]
        ),
        "chain_end_is_censored": outcome["last_command"].startswith("censored"),
        "same_split_as_R61": (
            int(protocol["training_population"]["split_seed"]) == 61000
            and "same_group_disjoint" in protocol["training_population"]["split"]
        ),
        "same_external_population_as_R61": (
            "exact_same_1172" in protocol["offline_gate"]["external_population"]
        ),
        "tie_does_not_pass": protocol["offline_gate"]["tie_policy"].startswith(
            "a_tie_does_not_pass"
        ),
        "unweighted_likelihood": (
            not protocol["model"]["class_weighting"]
            and not protocol["model"]["posthoc_probability_calibration"]
        ),
        "native_rows_are_not_training_data": not protocol[
            "training_population"
        ]["native_task_rows_used_for_training"],
        "router_is_unchanged": not protocol["router_changed"],
        "task_reward_is_unused": not protocol["task_reward_used"],
        "sealed_hidden_panel_is_unloaded": not protocol[
            "sealed_hidden_goal_panel_loaded"
        ],
    }
    for key in (
        "R47_bootstrap_manifest",
        "R47_acquisition_manifest",
        "R47_return_manifest",
    ):
        r61.verify_manifest(protocol["pinned_inputs"][key])
    checks["all_pinned_R47_shards_are_present"] = True
    payload = {
        "schema_version": 1,
        "protocol": str(Path(protocol_path).resolve()),
        "protocol_sha256": r61.sha256(protocol_path),
        "checks": checks,
        "rho_min_m": float(outcome["rho_min_m"]),
        "passed": all(checks.values()),
        "training_performed": False,
        "router_changed": False,
        "rollouts_performed": False,
        "task_reward_used": False,
    }
    r61.atomic_json(Path(output) / "preflight.json", payload)
    if not payload["passed"]:
        raise RuntimeError(f"R62 preflight failed: {checks}")
    print(json.dumps(payload, indent=2))
    return payload


def load_incident_rows(protocol: dict):
    rho = float(protocol["incident_dead_outcome"]["rho_min_m"])
    manifest_keys = {
        "bootstrap": "R47_bootstrap_manifest",
        "acquisition": "R47_acquisition_manifest",
        "return": "R47_return_manifest",
    }
    all_x, all_y, all_group, all_source = [], [], [], []
    source_summary = {}
    for source_id, phase in enumerate(r61.PHASES):
        directory, manifest = r61.verify_manifest(
            protocol["pinned_inputs"][manifest_keys[phase]]
        )
        phase_y = []
        censored_not_live = 0
        censored_chain_end = 0
        for task, part in enumerate(manifest["parts"]):
            with np.load(directory / part["file"], allow_pickle=False) as stored:
                states = np.asarray(stored["states"], np.float32)
                commands = np.asarray(stored["commands"], np.float32)
                command_index = np.asarray(stored["command_index"], np.int64)
            current, labels = [], []
            for row in range(len(commands)):
                if (
                    row + 1 >= len(commands)
                    or command_index[row] == 9
                    or command_index[row + 1] != command_index[row] + 1
                ):
                    censored_chain_end += 1
                    continue
                if not np.array_equal(states[row, -1], states[row + 1, 0]):
                    raise RuntimeError(
                        f"R62 chain discontinuity in {part['file']} row {row}"
                    )
                current_displacement = float(np.linalg.norm(
                    states[row, -1, :2] - states[row, 0, :2]
                ))
                if current_displacement <= rho:
                    censored_not_live += 1
                    continue
                next_displacement = float(np.linalg.norm(
                    states[row + 1, -1, :2] - states[row + 1, 0, :2]
                ))
                current.append(row)
                labels.append(next_displacement <= rho)
            index = np.asarray(current, np.int64)
            y = np.asarray(labels, np.float32)
            all_x.append(r61.features(states[index, 0], commands[index]))
            all_y.append(y)
            all_group.append(np.full(len(index), task, np.int32))
            all_source.append(np.full(len(index), source_id, np.int16))
            phase_y.append(y)
        phase_y = np.concatenate(phase_y)
        source_summary[phase] = {
            "eligible_live_start_examples": int(len(phase_y)),
            "incident_dead_labels": int(phase_y.sum()),
            "incident_dead_rate": float(phase_y.mean()),
            "censored_current_no_progress": int(censored_not_live),
            "censored_chain_end": int(censored_chain_end),
        }
    return (
        np.concatenate(all_x),
        np.concatenate(all_y),
        np.concatenate(all_group),
        np.concatenate(all_source),
        source_summary,
    )


def external_population(protocol: dict):
    adapter = dict(protocol)
    adapter["dead_outcome"] = protocol["incident_dead_outcome"]
    x, y, baseline, index = r61.external_population(adapter)
    with np.load(r61.resolve(
        protocol["pinned_inputs"]["R61_predictions"]["path"]
    ), allow_pickle=False) as parent:
        if not np.array_equal(index, parent["external_R52_index"]):
            raise RuntimeError("R62 external population differs from R61")
        if not np.array_equal(y, parent["external_label"]):
            raise RuntimeError("R62 external labels differ from R61")
        if not np.array_equal(
            baseline, parent["external_R53_integrated_dead_probability"]
        ):
            raise RuntimeError("R62 R53 baseline differs from R61")
    return x, y, baseline, index


def train_and_gate(args: argparse.Namespace) -> dict:
    protocol = load_protocol(args.protocol)
    preflight(args.protocol, args.output)
    x, y, group, source, source_summary = load_incident_rows(protocol)
    train_index, validation_index, test_index, split = r61.grouped_split(
        group, source, int(protocol["training_population"]["split_seed"])
    )
    states, histories, input_mean, input_std, config = r61.train_members(
        x, y, train_index, validation_index, protocol, args.device
    )
    test_member = r61.predict_members(
        states, x[test_index], input_mean, input_std, config, args.device
    )
    external_x, external_y, baseline_score, external_index = external_population(
        protocol
    )
    external_member = r61.predict_members(
        states, external_x, input_mean, input_std, config, args.device
    )
    internal = r61.metrics(
        test_member.mean(axis=1), y[test_index].astype(bool)
    )
    baseline = r61.metrics(baseline_score, external_y)
    learned = r61.metrics(external_member.mean(axis=1), external_y)
    calibration_improved = (
        learned["absolute_calibration_error"]
        < baseline["absolute_calibration_error"]
    )
    auc_improved = learned["rank_AUC"] > baseline["rank_AUC"]
    passed = bool(calibration_improved and auc_improved)
    checkpoint = Path(args.output) / "incident_dead_outcome_head.pt"
    r61.atomic_torch(checkpoint, {
        "artifact_type": "generic_incident_dead_outcome_head",
        "revision": REVISION,
        "protocol_sha256": r61.sha256(args.protocol),
        "rho_min_m": float(protocol["incident_dead_outcome"]["rho_min_m"]),
        "input_mean": input_mean,
        "input_std": input_std,
        "config": config,
        "member_states": states,
        "split": split,
        "training_examples": int(len(train_index)),
        "validation_examples": int(len(validation_index)),
        "test_examples": int(len(test_index)),
        "training_source": list(r61.PHASES),
        "task_reward_used": False,
    })
    artifact = Path(args.output) / "predictions.npz"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    temporary = artifact.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            test_index=test_index,
            test_label=y[test_index].astype(bool),
            test_member_incident_dead_probability=test_member,
            external_R52_index=external_index,
            external_label=external_y,
            external_R53_integrated_dead_probability=baseline_score,
            external_R62_member_incident_dead_probability=external_member,
        )
    os.replace(temporary, artifact)
    report = {
        "schema_version": 1,
        "revision": REVISION,
        "claim_level": protocol["claim_level"],
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": r61.sha256(args.protocol),
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": r61.sha256(checkpoint),
        "prediction_artifact": str(artifact.resolve()),
        "prediction_artifact_sha256": r61.sha256(artifact),
        "label": protocol["incident_dead_outcome"],
        "source_summary": source_summary,
        "split_examples": {
            "training": int(len(train_index)),
            "validation": int(len(validation_index)),
            "test": int(len(test_index)),
        },
        "internal_held_out_R47_live_start_test": internal,
        "external_R52_exact_R61_population": {
            "R53_integrated_posture_baseline": baseline,
            "R62_incident_dead_head": learned,
        },
        "comparison": {
            "absolute_calibration_error_improved": calibration_improved,
            "rank_AUC_improved": auc_improved,
            "predeclared_gate_passed": passed,
            "reading": (
                "permit_separate_router_integration_revision"
                if passed else "keep_R53_and_do_not_integrate_incident_dead_head"
            ),
        },
        "training_histories": histories,
        "native_task_rows_used_for_training": False,
        "native_task_rows_used_for_external_gate": True,
        "sealed_hidden_goal_panel_loaded": False,
        "incident_dead_head_parameters_trained": True,
        "consequence_model_parameters_changed": False,
        "router_changed": False,
        "rollouts_performed": False,
        "task_reward_used": False,
        "passed": passed,
    }
    r61.atomic_json(Path(args.output) / "report.json", report)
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
