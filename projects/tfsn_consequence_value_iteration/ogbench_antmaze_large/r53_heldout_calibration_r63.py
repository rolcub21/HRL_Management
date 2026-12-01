#!/usr/bin/env python3
"""R63: distinguish global R53 miscalibration from planner selection bias."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    posture_density_flip_readout_r53 as r53,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    native_r47_flip_discrimination_r52 as r52,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_bootstrap import (
    atomic_json,
)
from projects.tfsn_consequence_value_iteration.shared.stochastic_landing_backup import (
    quaternion_uprightness,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = HERE / "R53_HELDOUT_CALIBRATION_PROTOCOL_R63.json"
REVISION = "tfsn_ogbench_antmaze_large_r53_heldout_calibration_r63"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_protocol(path: Path = PROTOCOL) -> dict:
    protocol = json.loads(Path(path).read_text())
    expected = {
        "protocol_id": REVISION,
        "risk_readout_under_diagnosis": r53.REVISION,
        "learned_head_branch_status": (
            "closed_after_R61_and_R62_both_failed_to_improve_R53_rank_AUC_"
            "on_the_external_planner_command_population"
        ),
        "native_task_rows_loaded_in_R63": False,
        "sealed_hidden_goal_panel_loaded": False,
        "model_parameters_changed": False,
        "router_changed": False,
        "training_performed": False,
        "rollouts_performed": False,
        "task_reward_used": False,
        "task_gradient_updates": 0,
        "oracle_inputs": [],
    }
    for key, value in expected.items():
        if protocol.get(key) != value:
            raise RuntimeError(f"R63 protocol has another {key}")
    reference = resolve(protocol["method_reference"])
    if sha256(reference) != protocol["method_reference_sha256"]:
        raise RuntimeError("R63 method reference changed")
    for name, item in protocol["pinned_inputs"].items():
        source = resolve(item["path"])
        if sha256(source) != item["sha256"]:
            raise RuntimeError(f"R63 pinned input changed: {name}")
    uncertainty = protocol["uncertainty"]
    if (
        uncertainty.get("method")
        != "nonparametric_bootstrap_of_complete_heldout_R47_task_groups"
        or int(uncertainty.get("replicates", 0)) != 10_000
        or int(uncertainty.get("seed", -1)) != 63_000
        or uncertainty.get("interval") != "equal_tailed_95_percent_interval"
    ):
        raise RuntimeError("R63 uncertainty contract changed")
    integration = protocol["R53_readout"]
    if integration.get("integration") != "identical_to_R53":
        raise RuntimeError("R63 changed the R53 readout")
    return protocol


def _checkpoint(path: Path) -> dict:
    import torch

    return torch.load(path, map_location="cpu", weights_only=False)


def load_heldout_population(protocol: dict) -> dict[str, np.ndarray | list[int]]:
    # Lazy import keeps the static protocol tests independent of the training
    # stack while reusing the exact loader and split used to fit R47.
    from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23 import (
        prepare_stage,
    )

    checkpoint_path = resolve(
        protocol["pinned_inputs"]["R47_consequence"]["path"]
    )
    preparation = checkpoint_path.parents[2]
    states, commands, endpoints, task_id, source_id, phases = (
        prepare_stage.load_rows(preparation, "final")
    )
    checkpoint = _checkpoint(checkpoint_path)
    train_index, validation_index, recomputed_held = prepare_stage.grouped_split(
        task_id,
        source_id,
        len(phases),
        int(checkpoint["split_seed"]),
    )
    saved_held = [int(value) for value in checkpoint["held_out_task_groups"]]
    if recomputed_held != saved_held:
        raise RuntimeError("R63 could not reproduce R47 held-out task groups")
    if len(validation_index) != int(checkpoint["validation_commands"]):
        raise RuntimeError("R63 validation command count changed")
    if len(train_index) != int(checkpoint["training_commands"]):
        raise RuntimeError("R63 training command count changed")
    if np.intersect1d(train_index, validation_index).size:
        raise RuntimeError("R63 R47 training and validation rows overlap")
    return {
        "states": np.asarray(states[validation_index], np.float32),
        "commands": np.asarray(commands[validation_index], np.float32),
        "endpoints": np.asarray(endpoints[validation_index], np.float32),
        "task_group": np.asarray(task_id[validation_index], np.int64),
        "source_id": np.asarray(source_id[validation_index], np.int16),
        "held_groups": saved_held,
        "train_index": train_index,
        "validation_index": validation_index,
    }


def grouped_ratio_bootstrap(
    score: np.ndarray,
    label: np.ndarray,
    group: np.ndarray,
    replicates: int,
    seed: int,
) -> dict:
    score = np.asarray(score, np.float64).reshape(-1)
    label = np.asarray(label, bool).reshape(-1)
    group = np.asarray(group, np.int64).reshape(-1)
    if not (len(score) == len(label) == len(group)):
        raise ValueError("R63 bootstrap arrays do not align")
    groups = np.unique(group)
    observed = np.asarray([label[group == item].sum() for item in groups], float)
    predicted = np.asarray([score[group == item].sum() for item in groups], float)
    counts = np.asarray([(group == item).sum() for item in groups], int)
    if not len(groups) or np.any(predicted <= 0.0):
        raise ValueError("R63 bootstrap group has no predicted risk")
    rng = np.random.default_rng(int(seed))
    draw = rng.integers(0, len(groups), size=(int(replicates), len(groups)))
    ratio = observed[draw].sum(axis=1) / predicted[draw].sum(axis=1)
    low, high = np.quantile(ratio, [0.025, 0.975])
    return {
        "task_groups": int(len(groups)),
        "commands_per_group_minimum": int(counts.min()),
        "commands_per_group_maximum": int(counts.max()),
        "replicates": int(replicates),
        "seed": int(seed),
        "point_ratio": float(label.sum() / score.sum()),
        "ratio_interval_95": [float(low), float(high)],
        "bootstrap_ratio_mean": float(ratio.mean()),
        "bootstrap_ratio_median": float(np.median(ratio)),
    }


def classify_branch(
    preparation_interval: list[float], planner_selected_ratio: float
) -> dict:
    low, high = map(float, preparation_interval)
    planner = float(planner_selected_ratio)
    global_miscalibration = low > 1.0
    preparation_compatible_with_calibration = low <= 1.0 <= high
    same_scale_support = low <= planner <= high
    selection_specific = (
        preparation_compatible_with_calibration and planner > high
    )
    if global_miscalibration:
        reading = "global_miscalibration_calibrate_from_preparation"
    elif selection_specific:
        reading = "selection_specific_use_split_ensemble_cross_fitting"
    else:
        reading = "inconclusive_do_not_change_router"
    return {
        "predeclared_reading": reading,
        "global_miscalibration": bool(global_miscalibration),
        "preparation_compatible_with_calibration": bool(
            preparation_compatible_with_calibration
        ),
        "same_scale_support": bool(same_scale_support),
        "selection_specific": bool(selection_specific),
        "planner_selected_reference_ratio": planner,
    }


def atomic_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def preflight(args: argparse.Namespace) -> dict:
    protocol = load_protocol(args.protocol)
    population = load_heldout_population(protocol)
    r53_report = json.loads(resolve(
        protocol["pinned_inputs"]["R53_report"]["path"]
    ).read_text())
    r62_report = json.loads(resolve(
        protocol["pinned_inputs"]["R62_failed_report"]["path"]
    ).read_text())
    primary = r53_report["integrated_density_readout"]["upright_start_primary"]
    checks = {
        "exact_R47_validation_command_count": len(population["states"])
        == int(protocol["population"]["expected_commands_before_upright_start_filter"]),
        "exact_R47_held_groups_reproduced": len(population["held_groups"]) == 48,
        "R47_training_and_validation_are_disjoint": not np.intersect1d(
            population["train_index"], population["validation_index"]
        ).size,
        "R53_planner_reference_has_observed_and_predicted_risk": (
            float(primary["observed_inversion_rate"]) > 0.0
            and float(primary["predicted_inversion_rate_mean"]) > 0.0
        ),
        "R62_failed_external_discrimination_gate": (
            not bool(r62_report["comparison"]["predeclared_gate_passed"])
            and r62_report["comparison"]["reading"]
            == "keep_R53_and_do_not_integrate_incident_dead_head"
        ),
        "native_task_commands_not_loaded": not protocol[
            "native_task_rows_loaded_in_R63"
        ],
        "model_parameters_unchanged": not protocol["model_parameters_changed"],
        "router_unchanged": not protocol["router_changed"],
        "no_training": not protocol["training_performed"],
        "no_rollouts": not protocol["rollouts_performed"],
        "task_reward_unused": not protocol["task_reward_used"],
    }
    report = {
        "schema_version": 1,
        "audit_revision": REVISION,
        "claim_level": protocol["claim_level"],
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256(args.protocol),
        "checks": checks,
        "passed": all(checks.values()),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / "preflight.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        raise RuntimeError(f"R63 preflight failed: {checks}")
    return report


def evaluate(args: argparse.Namespace) -> dict:
    protocol = load_protocol(args.protocol)
    population = load_heldout_population(protocol)
    states = np.asarray(population["states"], np.float32)
    commands = np.asarray(population["commands"], np.float32)
    endpoints = np.asarray(population["endpoints"], np.float32)
    group = np.asarray(population["task_group"], np.int64)
    start_inverted = quaternion_uprightness(states[:, 3:7]) <= 0.0
    endpoint_inverted = quaternion_uprightness(endpoints[:, 3:7]) <= 0.0

    integration = r53.load_protocol(resolve(
        protocol["pinned_inputs"]["R53_protocol"]["path"]
    ))["posture_integration"]
    normal = r53.sobol_standard_normal(int(integration["points"]))
    model = r53.AntConsequenceAdapter(
        resolve(protocol["pinned_inputs"]["R47_consequence"]["path"]),
        args.device,
    )
    member = np.stack([
        r53.integrated_member_risk(
            model,
            states,
            commands,
            index,
            normal,
            int(integration["batch_components"]),
        )
        for index in range(len(model.members))
    ], axis=1)
    score = member.mean(axis=1)
    primary = ~start_inverted
    primary_summary = r52.population_summary(
        score[primary], member[primary], endpoint_inverted[primary]
    )
    all_summary = r52.population_summary(score, member, endpoint_inverted)
    uncertainty = protocol["uncertainty"]
    bootstrap = grouped_ratio_bootstrap(
        score[primary],
        endpoint_inverted[primary],
        group[primary],
        int(uncertainty["replicates"]),
        int(uncertainty["seed"]),
    )
    r53_report = json.loads(resolve(
        protocol["pinned_inputs"]["R53_report"]["path"]
    ).read_text())
    planner = r53_report["integrated_density_readout"]["upright_start_primary"]
    planner_ratio = float(planner["observed_inversion_rate"]) / float(
        planner["predicted_inversion_rate_mean"]
    )
    branch = classify_branch(bootstrap["ratio_interval_95"], planner_ratio)

    checks = {
        "exact_R47_validation_command_count": len(states) == int(
            protocol["population"]["expected_commands_before_upright_start_filter"]
        ),
        "primary_population_is_nonempty": bool(primary.any()),
        "primary_contains_observed_endpoint_inversions": bool(
            endpoint_inverted[primary].any()
        ),
        "three_frozen_R53_members_evaluated": member.shape == (len(states), 3),
        "all_predictions_are_finite_probabilities": bool(
            np.isfinite(member).all()
            and (member >= 0.0).all()
            and (member <= 1.0).all()
        ),
        "complete_heldout_groups_bootstrapped": bootstrap["task_groups"] == 48,
        "exact_bootstrap_contract_used": (
            bootstrap["replicates"] == 10_000
            and bootstrap["seed"] == 63_000
        ),
        "branch_is_predeclared": branch["predeclared_reading"] in {
            "global_miscalibration_calibrate_from_preparation",
            "selection_specific_use_split_ensemble_cross_fitting",
            "inconclusive_do_not_change_router",
        },
        "native_task_commands_not_loaded": not protocol[
            "native_task_rows_loaded_in_R63"
        ],
        "model_parameters_unchanged": not protocol["model_parameters_changed"],
        "router_unchanged": not protocol["router_changed"],
        "no_training": not protocol["training_performed"],
        "no_rollouts": not protocol["rollouts_performed"],
        "task_reward_unused": not protocol["task_reward_used"],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    artifact = args.output / "heldout_predictions.npz"
    atomic_npz(
        artifact,
        member_integrated_endpoint_inversion=member,
        mean_integrated_endpoint_inversion=score,
        start_inverted=start_inverted,
        endpoint_inverted=endpoint_inverted,
        task_group=group,
        source_id=np.asarray(population["source_id"], np.int16),
        primary_upright_start=primary,
    )
    report = {
        "schema_version": 1,
        "audit_revision": REVISION,
        "claim_level": protocol["claim_level"],
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256(args.protocol),
        "artifact": str(artifact.resolve()),
        "artifact_sha256": sha256(artifact),
        "R47_heldout_preparation_commands": {
            "upright_start_primary": primary_summary,
            "all_commands_secondary": all_summary,
            "group_bootstrap": bootstrap,
        },
        "R53_planner_selected_reference": {
            "commands": int(planner["commands"]),
            "observed_inversion_rate": float(planner["observed_inversion_rate"]),
            "predicted_inversion_rate_mean": float(
                planner["predicted_inversion_rate_mean"]
            ),
            "observed_to_predicted_ratio": planner_ratio,
            "rank_AUC": float(planner["rank_AUC"]),
        },
        "predeclared_branch_result": branch,
        "checks": checks,
        "passed": all(checks.values()),
        "native_task_rows_already_opened_in_parent_R53": True,
        "native_task_rows_loaded_in_R63": False,
        "sealed_hidden_goal_panel_loaded": False,
        "model_parameters_changed": False,
        "router_changed": False,
        "training_performed": False,
        "rollouts_performed": False,
        "task_reward_used": False,
        "task_gradient_updates": 0,
        "oracle_inputs": [],
    }
    atomic_json(args.output / "report.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        raise RuntimeError(f"R63 audit failed: {checks}")
    return report


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser()
    subparsers = value.add_subparsers(dest="command", required=True)
    for name in ("preflight", "evaluate"):
        command = subparsers.add_parser(name)
        command.add_argument("--protocol", type=Path, default=PROTOCOL)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--device", default="cpu")
        command.set_defaults(func=preflight if name == "preflight" else evaluate)
    return value


def main() -> None:
    args = parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
