#!/usr/bin/env python3
"""R53: integrate frozen posture density over the inverted Ant region."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import types
from pathlib import Path

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

# Reused Ant modules import gymnasium_robotics only for historical environment
# registration.  This offline OGBench audit constructs no Gymnasium environment.
if "gymnasium_robotics" not in sys.modules:
    sys.modules["gymnasium_robotics"] = types.ModuleType("gymnasium_robotics")

from projects.tfsn_consequence_value_iteration.antmaze.recorded_transition_planning import (
    consequence_inputs,
)
from projects.tfsn_consequence_value_iteration.antmaze.r48_rule_free_r39 import (
    AntConsequenceAdapter,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    native_r47_flip_discrimination_r52 as r52,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_bootstrap import (
    atomic_json,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = HERE / "POSTURE_DENSITY_FLIP_READOUT_PROTOCOL_R53.json"
REVISION = "tfsn_ogbench_antmaze_large_posture_density_flip_readout_r53"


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
    value = json.loads(Path(path).read_text())
    expected = {
        "protocol_id": REVISION,
        "readout_revision": REVISION,
        "parent_diagnostic_revision": r52.AUDIT_REVISION,
        "model_parameters_changed": False,
        "router_changed": False,
        "training_performed": False,
        "task_reward_used": False,
        "task_gradient_updates": 0,
        "sealed_hidden_goal_panel_loaded": False,
    }
    for key, item in expected.items():
        if value.get(key) != item:
            raise RuntimeError(f"R53 protocol has another {key}")
    integration = value["posture_integration"]
    if (
        integration.get("method")
        != "deterministic_unscrambled_Sobol_standard_normal_quasi_Monte_Carlo"
        or int(integration.get("dimensions", 0)) != 4
        or int(integration.get("points", 0)) != 4096
        or int(integration.get("batch_components", 0)) != 512
    ):
        raise RuntimeError("R53 integration contract changed")
    for item in value["pinned_inputs"].values():
        pinned = resolve(item["path"])
        if sha256(pinned) != item["sha256"]:
            raise RuntimeError(f"R53 pinned input changed: {pinned}")
    return value


def sobol_standard_normal(points: int) -> np.ndarray:
    exponent = int(round(np.log2(int(points))))
    if 2**exponent != int(points):
        raise ValueError("Sobol point count must be a power of two")
    uniform = qmc.Sobol(d=4, scramble=False).random_base2(exponent)
    half = 0.5 / float(points)
    return ndtri(np.clip(uniform, half, 1.0 - half)).astype(np.float32)


def gaussian_inversion_probability(
    mean: np.ndarray,
    std: np.ndarray,
    standard_normal: np.ndarray,
    component_batch: int,
) -> np.ndarray:
    """P(qx^2 + qy^2 >= qw^2 + qz^2) for diagonal Gaussians."""
    mean = np.asarray(mean, np.float32).reshape(-1, 4)
    std = np.asarray(std, np.float32).reshape(-1, 4)
    if mean.shape != std.shape or np.any(std <= 0.0):
        raise ValueError("R53 quaternion Gaussians are invalid")
    result = np.empty(len(mean), np.float32)
    z = np.asarray(standard_normal, np.float32).reshape(-1, 4)
    for begin in range(0, len(mean), int(component_batch)):
        stop = min(begin + int(component_batch), len(mean))
        sample = mean[begin:stop, None] + std[begin:stop, None] * z[None]
        inverted = (
            np.square(sample[..., 1]) + np.square(sample[..., 2])
            >= np.square(sample[..., 0]) + np.square(sample[..., 3])
        )
        result[begin:stop] = inverted.mean(axis=1, dtype=np.float64)
    return result


def integrated_member_risk(
    model,
    states: np.ndarray,
    commands: np.ndarray,
    member: int,
    standard_normal: np.ndarray,
    component_batch: int,
    command_batch: int = 128,
) -> np.ndarray:
    rows = []
    for begin in range(0, len(states), int(command_batch)):
        stop = min(begin + int(command_batch), len(states))
        state = states[begin:stop]
        command = commands[begin:stop]
        features = consequence_inputs(state, command)
        spatial_weight, residual, _spatial_std = model.spatial_parameters(
            features, int(member)
        )
        endpoint_xy = command[:, None] + residual
        posture_weight, posture_mean, posture_std = model._posture_parameters(
            features, endpoint_xy, int(member)
        )
        # Full-state quaternion 3:7 is conditional-posture coordinates 1:5.
        probability = gaussian_inversion_probability(
            posture_mean[..., 1:5],
            posture_std[..., 1:5],
            standard_normal,
            component_batch,
        ).reshape(posture_weight.shape)
        conditional = (posture_weight * probability).sum(axis=2)
        rows.append((spatial_weight * conditional).sum(axis=1))
        print(
            f"R53 member={member + 1}/3 commands={stop}/{len(states)}",
            flush=True,
        )
    return np.concatenate(rows).astype(np.float32)


def evaluate(args: argparse.Namespace) -> dict:
    protocol = load_protocol(args.protocol)
    pins = protocol["pinned_inputs"]
    r52_report = json.loads(resolve(pins["R52_report"]["path"]).read_text())
    with np.load(resolve(pins["R52_commands"]["path"]), allow_pickle=False) as stored:
        states = np.asarray(stored["start_state"], np.float32)
        commands = np.asarray(stored["command_xy"], np.float32)
        start_inverted = np.asarray(stored["start_inverted"], bool)
        endpoint_inverted = np.asarray(stored["endpoint_inverted"], bool)
        old_member = np.asarray(
            stored["member_predicted_endpoint_inversion"], np.float32
        )
    integration = protocol["posture_integration"]
    normal = sobol_standard_normal(int(integration["points"]))
    model = AntConsequenceAdapter(
        resolve(pins["R47_consequence"]["path"]), args.device
    )
    member = np.stack([
        integrated_member_risk(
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
    new_primary = r52.population_summary(
        score[primary], member[primary], endpoint_inverted[primary]
    )
    new_secondary = r52.population_summary(score, member, endpoint_inverted)
    old_primary = r52_report["upright_start_primary"]
    old_secondary = r52_report["all_noncensored_commands_secondary"]
    old_error = abs(float(old_primary["observed_minus_predicted_rate"]))
    new_error = abs(float(new_primary["observed_minus_predicted_rate"]))
    old_auc = float(old_primary["rank_AUC"])
    new_auc = float(new_primary["rank_AUC"])
    calibration_improved = new_error < old_error
    auc_improved = new_auc > old_auc
    if calibration_improved and auc_improved:
        reading = "readout_improves_both_integrate_it_before_router_gate"
    elif calibration_improved:
        reading = "calibration_only_improves_train_direct_discrete_flip_outcome"
    elif auc_improved:
        reading = "ranking_only_improves_readout_still_needs_calibration"
    else:
        reading = "density_readout_does_not_repair_R52_defect"
    checks = {
        "exact_R52_command_population_loaded": len(states) == 1559,
        "exact_R52_primary_population_loaded": int(primary.sum()) == int(
            old_primary["commands"]
        ),
        "three_frozen_ensemble_members_integrated": member.shape == (1559, 3),
        "all_predictions_are_finite_probabilities": bool(
            np.isfinite(member).all() and (member >= 0.0).all()
            and (member <= 1.0).all()
        ),
        "observed_labels_unchanged": int(endpoint_inverted[primary].sum())
        == int(old_primary["observed_inversions"]),
        "model_parameters_unchanged": not protocol["model_parameters_changed"],
        "router_unchanged": not protocol["router_changed"],
        "no_training": not protocol["training_performed"],
    }
    args.artifact.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.artifact.with_name(f".{args.artifact.name}.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            member_integrated_endpoint_inversion=member,
            mean_integrated_endpoint_inversion=score,
            old_member_component_mean_endpoint_inversion=old_member,
            start_inverted=start_inverted,
            endpoint_inverted=endpoint_inverted,
        )
    temporary.replace(args.artifact)
    report = {
        "schema_version": 1,
        "audit_revision": REVISION,
        "claim_level": protocol["claim_level"],
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256(args.protocol),
        "artifact": str(args.artifact.resolve()),
        "artifact_sha256": sha256(args.artifact),
        "old_component_mean_readout": {
            "upright_start_primary": old_primary,
            "all_commands_secondary": old_secondary,
        },
        "integrated_density_readout": {
            "upright_start_primary": new_primary,
            "all_commands_secondary": new_secondary,
        },
        "comparison": {
            "primary_absolute_calibration_error_old": old_error,
            "primary_absolute_calibration_error_integrated": new_error,
            "primary_calibration_improved": calibration_improved,
            "primary_AUC_old": old_auc,
            "primary_AUC_integrated": new_auc,
            "primary_AUC_improved": auc_improved,
            "predeclared_reading": reading,
        },
        "integration": integration,
        "checks": checks,
        "passed": all(checks.values()),
        "native_task_rows_already_opened": True,
        "sealed_hidden_goal_panel_loaded": False,
        "model_parameters_changed": False,
        "router_changed": False,
        "training_performed": False,
        "task_reward_used": False,
        "task_gradient_updates": 0,
        "oracle_inputs": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        raise RuntimeError(f"R53 audit failed: {checks}")
    return report


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser()
    value.add_argument("--protocol", type=Path, default=PROTOCOL)
    value.add_argument("--output", type=Path, required=True)
    value.add_argument("--artifact", type=Path, required=True)
    value.add_argument("--device", default="cuda")
    return value


def main() -> None:
    evaluate(parser().parse_args())


if __name__ == "__main__":
    main()
