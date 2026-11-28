#!/usr/bin/env python3
"""Measure R24's fixed landing-mode scale from the official CRL executor."""

from __future__ import annotations

import argparse
import json
import os
import pickle
from pathlib import Path

import numpy as np

from .. import audit_executor as base
from .. import audit_executor_adaptive_reach as adaptive
from .core import atomic_json, atomic_npz, sha256


def _require_hash(path: Path, expected: str, label: str) -> None:
    if sha256(path) != expected:
        raise RuntimeError(f"R24 sigma calibration {label} changed")


def _load_contract(args: argparse.Namespace) -> tuple[dict, dict, dict, dict]:
    protocol = json.loads(args.protocol.read_text())
    calibration = json.loads(args.calibration_protocol.read_text())
    executor = json.loads(args.executor.read_text())
    bank_meta = json.loads(args.bank_meta.read_text())
    if protocol["status"] != "frozen_design_pending_fresh_landing_mode_reference_sigma_record":
        raise RuntimeError("R24 landing-mode sigma protocol status changed")
    if calibration["status"] != "frozen_before_fresh_reference_executor_residual_execution":
        raise RuntimeError("R24 sigma calibration was not frozen before execution")
    if calibration["parent_r24_protocol_sha256"] != sha256(args.protocol):
        raise RuntimeError("R24 sigma calibration belongs to another R24 revision")
    reference = calibration["reference_executor"]
    bank = calibration["calibration_bank"]
    _require_hash(args.executor, reference["record_sha256"], "executor record")
    _require_hash(args.bank, bank["bank_sha256"], "held-out bank")
    _require_hash(args.bank_meta, bank["bank_metadata_sha256"], "bank metadata")
    _require_hash(
        args.validation,
        bank["held_out_validation_dataset_sha256"],
        "held-out validation dataset",
    )
    if executor["checkpoint_sha256"] != reference["checkpoint_sha256"]:
        raise RuntimeError("R24 sigma calibration executor checkpoint changed")
    if bank_meta["bank_sha256"] != bank["bank_sha256"]:
        raise RuntimeError("R24 sigma calibration bank metadata disagrees")
    if executor.get("native_evaluation_panel_accessed") is not False:
        raise RuntimeError("R24 sigma calibration executor opened the native panel")
    estimator = calibration["within_mode_estimator"]
    settings_path = Path(estimator["frozen_settings"])
    _require_hash(
        settings_path,
        estimator["frozen_settings_sha256"],
        "frozen TF-SN settings",
    )
    frozen = json.loads(settings_path.read_text())["global_computational"]
    expected = {
        "ensemble_members": frozen["consequence_ensemble_members"]["value"],
        "components": frozen["mixture_components_per_head"]["value"],
        "hidden_dimension": frozen["consequence_hidden_dimension"]["value"],
        "hidden_layers": frozen["consequence_hidden_layers"]["value"],
        "batch_size": frozen["training_batch_size"]["value"],
        "epochs": frozen["training_epochs"]["value"],
        "learning_rate": frozen["training_learning_rate"]["value"],
        "validation_fraction": frozen["validation_fraction"]["value"],
        "standard_deviation_floor": frozen["standard_deviation_floor"]["value"],
    }
    if any(estimator[key] != value for key, value in expected.items()):
        raise RuntimeError("R24 v3 mixture settings differ from frozen TF-SN")
    return protocol, calibration, executor, bank_meta


def _collect_residuals(
    args: argparse.Namespace,
    calibration: dict,
    executor: dict,
) -> dict[str, np.ndarray]:
    import flax.serialization
    import jax
    import ogbench
    from scipy.spatial import cKDTree

    checkpoint = Path(executor["checkpoint"])
    flags_path = Path(executor["flags"])
    _require_hash(checkpoint, executor["checkpoint_sha256"], "checkpoint")
    _require_hash(flags_path, executor["flags_sha256"], "executor flags")
    datasets = base.audited_datasets(args.dataset_audit)
    base.verify_audited_dataset(args.train_dataset, datasets["train"], "training")
    base.verify_audited_dataset(args.validation, datasets["validation"], "validation")
    flags = json.loads(flags_path.read_text())
    agent = base.create_agent(flags, args.train_dataset)
    with checkpoint.open("rb") as handle:
        agent = flax.serialization.from_state_dict(
            agent, pickle.load(handle)["agent"]
        )
    temperature = float(calibration["reference_executor"]["policy_temperature"])
    action_fn = jax.jit(
        lambda observation, goal, key: agent.sample_actions(
            observation, goal, seed=key, temperature=temperature
        )
    )
    contract = calibration["calibration_bank"]
    action_key = jax.random.PRNGKey(int(contract["policy_action_key_seed"]))

    with np.load(args.bank, allow_pickle=False) as stored:
        bank = {key: np.asarray(stored[key]) for key in stored.files}
    standardized_source = adaptive.standardized_sources(bank)
    source_tree = cKDTree(standardized_source)
    command_steps = int(contract["command_duration_primitive_steps"])
    commands_per_chain = int(contract["commands_per_chain"])
    if len(bank["reset_index"]) != int(contract["chains"]):
        raise RuntimeError("R24 sigma calibration chain count changed")
    with np.load(args.validation, allow_pickle=False) as data:
        validation_observation = np.asarray(data["observations"], np.float32)

    env = ogbench.make_env_and_datasets(
        "antmaze-large-navigate-v0",
        env_only=True,
        terminate_at_goal=False,
        success_timing="post",
        max_episode_steps=command_steps * commands_per_chain,
    )
    native = env.unwrapped if hasattr(env, "unwrapped") else env
    rows: dict[str, list] = {
        "endpoint_residual_xy": [],
        "endpoint_xy": [],
        "command_xy": [],
        "command_start_xy": [],
        "selected_source_index": [],
        "selected_target_index": [],
        "source_match_standardized_distance": [],
        "chain": [],
        "command_index": [],
        "simulator_reset_seed": [],
    }
    executed = 0
    try:
        for chain, reset_index in enumerate(bank["reset_index"]):
            reset_xy = validation_observation[int(reset_index), :2]
            reset_seed = int(contract["simulator_reset_seed_base"] + chain)
            reset_ij = tuple(int(value) for value in native.xy_to_ij(reset_xy))
            task_info = {
                "task_name": f"r24_sigma_calibration_{chain:03d}",
                "init_ij": reset_ij,
                "goal_ij": reset_ij,
            }
            np.random.seed(reset_seed)
            env.action_space.seed(reset_seed)
            env.reset(seed=reset_seed, options={"task_info": task_info})
            native.set_xy(reset_xy)
            native.set_goal(goal_xy=reset_xy)
            observation = np.asarray(native.get_ob(), np.float32)
            for command_index in range(commands_per_chain):
                match_distance, selected = source_tree.query(
                    adaptive.standardize_query(observation, bank), k=1, eps=0.0
                )
                selected = int(selected)
                command = observation.copy()
                command[:2] = bank["target_xy"][selected]
                start_xy = observation[:2].copy()
                native.set_goal(goal_xy=command[:2])
                for step in range(command_steps):
                    action_key, step_key = jax.random.split(action_key)
                    action = np.asarray(
                        action_fn(observation[None], command[None], step_key)
                    )[0]
                    observation, _reward, terminated, truncated, _info = env.step(
                        action
                    )
                    observation = np.asarray(observation, np.float32)
                    executed += 1
                    is_last = (
                        command_index == commands_per_chain - 1
                        and step == command_steps - 1
                    )
                    if (terminated or truncated) and not is_last:
                        raise RuntimeError(
                            "R24 sigma calibration ended before its fixed contract"
                        )
                endpoint = observation[:2].copy()
                target = command[:2].copy()
                rows["endpoint_residual_xy"].append(endpoint - target)
                rows["endpoint_xy"].append(endpoint)
                rows["command_xy"].append(target)
                rows["command_start_xy"].append(start_xy)
                rows["selected_source_index"].append(
                    int(bank["source_index"][selected])
                )
                rows["selected_target_index"].append(
                    int(bank["target_index"][selected])
                )
                rows["source_match_standardized_distance"].append(
                    float(match_distance)
                )
                rows["chain"].append(chain)
                rows["command_index"].append(command_index)
                rows["simulator_reset_seed"].append(reset_seed)
            print(
                f"R24 reference sigma chain={chain + 1}/{len(bank['reset_index'])}",
                flush=True,
            )
    finally:
        env.close()
    expected = int(contract["chains"]) * commands_per_chain * command_steps
    if executed != expected:
        raise RuntimeError("R24 sigma calibration primitive-step count changed")
    return {
        "endpoint_residual_xy": np.asarray(rows["endpoint_residual_xy"], np.float32),
        "endpoint_xy": np.asarray(rows["endpoint_xy"], np.float32),
        "command_xy": np.asarray(rows["command_xy"], np.float32),
        "command_start_xy": np.asarray(rows["command_start_xy"], np.float32),
        "selected_source_index": np.asarray(rows["selected_source_index"], np.int64),
        "selected_target_index": np.asarray(rows["selected_target_index"], np.int64),
        "source_match_standardized_distance": np.asarray(
            rows["source_match_standardized_distance"], np.float32
        ),
        "chain": np.asarray(rows["chain"], np.int16),
        "command_index": np.asarray(rows["command_index"], np.int16),
        "simulator_reset_seed": np.asarray(
            rows["simulator_reset_seed"], np.int64
        ),
        "policy_action_key_seed": np.asarray(
            int(contract["policy_action_key_seed"]), np.int64
        ),
    }


def select_landing_component(
    means: np.ndarray,
    stds: np.ndarray,
) -> dict:
    """Apply the predeclared total nearest-zero component ordering."""
    means = np.asarray(means, np.float64)
    stds = np.asarray(stds, np.float64)
    if means.ndim != 2 or means.shape[1] != 2 or stds.shape != means.shape:
        raise ValueError("landing components must be aligned Kx2 matrices")
    squared_norm = np.square(means).sum(axis=1)
    original_index = np.arange(len(means), dtype=np.int64)
    order = np.lexsort(
        (original_index, means[:, 1], means[:, 0], squared_norm)
    )
    selected = int(order[0])
    radial = np.sqrt(0.5 * np.square(stds).sum(axis=1))
    return {
        "selected_component_index": selected,
        "selected_mean_squared_norm_m2": float(squared_norm[selected]),
        "selected_mean_residual_xy_m": means[selected].tolist(),
        "selected_diagonal_standard_deviation_m": stds[selected].tolist(),
        "selected_radial_scale_m": float(radial[selected]),
        "component_mean_squared_norm_m2": squared_norm.tolist(),
        "component_radial_scale_m": radial.tolist(),
    }


def fit_within_mode_scale(
    residual: np.ndarray,
    settings: dict,
    checkpoint: Path,
    device: str = "cpu",
) -> dict:
    import torch

    from projects.tfsn_consequence_value_iteration.shared.factorized import (
        MDNConfig,
        MixtureDensityNetwork,
        train_head,
    )

    residual = np.asarray(residual, np.float32)
    if residual.ndim != 2 or residual.shape[1] != 2 or not np.isfinite(residual).all():
        raise ValueError("R24 sigma residuals must be a finite XY matrix")
    seed = int(settings["split_bootstrap_and_initialization_seed"])
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(len(residual))
    validation_count = max(
        1, int(round(float(settings["validation_fraction"]) * len(residual)))
    )
    validation_index = permutation[:validation_count]
    training_index = permutation[validation_count:]
    fitted = train_head(
        np.zeros((len(residual), 1), dtype=np.float32),
        residual,
        training_index,
        validation_index,
        seed,
        device,
        epochs=int(settings["epochs"]),
        batch_size=int(settings["batch_size"]),
        learning_rate=float(settings["learning_rate"]),
        label="R24_v3_reference_landing_mixture",
    )
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_payload = {
        "artifact_type": "R24_v3_reference_landing_mixture",
        "input_mean": fitted["input_mean"],
        "input_std": fitted["input_std"],
        "target_mean": fitted["target_mean"],
        "target_std": fitted["target_std"],
        "config": fitted["config"],
        "member_states": fitted["member_states"],
        "seed": seed,
        "training_index": training_index,
        "validation_index": validation_index,
    }
    temporary = checkpoint.with_name(f".{checkpoint.name}.{os.getpid()}.tmp")
    torch.save(checkpoint_payload, temporary)
    os.replace(temporary, checkpoint)
    config = MDNConfig(**fitted["config"])
    expected_config = {
        "components": int(settings["components"]),
        "ensemble_size": int(settings["ensemble_members"]),
        "hidden_dim": int(settings["hidden_dimension"]),
        "hidden_layers": int(settings["hidden_layers"]),
        "std_floor": float(settings["standard_deviation_floor"]),
    }
    if any(getattr(config, key) != value for key, value in expected_config.items()):
        raise RuntimeError("trained R24 v3 mixture differs from frozen TF-SN settings")
    members = []
    selected_scales = []
    for member in range(config.ensemble_size):
        model = MixtureDensityNetwork(config).to(device)
        model.load_state_dict(fitted["member_states"][member])
        model.eval()
        with torch.no_grad():
            logits, normalized_mean, normalized_std = model(
                torch.zeros((1, 1), dtype=torch.float32, device=device)
            )
            weight = torch.softmax(logits, dim=-1).cpu().numpy()[0]
            mean = (
                normalized_mean.cpu().numpy()[0]
                * fitted["target_std"][None, :]
                + fitted["target_mean"][None, :]
            )
            std = (
                normalized_std.cpu().numpy()[0]
                * fitted["target_std"][None, :]
            )
        selected = select_landing_component(mean, std)
        selected.update(
            {
                "member": member,
                "component_weight": weight.astype(np.float64).tolist(),
                "component_mean_residual_xy_m": mean.astype(np.float64).tolist(),
                "component_diagonal_standard_deviation_m": std.astype(
                    np.float64
                ).tolist(),
                "best_validation_normalized_nll": float(
                    fitted["histories"][member]["best_validation_normalized_nll"]
                ),
            }
        )
        members.append(selected)
        selected_scales.append(selected["selected_radial_scale_m"])
    sigma = float(np.mean(selected_scales))
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise RuntimeError("R24 landing-mode reference sigma is invalid")
    return {
        "landing_sigma_m": sigma,
        "ensemble_members": members,
        "selected_member_radial_scale_m": selected_scales,
        "aggregation": "arithmetic_mean_of_selected_member_radial_scales",
        "component_selection": settings["landing_component"],
        "no_clear_component_rule": settings["no_clear_component_rule"],
        "exact_tie_rule": settings["exact_tie_rule"],
        "training_examples": int(len(training_index)),
        "validation_examples": int(len(validation_index)),
        "all_members_finite": bool(
            np.isfinite(selected_scales).all()
            and all(
                np.isfinite(row["best_validation_normalized_nll"])
                for row in members
            )
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("collect", "fit"), required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--calibration-protocol", type=Path, required=True)
    parser.add_argument("--dataset-audit", type=Path, required=True)
    parser.add_argument("--executor", type=Path, required=True)
    parser.add_argument("--train-dataset", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--bank-meta", type=Path, required=True)
    parser.add_argument("--residuals", type=Path, required=True)
    parser.add_argument("--mixture-checkpoint", type=Path)
    parser.add_argument("--fit-device", default="cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    protocol, calibration, executor, bank_meta = _load_contract(args)
    if args.mode == "collect" and not args.residuals.is_file():
        residual_rows = _collect_residuals(args, calibration, executor)
        atomic_npz(args.residuals, **residual_rows)
    elif args.residuals.is_file():
        with np.load(args.residuals, allow_pickle=False) as stored:
            residual_rows = {key: np.asarray(stored[key]) for key in stored.files}
    else:
        raise FileNotFoundError(
            "collect the frozen R24 reference residual bank before fitting sigma"
        )
    expected_rows = int(calibration["calibration_bank"]["chains"]) * int(
        calibration["calibration_bank"]["commands_per_chain"]
    )
    if len(residual_rows["endpoint_residual_xy"]) != expected_rows:
        raise RuntimeError("R24 sigma residual artifact has another row count")
    if args.mode == "collect":
        print(
            json.dumps(
                {
                    "schema_version": 1,
                    "protocol_id": calibration["protocol_id"],
                    "artifact": str(args.residuals.resolve()),
                    "artifact_sha256": sha256(args.residuals),
                    "residual_rows": expected_rows,
                    "passed": True,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return
    if args.output is None:
        raise ValueError("R24 sigma fit mode requires --output")
    if args.mixture_checkpoint is None:
        raise ValueError("R24 sigma fit mode requires --mixture-checkpoint")
    estimate = fit_within_mode_scale(
        residual_rows["endpoint_residual_xy"],
        calibration["within_mode_estimator"],
        args.mixture_checkpoint,
        args.fit_device,
    )
    payload = {
        "schema_version": 1,
        "protocol_id": protocol["protocol_id"],
        "method_revision": protocol["method_revision"],
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256(args.protocol),
        "calibration_protocol": str(args.calibration_protocol.resolve()),
        "calibration_protocol_sha256": sha256(args.calibration_protocol),
        "source": str(args.residuals.resolve()),
        "source_sha256": sha256(args.residuals),
        "source_executor": calibration["reference_executor"]["name"],
        "source_executor_checkpoint_sha256": executor["checkpoint_sha256"],
        "held_out_bank": str(args.bank.resolve()),
        "held_out_bank_sha256": bank_meta["bank_sha256"],
        "residual_rows": expected_rows,
        "landing_sigma_m": estimate["landing_sigma_m"],
        "estimator": "direct_held_out_nearest_zero_landing_component_within_mode_radial_scale_ensemble_mean",
        "mixture": estimate,
        "mixture_checkpoint": str(args.mixture_checkpoint.resolve()),
        "mixture_checkpoint_sha256": sha256(args.mixture_checkpoint),
        "task_reward_used": False,
        "native_evaluation_panel_accessed": False,
        "passed": bool(estimate["all_members_finite"]),
    }
    if not payload["passed"]:
        raise RuntimeError("R24 landing-mode reference mixture fit is invalid")
    if args.output.is_file():
        existing = json.loads(args.output.read_text())
        if existing != payload:
            raise RuntimeError("existing R24 v3 landing-mode sigma freeze differs")
    else:
        atomic_json(args.output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
