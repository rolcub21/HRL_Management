#!/usr/bin/env python3
"""Audit an R27 curriculum checkpoint on the immutable R21 bank."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from stable_baselines3 import SAC
import torch

from .. import audit_executor as base
from .. import audit_executor_adaptive_reach as r21
from ..outcome_executor_r24.core import atomic_json
from ..outcome_executor_r24.environment import OutcomeCommandEnv
from .core import FrozenCRLActor, compose_action, policy_observation, sha256


def frozen_action(actor, native, target, device):
    with torch.no_grad():
        value = actor(
            torch.as_tensor(native[None], dtype=torch.float32, device=device),
            torch.as_tensor(target[None], dtype=torch.float32, device=device),
        )[0]
    return value.cpu().numpy().astype(np.float32)


def evaluate(args: argparse.Namespace) -> dict:
    protocol = json.loads(args.protocol.read_text())
    development = json.loads(args.development_protocol.read_text())
    summary = json.loads(args.training_summary.read_text())
    bank_meta = json.loads(args.r21_bank_meta.read_text())
    if summary["protocol_id"] != protocol["protocol_id"]:
        raise RuntimeError("R27 checkpoint belongs to another protocol")
    checkpoint = Path(summary["checkpoint"])
    if sha256(checkpoint) != summary["checkpoint_sha256"]:
        raise RuntimeError("R27 checkpoint changed")
    if sha256(args.r21_bank) != protocol["gate"]["R21_bank_sha256"]:
        raise RuntimeError("R27 audit bank changed")
    model = SAC.load(str(checkpoint), device=args.device)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    actor = FrozenCRLActor(args.base_actor).to(device)
    actor_error = actor.verify_reference()
    with np.load(args.r21_bank, allow_pickle=False) as stored:
        bank = {key: np.asarray(stored[key]) for key in stored.files}
    with np.load(args.training_bank, allow_pickle=False) as stored:
        reset_bank = np.asarray(stored["reset_xy"], np.float32)
    standardized = r21.standardized_sources(bank)
    tree = cKDTree(standardized)
    with np.load(args.validation, allow_pickle=False) as data:
        validation = np.asarray(data["observations"], np.float32)
    command_steps = int(protocol["objective"]["command_duration_primitive_steps"])
    commands_per_chain = 10
    evaluator_radius = float(development["benchmark"]["success_radius_m"])
    environment = OutcomeCommandEnv(reset_bank, command_steps, command_steps * commands_per_chain)
    rows = []
    executed_steps = 0
    try:
        for chain, reset_index in enumerate(bank["reset_index"]):
            environment.reset(seed=42 + chain, options={"reset_xy": validation[int(reset_index), :2]})
            for command_index in range(commands_per_chain):
                native_start = environment.native_observation
                match_distance, selected = tree.query(
                    r21.standardize_query(native_start, bank), k=1, eps=0.0
                )
                selected = int(selected)
                target = np.asarray(bank["target_xy"][selected], np.float32)
                environment.set_goal(target)
                initial_xy = native_start[:2].copy()
                initial_distance = float(np.linalg.norm(initial_xy - target))
                best_distance = initial_distance
                minimum_uprightness = environment.torso_uprightness
                for step in range(command_steps):
                    native = environment.native_observation
                    observation = policy_observation(
                        native, target, command_steps - step, command_steps
                    )
                    residual, _ = model.predict(observation, deterministic=True)
                    action = compose_action(
                        frozen_action(actor, native, target, device), residual
                    )
                    _next, terminated, truncated, _info = environment.step_command(
                        action, target, command_steps - step - 1
                    )
                    executed_steps += 1
                    native = environment.native_observation
                    best_distance = min(best_distance, float(np.linalg.norm(native[:2] - target)))
                    minimum_uprightness = min(minimum_uprightness, environment.torso_uprightness)
                    expected_end = command_index == commands_per_chain - 1 and step == command_steps - 1
                    if (terminated or truncated) != expected_end:
                        raise RuntimeError("R27 audit ended outside the frozen R21 contract")
                native = environment.native_observation
                endpoint_error = float(np.linalg.norm(native[:2] - target))
                denominator = max(initial_distance, np.finfo(np.float32).eps)
                rows.append({
                    "chain": chain,
                    "command_index": command_index,
                    "selected_source_validation_index": int(bank["source_index"][selected]),
                    "selected_target_validation_index": int(bank["target_index"][selected]),
                    "source_match_standardized_distance": float(match_distance),
                    "recorded_command_distance_m": float(np.linalg.norm(bank["source_observation"][selected, :2] - target)),
                    "initial_distance_m": initial_distance,
                    "endpoint_error_m": endpoint_error,
                    "best_error_m": best_distance,
                    "displacement_m": float(np.linalg.norm(native[:2] - initial_xy)),
                    "best_progress_fraction": float((initial_distance - best_distance) / denominator),
                    "positive_progress": bool(best_distance < initial_distance),
                    "contact": bool(best_distance <= evaluator_radius),
                    "minimum_uprightness": minimum_uprightness,
                    "endpoint_uprightness": environment.torso_uprightness,
                    "endpoint_torso_height": environment.torso_height,
                    "inverted_during_command": bool(minimum_uprightness <= 0.0),
                    "inverted_at_endpoint": bool(environment.torso_uprightness <= 0.0),
                })
            print(f"R27 stage={summary['curriculum_stage_index'] + 1} chain={chain + 1}/{len(bank['reset_index'])}", flush=True)
    finally:
        environment.close()
    overall = base.aggregate(rows)
    inversion = base.chain_inversion_summary(rows)
    inversion_pass = inversion["chain_inversion_rate"] <= float(protocol["gate"]["maximum_chain_inversion_rate"])
    contact_pass = overall["contact_rate_at_evaluator_radius"] >= float(protocol["gate"]["minimum_contact_rate_at_evaluator_radius"])
    checks = {
        "checkpoint_matches_summary": True,
        "R21_bank_hash_matches": True,
        "all_R21_chains_evaluated": len(bank["reset_index"]) == bank_meta["chains"],
        "fixed_R21_contract_executed": executed_steps == len(rows) * command_steps,
        "frozen_CRL_base_matches_JAX": actor_error <= 2e-5,
        "task_reward_not_used": True,
        "native_panel_not_accessed": True,
    }
    payload = {
        "schema_version": 1,
        "protocol_id": protocol["protocol_id"],
        "claim_level": protocol["claim_level"],
        "scope": protocol.get(
            "audit_scope",
            "R27_executor_only_on_frozen_R21_bank_no_TF_SN_or_native_task_verdict",
        ),
        "curriculum_stage_index": summary["curriculum_stage_index"],
        "training_sequence_commands": summary["sequence_commands"],
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": summary["checkpoint_sha256"],
        "actual_cumulative_environment_steps": summary["actual_cumulative_environment_steps"],
        "R21_bank": str(args.r21_bank.resolve()),
        "R21_bank_sha256": sha256(args.r21_bank),
        "overall": overall,
        "chain_inversion": inversion,
        "gate": {
            "maximum_chain_inversion_rate": protocol["gate"]["maximum_chain_inversion_rate"],
            "minimum_contact_rate_at_evaluator_radius": protocol["gate"]["minimum_contact_rate_at_evaluator_radius"],
            "chain_inversion_pass": inversion_pass,
            "contact_pass": contact_pass,
            "executor_accepted_at_this_stage": bool(inversion_pass and contact_pass),
            "final_selection_requires_last_curriculum_stage": True,
        },
        "rows": rows,
        "checks": checks,
        "passed": all(checks.values()),
        "task_reward_used": False,
        "native_evaluation_panel_accessed": False,
    }
    atomic_json(args.output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--development-protocol", type=Path, required=True)
    parser.add_argument("--training-summary", type=Path, required=True)
    parser.add_argument("--training-bank", type=Path, required=True)
    parser.add_argument("--base-actor", type=Path, required=True)
    parser.add_argument("--r21-bank", type=Path, required=True)
    parser.add_argument("--r21-bank-meta", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
