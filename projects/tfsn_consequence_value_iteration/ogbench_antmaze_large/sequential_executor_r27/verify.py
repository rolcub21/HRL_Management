#!/usr/bin/env python3
"""Fail-closed preflight for the frozen R27 sequential executor."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..outcome_executor_r24.core import atomic_json
from .core import FrozenCRLActor, actual_stage_targets, sha256


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--development-protocol", type=Path, required=True)
    parser.add_argument("--audit-protocol", type=Path, required=True)
    parser.add_argument("--executor-record", type=Path, required=True)
    parser.add_argument("--sigma-freeze", type=Path, required=True)
    parser.add_argument("--training-bank", type=Path, required=True)
    parser.add_argument("--r21-bank", type=Path, required=True)
    parser.add_argument("--base-actor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    protocol = json.loads(args.protocol.read_text())
    record = json.loads(args.executor_record.read_text())
    actor = FrozenCRLActor(args.base_actor)
    actor_error = actor.verify_reference()
    checks = {
        "development_protocol_hash_matches": sha256(args.development_protocol)
        == protocol["parent_development_protocol_sha256"],
        "R21_protocol_hash_matches": sha256(args.audit_protocol)
        == protocol["parent_audit_protocol_sha256"],
        "source_record_hash_matches": sha256(args.executor_record)
        == protocol["source_executor"]["record_sha256"],
        "source_checkpoint_hash_matches": record["checkpoint_sha256"]
        == protocol["source_executor"]["checkpoint_sha256"],
        "sigma_hash_matches": sha256(args.sigma_freeze)
        == protocol["landing_scale"]["record_sha256"],
        "training_bank_hash_matches": sha256(args.training_bank)
        == protocol["feasible_goal_bank"]["recorded_transition_bank_sha256"],
        "R21_bank_hash_matches": sha256(args.r21_bank)
        == protocol["gate"]["R21_bank_sha256"],
        "Torch_base_matches_JAX_reference": actor_error <= 2e-5,
        "base_policy_is_frozen": all(not value.requires_grad for value in actor.parameters()),
        "sequence_lengths_match_declaration": protocol["curriculum"]["sequence_lengths_commands"]
        == [2, 4, 8, 10, 20],
        "primitive_discount_is_frozen": float(protocol["objective"]["primitive_discount"])
        == 0.998,
        "no_goal_distance_cutoff": protocol["feasible_goal_bank"]["distance_cutoff"] is None,
        "no_candidate_cap": protocol["feasible_goal_bank"]["candidate_cap"] is None,
        "maze_geometry_absent": not protocol["feasible_goal_bank"]["maze_geometry_used"],
        "task_reward_absent": not protocol["task_reward_used"],
        "native_panel_unopened": not protocol["native_evaluation_panel_accessed"],
        "no_oracle_inputs": not protocol["oracle_inputs"],
    }
    payload = {
        "schema_version": 1,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256(args.protocol),
        "base_actor": str(args.base_actor.resolve()),
        "base_actor_sha256": sha256(args.base_actor),
        "base_actor_max_abs_reference_error": actor_error,
        "actual_cumulative_environment_steps": actual_stage_targets(protocol),
        "checks": checks,
        "passed": all(checks.values()),
    }
    atomic_json(args.output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["passed"]:
        raise RuntimeError(f"R27 preflight failed: {checks}")


if __name__ == "__main__":
    main()
