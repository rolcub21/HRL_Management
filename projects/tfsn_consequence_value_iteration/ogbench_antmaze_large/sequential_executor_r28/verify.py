#!/usr/bin/env python3
"""Fail-closed preflight for the frozen R28 correction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..outcome_executor_r24.core import atomic_json, sha256
from ..sequential_executor_r27.core import FrozenCRLActor, actual_stage_targets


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
    parser.add_argument("--r27-protocol", type=Path, required=True)
    parser.add_argument("--r27-training-summary", type=Path, required=True)
    parser.add_argument("--r27-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    protocol = json.loads(args.protocol.read_text())
    record = json.loads(args.executor_record.read_text())
    actor = FrozenCRLActor(args.base_actor)
    actor_error = actor.verify_reference()
    failed = protocol["failed_parent"]
    goal_bank = protocol["feasible_goal_bank"]
    learner = protocol["learner"]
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
        == goal_bank["recorded_transition_bank_sha256"],
        "R21_bank_hash_matches": sha256(args.r21_bank)
        == protocol["gate"]["R21_bank_sha256"],
        "failed_R27_protocol_is_pinned": sha256(args.r27_protocol)
        == failed["protocol_sha256"],
        "failed_R27_training_is_pinned": sha256(args.r27_training_summary)
        == failed["stage1_training_summary_sha256"],
        "failed_R27_audit_is_pinned": sha256(args.r27_audit)
        == failed["stage1_audit_sha256"],
        "Torch_base_matches_JAX_reference": actor_error <= 2e-5,
        "base_policy_is_frozen": all(
            not value.requires_grad for value in actor.parameters()
        ),
        "residual_range_is_exact_action_difference_range": learner[
            "residual_action_range"
        ] == [-2.0, 2.0],
        "hindsight_action_is_goal_relative": goal_bank["hindsight_action"]
        == "executed_action_minus_frozen_CRL_base_action_for_the_relabeled_goal",
        "hindsight_reconstruction_is_asserted": goal_bank[
            "hindsight_action_reconstruction"
        ] == "asserted_exact_for_every_replay_transition",
        "sequence_lengths_match_declaration": protocol["curriculum"][
            "sequence_lengths_commands"
        ] == [2, 4, 8, 10, 20],
        "primitive_discount_is_frozen": float(
            protocol["objective"]["primitive_discount"]
        ) == 0.998,
        "no_goal_distance_cutoff": goal_bank["distance_cutoff"] is None,
        "no_candidate_cap": goal_bank["candidate_cap"] is None,
        "maze_geometry_absent": not goal_bank["maze_geometry_used"],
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
        raise RuntimeError(f"R28 preflight failed: {checks}")


if __name__ == "__main__":
    main()
