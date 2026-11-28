#!/usr/bin/env python3
"""Fail-fast provenance and one-change audit for R25."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..outcome_executor_r24.core import atomic_json, sha256


def without(mapping: dict, *keys: str) -> dict:
    return {key: value for key, value in mapping.items() if key not in keys}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--sigma-freeze", type=Path, required=True)
    parser.add_argument("--training-bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    protocol = json.loads(args.protocol.read_text())
    parent_path = Path(protocol["parent_r24_protocol"])
    parent = json.loads(parent_path.read_text())
    sigma = json.loads(args.sigma_freeze.read_text())
    summary_path = Path(protocol["parent_r24_500k_training_summary"])
    audit_path = Path(protocol["parent_r24_500k_audit"])
    summary = json.loads(summary_path.read_text())
    audit = json.loads(audit_path.read_text())
    shaping = protocol["potential_based_shaping"]
    gamma = float(protocol["sac_configuration"]["gamma"])

    unchanged_training = without(
        protocol["training"], "algorithm", "primitive_shaping_reward"
    ) == without(parent["training"], "algorithm", "primitive_shaping_reward")
    unchanged_sac = without(protocol["sac_configuration"], "source") == without(
        parent["sac_configuration"], "source"
    )
    checks = {
        "parent_R24_protocol_hash_matches": sha256(parent_path)
        == protocol["parent_r24_protocol_sha256"],
        "parent_R24_training_summary_hash_matches": sha256(summary_path)
        == protocol["parent_r24_500k_training_summary_sha256"],
        "parent_R24_audit_hash_matches": sha256(audit_path)
        == protocol["parent_r24_500k_audit_sha256"],
        "R24_failure_is_frozen_before_R25": (
            summary["actual_checkpoint_environment_steps"]
            == protocol["parent_r24_failure_record"]["actual_environment_steps"]
            and audit["chain_inversion"]["chain_inversion_rate"]
            == protocol["parent_r24_failure_record"]["chain_inversion_rate"]
            and audit["overall"]["contact_rate_at_evaluator_radius"]
            == protocol["parent_r24_failure_record"][
                "contact_rate_at_evaluator_radius"
            ]
        ),
        "sigma_is_exact_frozen_R24_v3_record": (
            sha256(args.sigma_freeze)
            == protocol["frozen_inputs"]["sigma_record_sha256"]
            and args.sigma_freeze.resolve()
            == Path(protocol["frozen_inputs"]["sigma_record"]).resolve()
            and sigma["passed"] is True
        ),
        "training_bank_is_exact_frozen_R24_bank": (
            sha256(args.training_bank)
            == protocol["frozen_inputs"]["training_reach_bank_sha256"]
            and args.training_bank.resolve()
            == Path(protocol["frozen_inputs"]["training_reach_bank"]).resolve()
        ),
        "R24_training_contract_unchanged_except_reward": unchanged_training,
        "R24_outcome_and_hindsight_contract_unchanged": protocol["outcome"]
        == parent["outcome"],
        "R24_target_bank_contract_unchanged": protocol["target_bank"]
        == parent["target_bank"],
        "R24_SAC_configuration_unchanged": unchanged_sac,
        "R24_checkpoint_schedule_unchanged": protocol["checkpoints"]
        == parent["checkpoints"],
        "R21_gate_unchanged": protocol["gate"] == parent["gate"],
        "shaping_discount_is_SAC_discount": float(shaping["discount"]) == gamma,
        "terminal_successor_potential_is_absorbing_zero": float(
            shaping["terminal_successor_potential"]
        )
        == 0.0,
        "base_terminal_outcome_is_unchanged": shaping[
            "base_terminal_outcome_unchanged"
        ]
        is True,
        "no_shaping_multiplier": shaping["scale_multiplier"] is None,
        "no_reward_clipping": shaping["reward_clipping"] is None,
        "R25_starts_from_scratch": protocol["training"]["initialization"]
        == "from_scratch",
        "task_reward_absent": protocol["task_reward_used"] is False,
        "native_panel_unopened": protocol["native_evaluation_panel_accessed"]
        is False,
        "no_oracle_inputs": protocol["oracle_inputs"] == [],
    }
    with np.load(args.training_bank, allow_pickle=False) as bank:
        checks.update(
            {
                "native_observation_is_29D": bank["source_observation"].shape[1]
                == 29,
                "goal_space_is_XY": bank["target_xy"].shape[1] == 2,
                "reach_rows_align": len(bank["source_observation"])
                == len(bank["target_xy"]),
                "reach_bank_is_finite": np.isfinite(
                    bank["source_observation"]
                ).all()
                and np.isfinite(bank["target_xy"]).all(),
            }
        )
    checks = {key: bool(value) for key, value in checks.items()}
    if not all(checks.values()):
        raise RuntimeError(f"R25 preflight failed: {checks}")
    payload = {
        "schema_version": 1,
        "protocol_id": protocol["protocol_id"],
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256(args.protocol),
        "parent_R24_protocol": str(parent_path.resolve()),
        "parent_R24_protocol_sha256": sha256(parent_path),
        "sigma_freeze": str(args.sigma_freeze.resolve()),
        "sigma_freeze_sha256": sha256(args.sigma_freeze),
        "training_bank": str(args.training_bank.resolve()),
        "training_bank_sha256": sha256(args.training_bank),
        "checks": checks,
        "passed": True,
    }
    atomic_json(args.output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
