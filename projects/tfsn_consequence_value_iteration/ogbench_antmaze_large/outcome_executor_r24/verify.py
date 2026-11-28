#!/usr/bin/env python3
"""Fail-fast contract audit for the R24 outcome-aligned executor."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .core import atomic_json, sha256


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--sigma-freeze", type=Path, required=True)
    parser.add_argument("--training-bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    sigma = json.loads(args.sigma_freeze.read_text())
    if sigma["protocol_id"] != protocol["protocol_id"] or not sigma["passed"]:
        raise RuntimeError("R24 sigma freeze failed provenance")
    parent = Path(protocol["parent_development_protocol"])
    audit_parent = Path(protocol["parent_audit_protocol"])
    calibration_protocol = Path(protocol["sigma_calibration"]["protocol"])
    calibration = json.loads(calibration_protocol.read_text())
    frozen_estimator = calibration["within_mode_estimator"]
    checks = {
        "parent_development_protocol_hash_matches": sha256(parent)
        == protocol["parent_development_protocol_sha256"],
        "parent_R21_audit_protocol_hash_matches": sha256(audit_parent)
        == protocol["parent_audit_protocol_sha256"],
        "sigma_freeze_hashes_protocol": sigma["protocol_sha256"]
        == sha256(args.protocol),
        "sigma_is_direct_reference_executor_landing_mode_measurement": sigma[
            "estimator"
        ]
        == "direct_held_out_nearest_zero_landing_component_within_mode_radial_scale_ensemble_mean",
        "sigma_calibration_protocol_hash_matches": sigma[
            "calibration_protocol_sha256"
        ]
        == sha256(calibration_protocol),
        "sigma_reference_executor_is_frozen": sigma[
            "source_executor_checkpoint_sha256"
        ]
        == protocol["sigma_calibration"]["reference_executor_checkpoint_sha256"],
        "sigma_uses_frozen_TF_SN_mixture_settings": protocol[
            "sigma_calibration"
        ]["mixture_settings"]
        == "exactly_the_frozen_TF_SN_consequence_ensemble_and_mixture_fitting_settings",
        "landing_component_has_no_separation_threshold": sigma["mixture"][
            "no_clear_component_rule"
        ]
        == frozen_estimator["no_clear_component_rule"],
        "landing_component_tie_rule_is_frozen": sigma["mixture"][
            "exact_tie_rule"
        ]
        == frozen_estimator["exact_tie_rule"],
        "landing_component_selection_rule_is_frozen": sigma["mixture"][
            "component_selection"
        ]
        == frozen_estimator["landing_component"],
        "v2_sigma_is_not_used": Path(protocol["outcome"]["sigma_record"]).resolve()
        == args.sigma_freeze.resolve(),
        "task_reward_absent": protocol["task_reward_used"] is False,
        "native_panel_unopened": protocol["native_evaluation_panel_accessed"] is False,
        "no_oracle_inputs": protocol["oracle_inputs"] == [],
        "only_terminal_binary_outcome": protocol["training"][
            "primitive_shaping_reward"
        ]
        is None,
        "last_command_is_censored": protocol["outcome"][
            "last_command_of_physical_episode"
        ].startswith("censored"),
        "time_to_go_is_observed": protocol["training"]["policy_observation"].endswith(
            "normalized_command_time_remaining"
        ),
        "target_selection_has_no_cutoff": protocol["target_bank"]["distance_cutoff"]
        is None,
        "target_selection_has_no_cap": protocol["target_bank"]["candidate_cap"]
        is None,
        "target_bank_starts_empty": protocol["target_bank"]["initial_pairs"]
        == "none",
        "unsupported_state_uses_own_reach_bootstrap": protocol["target_bank"][
            "initialization"
        ].startswith("a_worker_with_no_positive_mass_self_reach_target_uses_random_actions"),
    }
    with np.load(args.training_bank, allow_pickle=False) as bank:
        checks.update(
            {
                "native_observation_is_29D": bank["source_observation"].shape[1]
                == 29,
                "goal_space_is_XY": bank["target_xy"].shape[1] == 2,
                "reach_rows_align": len(bank["source_observation"])
                == len(bank["target_xy"]),
                "reach_bank_is_finite": np.isfinite(bank["source_observation"]).all()
                and np.isfinite(bank["target_xy"]).all(),
            }
        )
    # NumPy reductions return np.bool_, which the standard JSON encoder does
    # not serialize.  Conformance reports contain only native JSON booleans.
    checks = {key: bool(value) for key, value in checks.items()}
    if not all(checks.values()):
        raise RuntimeError(f"R24 preflight failed: {checks}")
    payload = {
        "schema_version": 1,
        "protocol_id": protocol["protocol_id"],
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256(args.protocol),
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
