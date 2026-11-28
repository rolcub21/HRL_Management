#!/usr/bin/env python3
"""Preflight the isolated tau=50 counterfactual executor audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .. import audit_executor as base
from ..audit_executor_adaptive_reach import load_audit_protocol


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--development-protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    development = base.load_protocol(args.development_protocol)
    load_audit_protocol(args.protocol, development)
    comparison = protocol["counterfactual_contract_comparison"]
    timing = protocol["physical_time_provenance"]
    contract = protocol["audit_contract"]
    parent_protocol = Path(comparison["parent_tau100_audit_protocol"])
    checks = {
        "parent_tau100_protocol_hash_matches": base.sha256(parent_protocol)
        == comparison["parent_tau100_audit_protocol_sha256"],
        "parent_tau100_report_hash_matches": base.sha256(
            Path(comparison["parent_tau100_audit_report"])
        )
        == comparison["parent_tau100_audit_report_sha256"],
        "ant_source_hash_matches": base.sha256(Path(timing["ogbench_ant_source"]))
        == timing["ogbench_ant_source_sha256"],
        "ant_XML_hash_matches": base.sha256(Path(timing["ogbench_ant_xml"]))
        == timing["ogbench_ant_xml_sha256"],
        "control_timestep_is_physics_times_frame_skip": timing[
            "derived_control_timestep_seconds"
        ]
        == timing["mujoco_physics_timestep_seconds"] * timing["frame_skip"],
        "declared_control_timestep_matches_provenance": contract[
            "control_timestep_seconds"
        ]
        == timing["derived_control_timestep_seconds"],
        "command_duration_is_five_seconds": contract["command_duration_seconds"]
        == contract["command_duration_primitive_steps"]
        * contract["control_timestep_seconds"],
        "total_physical_horizon_is_unchanged": contract[
            "command_duration_primitive_steps"
        ]
        * contract["commands_per_chain"]
        == comparison["unchanged_total_physical_episode_primitive_steps"],
        "audit_is_quarantined_from_method_revision": comparison["status"]
        == "audit_only_not_a_method_revision",
        "no_automatic_tradeoff_was_invented": "automatic_adoption_threshold"
        not in comparison,
        "no_metric_distance_cutoff": contract["distance_cutoffs_m"] == []
        and contract["fixed_metric_distance_band"] is None,
        "task_reward_absent": protocol["task_reward_used"] is False,
        "native_panel_unopened": protocol["native_evaluation_panel_accessed"]
        is False,
        "no_oracle_inputs": protocol["oracle_inputs"] == [],
    }
    checks = {key: bool(value) for key, value in checks.items()}
    if not all(checks.values()):
        raise RuntimeError(f"R26 tau50 preflight failed: {checks}")
    payload = {
        "schema_version": 1,
        "protocol_id": protocol["protocol_id"],
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": base.sha256(args.protocol),
        "checks": checks,
        "passed": True,
    }
    base.atomic_json(args.output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
