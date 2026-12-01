#!/usr/bin/env python3
"""Verify the immutable executor freeze and R23 preparation contract."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.contract import (
    load_preparation_contract,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve(value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def require_hash(record: dict, path_key: str, hash_key: str) -> Path:
    path = resolve(record[path_key])
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = sha256(path)
    if actual != record[hash_key]:
        raise RuntimeError(
            f"{path_key} changed: expected {record[hash_key]}, found {actual}"
        )
    return path


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def audit(args: argparse.Namespace) -> dict:
    protocol = load_preparation_contract(
        args.protocol, args.preparation_seed
    )
    freeze = json.loads(args.executor_freeze.read_text())

    protocol_hashes = [
        ("method_reference", "method_reference_sha256"),
        ("settings_inventory", "settings_inventory_sha256"),
        ("parent_development_protocol", "parent_development_protocol_sha256"),
        ("executor_freeze", "executor_freeze_sha256"),
    ]
    resolved = {
        path_key: str(require_hash(protocol, path_key, hash_key))
        for path_key, hash_key in protocol_hashes
    }
    diagnostic = protocol.get("diagnostic_basis")
    if diagnostic is not None:
        for path_key, hash_key in (
            ("protocol", "protocol_sha256"),
            ("report", "report_sha256"),
        ):
            resolved[f"diagnostic_basis.{path_key}"] = str(
                require_hash(diagnostic, path_key, hash_key)
            )
    if resolve(protocol["executor_freeze"]) != args.executor_freeze.resolve():
        raise RuntimeError("preparation protocol points to another executor freeze")

    freeze_hashes = [
        ("development_protocol", "development_protocol_sha256"),
        ("executor_record", "executor_record_sha256"),
        ("checkpoint", "checkpoint_sha256"),
    ]
    for path_key, hash_key in freeze_hashes:
        resolved[f"freeze.{path_key}"] = str(
            require_hash(freeze, path_key, hash_key)
        )
    official = freeze["official_executor_audit"]
    for path_key, hash_key in (
        ("protocol", "protocol_sha256"),
        ("report", "report_sha256"),
    ):
        resolved[f"official_executor_audit.{path_key}"] = str(
            require_hash(official, path_key, hash_key)
        )
    rejected = freeze["rejected_literal_e549_transfer"]
    resolved["r22.protocol"] = str(
        require_hash(rejected, "protocol", "protocol_sha256")
    )
    for label in ("audit_1m", "audit_2m", "audit_5m"):
        resolved[f"r22.{label}"] = str(
            require_hash(rejected[label], "report", "report_sha256")
        )
    resolved["r22.diagnosis"] = str(
        require_hash(rejected, "diagnosis", "diagnosis_sha256")
    )

    official_report = json.loads(resolve(official["report"]).read_text())
    official_metrics_match = bool(
        official_report["overall"]["contact_rate_at_evaluator_radius"]
        == official["contact_rate_at_evaluator_radius"]
        and official_report["chain_inversion"]["chain_inversion_rate"]
        == official["chain_inversion_rate"]
        and official_report["chain_inversion"][
            "inverted_chains_recovered_by_chain_end"
        ]
        == official["inverted_chains_recovered_by_chain_end"]
    )
    r22_diagnosis = json.loads(resolve(rejected["diagnosis"]).read_text())
    diagnosis_matches = bool(
        r22_diagnosis["verdict"] == rejected["diagnosis_verdict"]
    )

    budget = protocol["preparation_budget"]
    allocation = sum(
        int(budget[name]["commands"])
        for name in ("bootstrap", "aligned_acquisition", "aligned_return")
    )
    allocation_matches = bool(
        allocation == int(budget["commands"]) == 36_000
        and int(budget["bootstrap"]["tasks"])
        * int(budget["bootstrap"]["commands_per_task"])
        == int(budget["bootstrap"]["commands"])
        and int(budget["aligned_acquisition"]["tasks"])
        * int(budget["aligned_acquisition"]["commands_per_task"])
        == int(budget["aligned_acquisition"]["commands"])
        and int(budget["aligned_return"]["tasks"])
        * int(budget["aligned_return"]["commands_per_task"])
        == int(budget["aligned_return"]["commands"])
    )
    benchmark = protocol["benchmark"]
    horizon_matches = bool(
        int(benchmark["primitive_episode_steps"])
        // int(benchmark["command_duration_primitive_steps"])
        == int(benchmark["commands_per_physical_episode"])
        and int(benchmark["primitive_episode_steps"])
        % int(benchmark["command_duration_primitive_steps"])
        == 0
    )
    checks = {
        "all_pinned_files_exist_and_match_hashes": True,
        "official_audit_metrics_match_freeze": official_metrics_match,
        "r22_diagnosis_matches_freeze": diagnosis_matches,
        "selected_checkpoint_matches_protocol": freeze["checkpoint_sha256"]
        == protocol["executor_checkpoint_sha256"],
        "preparation_allocation_is_exactly_36000": allocation_matches,
        "planning_horizon_is_T_divided_by_tau": horizon_matches,
        "bootstrap_runtime_is_not_final_evidence": not protocol[
            "new_domain_bootstrap_dependency"
        ]["provisional_runtime_counts_as_final_evidence"],
        "cross_domain_runtime_reuse_is_forbidden": not protocol[
            "new_domain_bootstrap_dependency"
        ]["cross_domain_runtime_reuse"],
        "wall_geometry_is_diagnostic_only": protocol[
            "bridge_wall_crossing_audit"
        ]["role"]
        == "diagnostic_only"
        and not protocol["bridge_wall_crossing_audit"][
            "geometry_visible_to_planner_or_training"
        ],
        "native_panel_remains_sealed": not protocol[
            "native_evaluation_panel_accessed"
        ],
        "task_reward_is_unused": not protocol["task_reward_used"]
        and not protocol["environment_reward_consumed"],
        "executor_gate_failure_is_declared": any(
            item.get("name") == "executor_inversion_gate_not_met"
            for item in protocol["declared_deviations"]
        ),
        "routing_alignment_revision_is_pinned_when_declared": (
            diagnostic is None
            or (
                protocol.get("alignment_controller", {}).get("revision")
                == (
                    "provisional_bootstrap_R40_stochastic_first_arrival_"
                    "explicit_unsupported_zero"
                )
                and diagnostic.get(
                    "confirmed_first_inversion_during_or_immediately_after_crossing"
                ) == "13_of_14"
            )
        ),
    }
    report = {
        "schema_version": 1,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256(args.protocol),
        "executor_freeze": str(args.executor_freeze.resolve()),
        "executor_freeze_sha256": sha256(args.executor_freeze),
        "method_revision": protocol["method_revision"],
        "preparation_seed": int(args.preparation_seed),
        "claim_level": protocol["claim_level"],
        "declared_deviations": protocol["declared_deviations"],
        "oracle_inputs": protocol["oracle_inputs"],
        "selected_executor": freeze["selected_executor"],
        "selected_checkpoint_sha256": freeze["checkpoint_sha256"],
        "official_contact_rate": official["contact_rate_at_evaluator_radius"],
        "official_chain_inversion_rate": official["chain_inversion_rate"],
        "resolved_pinned_files": resolved,
        "checks": checks,
        "native_evaluation_panel_accessed": False,
        "task_reward_used": False,
        "passed": all(checks.values()),
    }
    atomic_json(args.output, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        raise RuntimeError(f"R23 preparation protocol audit failed: {checks}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--protocol", type=Path, default=HERE / "PREPARATION_PROTOCOL.json"
    )
    parser.add_argument(
        "--executor-freeze", type=Path, default=HERE / "EXECUTOR_FREEZE.json"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preparation-seed", type=int, default=0)
    audit(parser.parse_args())


if __name__ == "__main__":
    main()
