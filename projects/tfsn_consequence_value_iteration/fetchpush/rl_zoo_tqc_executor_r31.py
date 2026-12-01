#!/usr/bin/env python3
"""Frozen R31 FetchPush executor pipeline with a relative catastrophe gate.

R31 reuses R30's hash-pinned bank and scripted-controller screen by reference.
It does not rerun either artifact.  The exact R30 executor recipe is trained as
a fresh candidate, and primary E remains null until the integer R31 gate binds.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from scripts.fetch.hidden_goal.runtime import robotics_source_audit

from . import rl_zoo_tqc_executor as base
from . import rl_zoo_tqc_executor_r30 as r30


HERE = Path(__file__).resolve().parent
PROTOCOL_PATH = HERE / "RL_ZOO_TQC_EXECUTOR_PROTOCOL_R31.json"
sha256 = base.sha256

# Preserve the shared implementations before installing R31 into the
# process-global screen machinery.
_BASE_ARTIFACT_PATHS = base.artifact_paths


def _overlay() -> dict:
    return base.load_json(PROTOCOL_PATH)


def protocol() -> dict:
    """Load the hash-pinned R30 recipe and apply only declared R31 overrides."""
    overlay = _overlay()
    base_protocol_path = base.resolve(overlay["recipe_base_protocol"])
    if sha256(base_protocol_path) != overlay["recipe_base_protocol_sha256"]:
        raise RuntimeError("R31 recipe-base protocol changed")
    value = base.load_json(base_protocol_path)

    value.update(
        {
            key: overlay[key]
            for key in (
                "schema_version",
                "protocol_id",
                "status",
                "method_reference",
                "method_reference_sha256",
                "claim_level",
                "recipe_base_protocol",
                "recipe_base_protocol_sha256",
                "implementation",
                "adopted_r30_reference_evidence",
                "artifacts",
                "candidate_budget_semantics",
                "tfsn_handoff",
                "comparison_budget_if_gate_passes",
                "oracle_inputs",
                "evaluation_goals_used_for_executor_training_or_screening",
                "hidden_task_reward_used_for_executor_training_or_screening",
            )
        }
    )
    value["declared_deviations"] = list(value["declared_deviations"]) + list(
        overlay["declared_deviations_from_r30"]
    )
    value["declared_deviations_from_r30"] = overlay[
        "declared_deviations_from_r30"
    ]
    value["executor_training"].update(overlay["executor_training_overrides"])
    value["chained_screen"].update(overlay["chained_screen_overrides"])

    implementation = value["implementation"]
    reference = base.resolve(value["method_reference"])
    recipe = base.resolve(
        value["modern_execution"]["frozen_execution_config"]
    )
    evidence = value["adopted_r30_reference_evidence"]
    gate = value["chained_screen"]["candidate_gate"]
    r31_root = base.resolve(value["artifacts"]["root"])
    r30_root = base.resolve(evidence["bank"]).parents[1]
    expected_forbidden = [
        "projects/tfsn_consequence_value_iteration/results/fetchpush/rl_zoo_tqc_her_hf_executor_r30/training/attempts",
        "projects/tfsn_consequence_value_iteration/results/fetchpush/rl_zoo_tqc_her_hf_executor_r30/training/candidate_model.zip",
        "projects/tfsn_consequence_value_iteration/results/fetchpush/rl_zoo_tqc_her_hf_executor_r30/training/candidate_executor.json",
        "projects/tfsn_consequence_value_iteration/results/fetchpush/rl_zoo_tqc_her_hf_executor_r30/candidate/screen.json",
        "projects/tfsn_consequence_value_iteration/results/fetchpush/rl_zoo_tqc_her_hf_executor_r30/candidate/gate.json",
    ]
    checks = {
        "protocol_id": value["protocol_id"]
        == "fetchpush_rl_zoo_tqc_her_hf_relative_gate_executor_r31",
        "reference_hash": sha256(reference) == value["method_reference_sha256"],
        "runner_hash": sha256(base.resolve(implementation["runner"]))
        == implementation["runner_sha256"],
        "training_implementation_hash": sha256(
            base.resolve(implementation["training_implementation"])
        )
        == implementation["training_implementation_sha256"],
        "shared_runner_hash": sha256(
            base.resolve(implementation["shared_runner"])
        )
        == implementation["shared_runner_sha256"],
        "screen_metric_helper_hash": sha256(
            base.resolve(implementation["screen_metric_helper"])
        )
        == implementation["screen_metric_helper_sha256"],
        "exact_r30_recipe_config_hash": sha256(recipe)
        == value["modern_execution"]["frozen_execution_config_sha256"]
        == "6b0ce692b38c289d2c5465573e9e46d074fb49ecf57d6ca2a64d60cf41870e04",
        "exact_r30_recipe_mapping": base.yaml.safe_load(recipe.read_text())[
            "FetchPush-v4"
        ]
        == r30._expected_execution_recipe(value),
        "training_seed_unconsumed_from_r30": int(
            value["executor_training"]["training_seed"]
        )
        == 20_050_001,
        "one_million_training_steps": int(
            value["executor_training"]["environment_steps"]
        )
        == 1_000_000,
        "r32_full_handoff": value["tfsn_handoff"]["method_revision"].endswith(
            "_r32"
        )
        and int(value["tfsn_handoff"]["preparation_commands"]) == 36_000
        and int(value["tfsn_handoff"]["preparation_environment_steps"])
        == 3_600_000
        and int(value["tfsn_handoff"]["task_time_gradient_updates"]) == 0,
        "primary_E_null_before_gate": value["candidate_budget_semantics"][
            "primary_E_before_candidate_gate"
        ]
        is None,
        "reference_counts": int(evidence["chains"]) == 256
        and int(evidence["first_command_success_count"]) == 256
        and int(evidence["second_command_success_count"]) == 244
        and int(evidence["catastrophic_chain_count"]) == 13,
        "original_gate_preserved_failed": evidence["original_gate_passed"]
        is False,
        "R30_evidence_protocol_is_recipe_base": evidence["r30_protocol"]
        == value["recipe_base_protocol"]
        and evidence["r30_protocol_sha256"]
        == value["recipe_base_protocol_sha256"],
        "exact_forbidden_R30_candidate_artifacts": evidence[
            "forbidden_r30_candidate_artifacts"
        ]
        == expected_forbidden,
        "distinct_R31_result_root": r31_root != r30_root
        and r31_root.name == "rl_zoo_tqc_her_hf_relative_gate_executor_r31"
        and r30_root.name == "rl_zoo_tqc_her_hf_executor_r30",
        "first_fraction": gate["minimum_first_command_goal_success_fraction"]
        == [4, 5]
        and int(gate["minimum_first_command_goal_success_count"]) == 205,
        "reference_fraction": gate["reference_catastrophic_fraction"]
        == [13, 256],
        "margin_fraction": gate["absolute_margin_fraction"] == [1, 20],
        "combined_fraction": gate["combined_catastrophe_threshold_fraction"]
        == [129, 1280],
        "integer_catastrophe_limit": gate["integer_test"]
        == "5 * catastrophic_chain_count <= 129"
        and int(gate["maximum_catastrophic_chain_count"]) == 25,
        "no_R31_candidate_evidence_seen": gate[
            "r31_candidate_policy_evidence_seen_when_frozen"
        ]
        is False
        and gate["prior_R28_learned_policy_evidence_existed"] is True
        and gate["prior_R28_evidence_used_to_choose_this_threshold"] is False,
        "screen_budget": int(
            value["chained_screen"]["environment_steps_per_controller"]
        )
        == 51_200,
        "candidate_unlatched": value["chained_screen"][
            "candidate_success_latched"
        ]
        is False,
        "no_efficiency_claim": value["comparison_budget_if_gate_passes"][
            "fetchpush_efficiency_claim_permitted"
        ]
        is False,
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R31 protocol invariants failed: {failed}")
    return value


def artifact_paths(value: dict | None = None) -> dict[str, Path]:
    value = protocol() if value is None else value
    paths = _BASE_ARTIFACT_PATHS(value)
    evidence = value["adopted_r30_reference_evidence"]
    paths["bank"] = base.resolve(evidence["bank"])
    paths["bank_manifest"] = base.resolve(evidence["bank_manifest"])
    paths["control_screen"] = base.resolve(evidence["positive_control_screen"])
    paths["control_gate"] = paths["root"] / value["artifacts"][
        "positive_control_gate"
    ]
    paths["storage_preflight_directory"] = paths["root"] / value["artifacts"][
        "storage_preflight_directory"
    ]
    return paths


def _install_r31() -> None:
    """Point shared/R30 implementation helpers at the R31 effective protocol."""
    base.PROTOCOL_PATH = PROTOCOL_PATH
    base.protocol = protocol
    base.artifact_paths = artifact_paths
    base.verify_screen_bank = verify_screen_bank

    r30.PROTOCOL_PATH = PROTOCOL_PATH
    r30.protocol = protocol
    r30._install_r30 = _install_r31
    r30.artifact_paths = artifact_paths
    r30.verify_screen_bank = verify_screen_bank
    r30.verify_positive_control_gate = verify_positive_control_reference
    r30.load_executor_record = load_executor_record
    r30.audit = audit


def _count_screen(screen: dict) -> dict[str, int]:
    rows = screen.get("rows")
    chain_rows = screen.get("chain_rows")
    if not isinstance(rows, list) or not isinstance(chain_rows, list):
        raise RuntimeError("R31 reference/screen lacks per-command chain evidence")
    if len(rows) != 512 or len(chain_rows) != 256:
        raise RuntimeError("R31 screen must contain 512 command and 256 chain rows")
    if screen.get("chains") != 256 or screen.get("commands_per_chain") != 2:
        raise RuntimeError("R31 screen top-level dimensions changed")

    commands_by_chain: dict[int, dict[int, dict]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise RuntimeError("R31 command row is not an object")
        chain = row.get("chain")
        command = row.get("command_index")
        if type(chain) is not int or type(command) is not int:
            raise RuntimeError("R31 command row identifiers must be integers")
        if chain not in range(256) or command not in (0, 1):
            raise RuntimeError("R31 command row identifier is out of range")
        for field in ("success", "lost_block", "stuck_against_gripper"):
            if type(row.get(field)) is not bool:
                raise RuntimeError(f"R31 command row {field} must be boolean")
        commands = commands_by_chain.setdefault(chain, {})
        if command in commands:
            raise RuntimeError("R31 screen contains a duplicate command row")
        commands[command] = row
    if set(commands_by_chain) != set(range(256)) or any(
        set(commands) != {0, 1} for commands in commands_by_chain.values()
    ):
        raise RuntimeError("R31 screen does not contain exactly two rows per chain")

    chain_by_id: dict[int, dict] = {}
    for row in chain_rows:
        if not isinstance(row, dict) or type(row.get("chain")) is not int:
            raise RuntimeError("R31 chain row identifier must be an integer")
        chain = row["chain"]
        if chain not in range(256) or chain in chain_by_id:
            raise RuntimeError("R31 chain rows are duplicate or out of range")
        for field in ("lost_block", "stuck_against_gripper", "catastrophic"):
            if type(row.get(field)) is not bool:
                raise RuntimeError(f"R31 chain row {field} must be boolean")
        expected_lost = any(
            command["lost_block"] for command in commands_by_chain[chain].values()
        )
        expected_stuck = any(
            command["stuck_against_gripper"]
            for command in commands_by_chain[chain].values()
        )
        if row["lost_block"] != expected_lost or row[
            "stuck_against_gripper"
        ] != expected_stuck:
            raise RuntimeError("R31 chain aggregate disagrees with command rows")
        if row["catastrophic"] != (row["lost_block"] or row["stuck_against_gripper"]):
            raise RuntimeError("R31 catastrophic flag is not lost-or-stuck")
        chain_by_id[chain] = row
    if set(chain_by_id) != set(range(256)):
        raise RuntimeError("R31 screen chain IDs are incomplete")

    counts = {
        "chains": len(chain_rows),
        "first_success": sum(
            bool(row["success"])
            for row in rows
            if int(row["command_index"]) == 0
        ),
        "second_success": sum(
            bool(row["success"])
            for row in rows
            if int(row["command_index"]) == 1
        ),
        "catastrophic": sum(bool(row["catastrophic"]) for row in chain_rows),
        "lost": sum(bool(row["lost_block"]) for row in chain_rows),
        "stuck": sum(
            bool(row["stuck_against_gripper"]) for row in chain_rows
        ),
    }
    expected_rates = {
        "first_command_goal_success_rate": counts["first_success"] / 256,
        "second_command_goal_success_rate": counts["second_success"] / 256,
        "catastrophic_chain_rate": counts["catastrophic"] / 256,
        "lost_block_chain_rate": counts["lost"] / 256,
        "stuck_against_gripper_chain_rate": counts["stuck"] / 256,
    }
    if any(screen.get(field) != rate for field, rate in expected_rates.items()):
        raise RuntimeError("R31 screen top-level rates disagree with row evidence")
    return counts


def _verify_r30_has_no_candidate(value: dict) -> dict[str, bool]:
    evidence = value["adopted_r30_reference_evidence"]
    checks = {
        f"absent_{index}": not base.resolve(path).exists()
        for index, path in enumerate(evidence["forbidden_r30_candidate_artifacts"])
    }
    checks["zero_training_steps_declared"] = int(
        evidence["r30_executor_training_steps"]
    ) == 0
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R30 unexpectedly contains candidate evidence: {failed}")
    return checks


def verify_screen_bank(value: dict | None = None) -> dict:
    """Verify the immutable R30 bank without pretending it is an R31 artifact."""
    value = protocol() if value is None else value
    paths = artifact_paths(value)
    evidence = value["adopted_r30_reference_evidence"]
    if not paths["bank"].is_file() or not paths["bank_manifest"].is_file():
        raise RuntimeError("R31 adopted R30 screen bank is missing")
    manifest = base.load_json(paths["bank_manifest"])
    checks = {
        "manifest_hash": sha256(paths["bank_manifest"])
        == evidence["bank_manifest_sha256"],
        "bank_hash": sha256(paths["bank"]) == evidence["bank_sha256"],
        "manifest_bank_hash": manifest.get("bank_sha256")
        == evidence["bank_sha256"],
        "r30_protocol": manifest.get("protocol_sha256")
        == evidence["r30_protocol_sha256"],
        "r30_protocol_id": manifest.get("protocol_id")
        == "fetchpush_rl_zoo_tqc_her_hf_executor_r30",
        "shape_contract": int(manifest.get("chains", -1)) == 256
        and int(manifest.get("commands_per_chain", -1)) == 2
        and int(manifest.get("command_duration_primitive_steps", -1)) == 100
        and int(manifest.get("environment_steps_per_controller", -1))
        == 51_200,
        "seed_contract": manifest.get("start_seed_range_inclusive")
        == [20_051_001, 20_051_256]
        and manifest.get("goal_seed_range_inclusive")
        == [20_052_001, 20_052_512],
        "no_evaluation_goals": manifest.get("evaluation_goal_bank_accessed")
        is False,
        "no_hidden_reward": manifest.get("hidden_task_reward_used") is False,
    }
    with np.load(paths["bank"], allow_pickle=False) as bank:
        checks["goal_shape"] = bank["command_goal"].shape == (256, 2, 3)
        checks["start_shape"] = len(bank["start_qpos"]) == 256
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R31 adopted R30 bank changed: {failed}")
    return manifest


def _reference_evidence(value: dict) -> tuple[dict, dict, dict[str, int]]:
    evidence = value["adopted_r30_reference_evidence"]
    screen_path = base.resolve(evidence["positive_control_screen"])
    gate_path = base.resolve(evidence["original_failed_gate"])
    if not screen_path.is_file() or not gate_path.is_file():
        raise RuntimeError("R31 adopted R30 positive-control evidence is missing")
    screen = base.load_json(screen_path)
    original_gate = base.load_json(gate_path)
    counts = _count_screen(screen)
    _verify_r30_has_no_candidate(value)
    checks = {
        "screen_hash": sha256(screen_path)
        == evidence["positive_control_screen_sha256"],
        "failed_gate_hash": sha256(gate_path)
        == evidence["original_failed_gate_sha256"],
        "screen_protocol": screen.get("protocol_id")
        == "fetchpush_rl_zoo_tqc_her_hf_executor_r30",
        "screen_protocol_hash": screen.get("protocol_sha256")
        == evidence["r30_protocol_sha256"],
        "failed_gate_protocol": original_gate.get("protocol_id")
        == "fetchpush_rl_zoo_tqc_her_hf_executor_r30",
        "failed_gate_protocol_hash": original_gate.get("protocol_sha256")
        == evidence["r30_protocol_sha256"],
        "original_gate_still_failed": original_gate.get("passed") is False
        and evidence["original_gate_passed"] is False,
        "gate_binds_exact_screen": original_gate.get("control_screen_sha256")
        == evidence["positive_control_screen_sha256"],
        "controller": screen.get("controller") == evidence["controller"],
        "same_bank": screen.get("screen_bank_sha256")
        == evidence["bank_sha256"]
        == original_gate.get("screen_bank_sha256"),
        "exact_screen_budget": int(screen.get("screen_environment_steps", -1))
        == int(evidence["screen_environment_steps"]),
        "exact_counts": counts
        == {
            "chains": 256,
            "first_success": 256,
            "second_success": 244,
            "catastrophic": 13,
            "lost": 13,
            "stuck": 0,
        },
        "no_evaluation_goals": screen.get("evaluation_goal_bank_accessed")
        is False,
        "no_hidden_reward": screen.get("hidden_task_reward_used") is False,
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R31 adopted R30 control evidence changed: {failed}")
    return screen, original_gate, counts


def adopt_positive_control_reference() -> dict:
    """Write a zero-step R31 adoption record for immutable R30 evidence."""
    _install_r31()
    value = protocol()
    paths = artifact_paths(value)
    verify_screen_bank(value)
    screen, original_gate, counts = _reference_evidence(value)
    if paths["attempts"].exists() or paths["checkpoint"].exists():
        raise RuntimeError("R31 reference must be adopted before candidate training")
    if (
        paths["executor"].exists()
        or paths["candidate_screen"].exists()
        or paths["candidate_gate"].exists()
    ):
        raise RuntimeError("R31 reference cannot follow candidate artifacts")
    gate = value["chained_screen"]["candidate_gate"]
    checks = {
        "r30_original_gate_preserved_failed": original_gate["passed"] is False,
        "r30_has_no_executor_candidate": all(
            _verify_r30_has_no_candidate(value).values()
        ),
        "reference_first_command_adequacy": 5 * counts["first_success"]
        >= 4 * counts["chains"],
        "reference_second_command_adequacy": 5 * counts["second_success"]
        >= 4 * counts["chains"],
        "reference_catastrophe_count": counts["catastrophic"] == 13,
        "exact_zero_adoption_environment_steps": int(
            value["adopted_r30_reference_evidence"][
                "adoption_environment_steps"
            ]
        )
        == 0,
        "candidate_threshold_arithmetic": (
            gate["combined_catastrophe_threshold_fraction"] == [129, 1280]
            and int(gate["maximum_catastrophic_chain_count"]) == 25
            and 5 * 25 <= 129
            and 5 * 26 > 129
        ),
        "R31_candidate_policy_evidence_unseen": gate[
            "r31_candidate_policy_evidence_seen_when_frozen"
        ]
        is False
        and gate["prior_R28_learned_policy_evidence_existed"] is True
        and gate["prior_R28_evidence_used_to_choose_this_threshold"] is False,
        "same_frozen_bank": screen["screen_bank_sha256"]
        == value["adopted_r30_reference_evidence"]["bank_sha256"],
        "no_evaluation_goals": screen["evaluation_goal_bank_accessed"] is False,
        "no_hidden_reward": screen["hidden_task_reward_used"] is False,
    }
    payload = {
        "schema_version": 1,
        "protocol_id": value["protocol_id"],
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "role": "same_bank_positive_control_reference_for_relative_gate",
        "passed": all(checks.values()),
        "passed_meaning": "reference_integrity_and_adequacy_not_R30_original_gate",
        "r30_original_gate_passed": False,
        "adoption_environment_steps": 0,
        "r30_control_screen": str(
            base.resolve(
                value["adopted_r30_reference_evidence"][
                    "positive_control_screen"
                ]
            ).resolve()
        ),
        "r30_control_screen_sha256": value["adopted_r30_reference_evidence"][
            "positive_control_screen_sha256"
        ],
        "r30_failed_gate": str(
            base.resolve(
                value["adopted_r30_reference_evidence"]["original_failed_gate"]
            ).resolve()
        ),
        "r30_failed_gate_sha256": value["adopted_r30_reference_evidence"][
            "original_failed_gate_sha256"
        ],
        "screen_bank_sha256": value["adopted_r30_reference_evidence"][
            "bank_sha256"
        ],
        "reference_counts": counts,
        "candidate_catastrophe_rule": gate,
        "checks": checks,
        "next_action": (
            "train_R31_candidate_without_changing_recipe_bank_or_gate"
            if all(checks.values())
            else "stop_without_R31_executor_training"
        ),
    }
    if paths["control_gate"].is_file():
        existing = base.load_json(paths["control_gate"])
        if existing != payload:
            raise RuntimeError("existing R31 reference adoption record changed")
    else:
        base.atomic_json(paths["control_gate"], payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def verify_positive_control_reference(value: dict | None = None) -> dict:
    _install_r31()
    value = protocol() if value is None else value
    paths = artifact_paths(value)
    if not paths["control_gate"].is_file():
        raise RuntimeError("run R31 zero-step reference adoption before training")
    adoption = base.load_json(paths["control_gate"])
    _reference_evidence(value)
    checks = {
        "protocol_id": adoption.get("protocol_id") == value["protocol_id"],
        "protocol_hash": adoption.get("protocol_sha256")
        == sha256(PROTOCOL_PATH),
        "reference_passed": adoption.get("passed") is True,
        "original_gate_not_relabelled": adoption.get(
            "r30_original_gate_passed"
        )
        is False,
        "zero_steps": adoption.get("adoption_environment_steps") == 0,
        "bank_hash": adoption.get("screen_bank_sha256")
        == value["adopted_r30_reference_evidence"]["bank_sha256"],
        "screen_hash": adoption.get("r30_control_screen_sha256")
        == value["adopted_r30_reference_evidence"][
            "positive_control_screen_sha256"
        ],
        "failed_gate_hash": adoption.get("r30_failed_gate_sha256")
        == value["adopted_r30_reference_evidence"][
            "original_failed_gate_sha256"
        ],
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R31 reference adoption changed: {failed}")
    return adoption


def audit() -> dict:
    """Static/software audit; does not reset or step an environment."""
    _install_r31()
    value = protocol()
    software = r30._software_audit(value)
    source = robotics_source_audit(require_commit=True)
    manifest = verify_screen_bank(value)
    _screen, original_gate, counts = _reference_evidence(value)
    checks = {
        "robotics_source": source["source_commit"]
        == value["environment_contract"]["gymnasium_robotics_commit"],
        "bank_manifest_hash": sha256(artifact_paths(value)["bank_manifest"])
        == value["adopted_r30_reference_evidence"]["bank_manifest_sha256"],
        "manifest_protocol_is_r30": manifest["protocol_sha256"]
        == value["adopted_r30_reference_evidence"]["r30_protocol_sha256"],
        "original_gate_failed": original_gate["passed"] is False,
        "R30_has_no_candidate": all(
            _verify_r30_has_no_candidate(value).values()
        ),
        "distinct_R31_result_root": artifact_paths(value)["root"]
        != base.resolve(value["adopted_r30_reference_evidence"]["bank"]).parents[
            1
        ],
        "reference_count": counts["catastrophic"] == 13,
        "no_environment_steps": True,
        "no_evaluation_goals": not bool(
            value["evaluation_goals_used_for_executor_training_or_screening"]
        ),
        "no_hidden_reward": not bool(
            value["hidden_task_reward_used_for_executor_training_or_screening"]
        ),
    }
    report = {
        "schema_version": 1,
        "protocol_id": value["protocol_id"],
        "protocol": str(PROTOCOL_PATH.resolve()),
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "method_reference": str(base.resolve(value["method_reference"])),
        "method_reference_sha256": value["method_reference_sha256"],
        "software": software,
        "robotics_source": source,
        "reference_counts": counts,
        "environment_steps": 0,
        "checks": checks,
        "passed": all(checks.values()),
        "primary_E_before_candidate_gate": None,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        raise RuntimeError("R31 static audit failed")
    return report


def prepare() -> dict:
    """Perform only static audit and zero-step adoption; no environment run."""
    audit()
    return adopt_positive_control_reference()


def _training_command(
    value: dict, *, log_folder: Path, device: str
) -> list[str]:
    return r30._training_command(value, log_folder=log_folder, device=device)


def train(device: str) -> dict:
    """Run the exact R30 training implementation under the R31 protocol."""
    _install_r31()
    value = protocol()
    paths = artifact_paths(value)
    # Recover the narrow post-training handoff if a prior process stopped
    # after the delegated implementation wrote its candidate but before R31
    # canonicalized the metadata.  This never changes policy weights or steps.
    if paths["executor"].is_file():
        record = _canonicalize_training_record(value)
    else:
        print(
            "R31 delegates the pinned trainer; any intermediate legacy R30 "
            "bookkeeping labels are suppressed and immediately canonicalized."
        )
        delegated_output = io.StringIO()
        with redirect_stdout(delegated_output):
            record = r30.train(device)
        record = _canonicalize_training_record(value, record=record)
    record = load_executor_record(value)
    print(json.dumps(record, indent=2, sort_keys=True))
    return record


def _canonicalize_training_record(
    value: dict, *, record: dict | None = None
) -> dict:
    """Replace inherited R30 bookkeeping labels with truthful R31 semantics."""
    paths = artifact_paths(value)
    record = (
        base.load_json(paths["executor"]) if record is None else dict(record)
    )
    expected_protocol_hash = sha256(PROTOCOL_PATH)
    metadata_path = Path(record["training_attempt_record"])
    if not metadata_path.is_file():
        raise RuntimeError("R31 candidate training-attempt record is missing")
    metadata = base.load_json(metadata_path)
    current_metadata_hash = sha256(metadata_path)
    recorded_metadata_hash = record.get("training_attempt_record_sha256")
    metadata_hash_valid = recorded_metadata_hash == current_metadata_hash
    if not metadata_hash_valid:
        reconstructed = dict(metadata)
        claimed_precanonicalization_hash = reconstructed.pop(
            "r31_precanonicalization_sha256", None
        )
        reconstructed["status"] = (
            "completed_candidate_checkpoint_awaiting_fixed_R30_gate"
        )
        reconstructed["binding_condition"] = "R30_candidate_gate_passed"
        reconstructed.pop("positive_control_semantics", None)
        reconstructed_bytes = (
            json.dumps(reconstructed, indent=2, sort_keys=True) + "\n"
        ).encode()
        reconstructed_hash = hashlib.sha256(reconstructed_bytes).hexdigest()
        metadata_hash_valid = (
            claimed_precanonicalization_hash
            == recorded_metadata_hash
            == reconstructed_hash
        )
    invariant_checks = {
        "protocol_id": record.get("protocol_id") == value["protocol_id"],
        "protocol_hash": record.get("protocol_sha256")
        == expected_protocol_hash,
        "metadata_protocol": metadata.get("protocol_id") == value["protocol_id"]
        and metadata.get("protocol_sha256") == expected_protocol_hash,
        "metadata_hash": metadata_hash_valid,
        "checkpoint": paths["checkpoint"].is_file()
        and record.get("checkpoint_sha256") == sha256(paths["checkpoint"]),
        "training_budget": record.get("candidate_training_environment_steps")
        == 1_000_000
        and record.get("final_checkpoint_training_environment_steps")
        == 1_000_000,
        "primary_E_unbound": record.get("primary_E_before_candidate_gate")
        is None,
        "not_primary_eligible": record.get("primary_budget_eligible") is False,
        "attempt_identity": metadata.get("attempt")
        == record.get("training_attempt"),
        "adoption_path": record.get(
            "positive_control_gate",
            record.get("positive_control_reference_adoption"),
        )
        == str(paths["control_gate"].resolve()),
        "adoption_hash": record.get(
            "positive_control_gate_sha256",
            record.get("positive_control_reference_adoption_sha256"),
        )
        == sha256(paths["control_gate"]),
    }
    failed = sorted(name for name, passed in invariant_checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R31 cannot canonicalize candidate record: {failed}")

    old_status = "completed_candidate_checkpoint_awaiting_fixed_R30_gate"
    new_status = "completed_candidate_checkpoint_awaiting_fixed_R31_gate"
    old_binding = "R30_candidate_gate_passed"
    new_binding = "R31_candidate_gate_passed"
    old_budget = "unbound_pending_fixed_R30_gate"
    new_budget = "unbound_pending_fixed_R31_gate"
    if metadata.get("status") not in (old_status, new_status):
        raise RuntimeError("R31 candidate attempt has an unexpected status")
    if metadata.get("binding_condition") not in (old_binding, new_binding):
        raise RuntimeError("R31 candidate attempt has an unexpected binding label")
    if record.get("candidate_budget_status") not in (old_budget, new_budget):
        raise RuntimeError("R31 candidate record has an unexpected budget label")
    if record.get("positive_control_passed", True) is not True:
        raise RuntimeError("R31 reference adoption was not accepted")

    if metadata.get("status") == old_status:
        metadata["r31_precanonicalization_sha256"] = current_metadata_hash
        metadata["status"] = new_status
        metadata["binding_condition"] = new_binding
        metadata["positive_control_semantics"] = (
            "R31_reference_adoption_passed;_R30_original_gate_remains_failed"
        )
        base.atomic_json(metadata_path, metadata)

    record["training_attempt_record_sha256"] = sha256(metadata_path)
    record["candidate_budget_status"] = new_budget
    record["binding_condition"] = new_binding
    record["positive_control_reference_adopted"] = True
    record["r30_original_positive_control_gate_passed"] = False
    record["positive_control_reference_adoption"] = record.pop(
        "positive_control_gate",
        record.get("positive_control_reference_adoption"),
    )
    record["positive_control_reference_adoption_sha256"] = record.pop(
        "positive_control_gate_sha256",
        record.get("positive_control_reference_adoption_sha256"),
    )
    record.pop("positive_control_passed", None)
    record.pop("all_r30_attempt_records", None)
    record["all_r31_attempt_records"] = base._attempt_metadata(paths)
    record["record_semantics_revision"] = "R31_canonical_candidate_v1"
    base.atomic_json(paths["executor"], record)
    return record


def load_executor_record(value: dict | None = None) -> dict:
    _install_r31()
    value = protocol() if value is None else value
    paths = artifact_paths(value)
    if not paths["executor"].is_file():
        raise RuntimeError("R31 candidate executor record is missing")
    record = base.load_json(paths["executor"])
    metadata_path = Path(record.get("training_attempt_record", ""))
    metadata = (
        base.load_json(metadata_path) if metadata_path.is_file() else None
    )
    policy = value["modern_execution"]["explicit_policy_contract"]
    checks = {
        "protocol_id": record.get("protocol_id") == value["protocol_id"],
        "protocol_hash": record.get("protocol_sha256") == sha256(PROTOCOL_PATH),
        "checkpoint_hash": paths["checkpoint"].is_file()
        and record.get("checkpoint_sha256") == sha256(paths["checkpoint"]),
        "candidate_training_budget": record.get(
            "candidate_training_environment_steps"
        )
        == 1_000_000,
        "final_training_budget": record.get(
            "final_checkpoint_training_environment_steps"
        )
        == 1_000_000,
        "primary_E_unbound": record.get("primary_E_before_candidate_gate")
        is None,
        "not_primary_eligible": record.get("primary_budget_eligible") is False,
        "candidate_status": record.get("candidate_budget_status")
        == "unbound_pending_fixed_R31_gate",
        "binding_condition": record.get("binding_condition")
        == "R31_candidate_gate_passed",
        "record_semantics": record.get("record_semantics_revision")
        == "R31_canonical_candidate_v1",
        "reference_adopted": record.get("positive_control_reference_adopted")
        is True,
        "original_R30_gate_failed": record.get(
            "r30_original_positive_control_gate_passed"
        )
        is False,
        "no_misleading_positive_control_passed_field": "positive_control_passed"
        not in record,
        "no_inherited_attempt_list": "all_r30_attempt_records" not in record,
        "eligible_checkpoint": record.get("eligible_checkpoint")
        == value["executor_training"]["eligible_checkpoint"],
        "inference_equivalent": bool(
            record.get("inference_loader_equivalence", {}).get("passed")
        ),
        "policy_contract": record.get("effective_policy_contract", {}).get(
            "observation_vector_dimension"
        )
        == 26
        and record.get("effective_policy_contract", {}).get("n_quantiles")
        == int(policy["n_quantiles"])
        and record.get("effective_policy_contract", {}).get(
            "share_features_extractor"
        )
        is bool(policy["share_features_extractor"]),
        "metadata_exists": metadata is not None,
        "metadata_hash": metadata is not None
        and record.get("training_attempt_record_sha256") == sha256(metadata_path),
        "metadata_status": metadata is not None
        and metadata.get("status")
        == "completed_candidate_checkpoint_awaiting_fixed_R31_gate",
        "metadata_binding": metadata is not None
        and metadata.get("binding_condition") == "R31_candidate_gate_passed",
        "same_bank": record.get("screen_bank_sha256")
        == value["adopted_r30_reference_evidence"]["bank_sha256"],
        "no_evaluation_goals": record.get("evaluation_goal_bank_accessed")
        is False,
        "no_hidden_reward": record.get("hidden_task_reward_used") is False,
    }
    if metadata is not None:
        attempt_checks = r30._attempt_integrity_checks(metadata, record, value)
        attempt_checks["attempt_candidate_status"] = metadata.get("status") == (
            "completed_candidate_checkpoint_awaiting_fixed_R31_gate"
        )
        checks.update(attempt_checks)
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R31 candidate executor record changed: {failed}")
    return record


TQCPushExecutor = r30.TQCPushExecutor
command_time_feature = r30.command_time_feature
audit_inference_equivalence = r30.audit_inference_equivalence


def executor_from_record(record: dict | None = None) -> TQCPushExecutor:
    return TQCPushExecutor(load_executor_record() if record is None else record)


def screen_candidate() -> dict:
    _install_r31()
    value = protocol()
    paths = artifact_paths(value)
    verify_positive_control_reference(value)
    record = load_executor_record(value)
    equivalence = audit_inference_equivalence(Path(record["checkpoint"]))
    report = base._screen_controller(
        controller_label="R31_published_recipe_TQC_HER_candidate",
        controller_factory=lambda: executor_from_record(record),
        output=paths["candidate_screen"],
        deterministic=True,
    )
    if "inference_loader_equivalence" not in report:
        report["inference_loader_equivalence"] = equivalence
        report["executor_checkpoint"] = record["checkpoint"]
        report["executor_checkpoint_sha256"] = record["checkpoint_sha256"]
        report["candidate_training_environment_steps"] = int(
            record["candidate_training_environment_steps"]
        )
        report["primary_E_before_candidate_gate"] = None
        report["command_time_feature"] = value["command_time_feature"]
        base.atomic_json(paths["candidate_screen"], report)
    elif report.get("command_time_feature") != value["command_time_feature"]:
        raise RuntimeError("existing R31 screen has a different command clock")
    print(json.dumps(base._screen_summary(report), indent=2, sort_keys=True))
    return report


def _candidate_gate_checks(
    *, counts: dict[str, int], screen: dict, record: dict, value: dict
) -> dict[str, bool]:
    paths = artifact_paths(value)
    evidence = value["adopted_r30_reference_evidence"]
    return {
        **_integer_threshold_checks(counts),
        "R31_screen_protocol": screen.get("protocol_id")
        == value["protocol_id"]
        and screen.get("protocol_sha256") == sha256(PROTOCOL_PATH),
        "R31_candidate_controller": screen.get("controller")
        == "R31_published_recipe_TQC_HER_candidate"
        and screen.get("actions_deterministic") is True,
        "two_unreset_100_step_commands": screen.get("commands_per_chain") == 2
        and screen.get("command_duration_primitive_steps") == 100
        and screen.get("reset_between_commands") is False,
        "same_frozen_R30_bank": screen.get("screen_bank_sha256")
        == evidence["bank_sha256"],
        "same_candidate_checkpoint": screen.get("executor_checkpoint_sha256")
        == record["checkpoint_sha256"],
        "exact_candidate_training_budget": int(
            record["candidate_training_environment_steps"]
        )
        == 1_000_000,
        "screen_binds_exact_candidate_training_budget": screen.get(
            "candidate_training_environment_steps"
        )
        == record["candidate_training_environment_steps"]
        == 1_000_000,
        "exact_final_checkpoint_training_budget": int(
            record["final_checkpoint_training_environment_steps"]
        )
        == 1_000_000,
        "primary_E_was_unbound": record["primary_E_before_candidate_gate"]
        is None,
        "screen_primary_E_was_unbound": screen.get(
            "primary_E_before_candidate_gate"
        )
        is None,
        "attempt_record_hash": record["training_attempt_record_sha256"]
        == sha256(Path(record["training_attempt_record"])),
        "exact_screen_budget": int(screen["screen_environment_steps"])
        == 51_200,
        "final_training_checkpoint_only": record["eligible_checkpoint"]
        == value["executor_training"]["eligible_checkpoint"],
        "inference_loader_equivalence": bool(
            screen["inference_loader_equivalence"]["passed"]
        )
        and screen["inference_loader_equivalence"].get("checkpoint_sha256")
        == record["checkpoint_sha256"],
        "native_modulo_clock": screen["command_time_feature"]
        == value["command_time_feature"],
        "reference_adoption_verified": bool(
            verify_positive_control_reference(value)["passed"]
        ),
        "original_R30_gate_still_failed": base.load_json(
            base.resolve(evidence["original_failed_gate"])
        )["passed"]
        is False,
        "no_evaluation_goals": not bool(screen["evaluation_goal_bank_accessed"]),
        "no_hidden_reward": not bool(screen["hidden_task_reward_used"]),
        "executor_record_exists": paths["executor"].is_file(),
    }


def _integer_threshold_checks(counts: dict[str, int]) -> dict[str, bool]:
    """Evaluate the three statistical rules without floating-point rounding."""
    chains = int(counts["chains"])
    if chains != 256:
        raise ValueError("R31 gate is frozen for exactly 256 chains")
    first = int(counts["first_success"])
    second = int(counts["second_success"])
    catastrophe = int(counts["catastrophic"])
    return {
        "first_command_at_least_four_fifths": 5 * first >= 4 * chains,
        "second_command_no_worse_than_first": second >= first,
        "catastrophe_at_most_reference_plus_one_twentieth": 5
        * catastrophe
        <= 129,
        "catastrophe_count_at_most_25": catastrophe <= 25,
    }


def _candidate_rates(counts: dict[str, int]) -> dict[str, float]:
    if int(counts["chains"]) != 256:
        raise ValueError("R31 candidate rates require exactly 256 chains")
    return {
        "first_command_goal_success_rate": int(counts["first_success"]) / 256,
        "second_command_goal_success_rate": int(counts["second_success"]) / 256,
        "catastrophic_chain_rate": int(counts["catastrophic"]) / 256,
        "lost_block_chain_rate": int(counts["lost"]) / 256,
        "stuck_against_gripper_chain_rate": int(counts["stuck"]) / 256,
    }


def gate_candidate() -> dict:
    _install_r31()
    value = protocol()
    paths = artifact_paths(value)
    verify_screen_bank(value)
    record = load_executor_record(value)
    if not paths["candidate_screen"].is_file():
        raise RuntimeError("run the R31 candidate chained screen first")
    screen = base.load_json(paths["candidate_screen"])
    counts = _count_screen(screen)
    checks = _candidate_gate_checks(
        counts=counts, screen=screen, record=record, value=value
    )
    passed = all(checks.values())
    bound_E = 1_000_000 if passed else None
    gate_config = value["chained_screen"]["candidate_gate"]
    payload = {
        "schema_version": 1,
        "protocol_id": value["protocol_id"],
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "executor_record": str(paths["executor"].resolve()),
        "executor_record_sha256": sha256(paths["executor"]),
        "candidate_checkpoint": record["checkpoint"],
        "candidate_checkpoint_sha256": record["checkpoint_sha256"],
        "candidate_training_environment_steps": int(
            record["candidate_training_environment_steps"]
        ),
        "primary_E_before_candidate_gate": None,
        "bound_executor_training_environment_steps_E": bound_E,
        "primary_budget_eligible": passed,
        "candidate_screen": str(paths["candidate_screen"].resolve()),
        "candidate_screen_sha256": sha256(paths["candidate_screen"]),
        "screen_bank_sha256": value["adopted_r30_reference_evidence"][
            "bank_sha256"
        ],
        "screen_environment_steps": int(screen["screen_environment_steps"]),
        "thresholds_frozen_before_executor_training": gate_config,
        "reference_catastrophic_chain_count": 13,
        "candidate_counts": counts,
        "candidate_rates": _candidate_rates(counts),
        "checks": checks,
        "passed": passed,
        "budget_treatment": (
            "bind_R31_as_primary_executor_E"
            if passed
            else "R31_training_is_development_log_not_primary_E"
        ),
        "next_action": (
            "bind_R31_and_rebuild_all_3600000_R32_TF_SN_preparation_steps"
            if passed
            else "stop_without_TF_SN_preparation_or_hidden_goal_evaluation"
        ),
        "primary_budget_if_passed": (
            {
                "executor_training_E": 1_000_000,
                "tfsn_preparation": 3_600_000,
                "task_time_updates": 0,
                "total": 4_600_000,
            }
            if passed
            else None
        ),
        "r22_and_r28_training_steps_are_development_not_primary_E": True,
        "r30_executor_training_steps": 0,
    }
    base.atomic_json(paths["candidate_gate"], payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def verify_candidate_gate(value: dict | None = None) -> dict:
    _install_r31()
    value = protocol() if value is None else value
    paths = artifact_paths(value)
    if not paths["candidate_gate"].is_file():
        raise RuntimeError("R31 candidate gate is missing")
    gate = base.load_json(paths["candidate_gate"])
    record = load_executor_record(value)
    if not paths["candidate_screen"].is_file():
        raise RuntimeError("R31 candidate screen is missing")
    screen = base.load_json(paths["candidate_screen"])
    counts = _count_screen(screen)
    recomputed_checks = _candidate_gate_checks(
        counts=counts, screen=screen, record=record, value=value
    )
    expected_passed = all(recomputed_checks.values())
    passed = bool(gate.get("passed"))
    expected_E = 1_000_000 if passed else None
    checks = {
        "protocol_id": gate.get("protocol_id") == value["protocol_id"],
        "protocol_hash": gate.get("protocol_sha256") == sha256(PROTOCOL_PATH),
        "executor_record_hash": paths["executor"].is_file()
        and gate.get("executor_record_sha256") == sha256(paths["executor"]),
        "candidate_screen_hash": paths["candidate_screen"].is_file()
        and gate.get("candidate_screen_sha256")
        == sha256(paths["candidate_screen"]),
        "stored_counts_match": gate.get("candidate_counts") == counts,
        "stored_rates_match": gate.get("candidate_rates")
        == _candidate_rates(counts),
        "stored_checks_match_recomputation": gate.get("checks")
        == recomputed_checks,
        "passed_matches_recomputation": passed == expected_passed,
        "checks_match_passed": passed == all(recomputed_checks.values()),
        "binding_matches_passed": gate.get(
            "bound_executor_training_environment_steps_E"
        )
        == expected_E,
        "eligibility_matches_passed": bool(gate.get("primary_budget_eligible"))
        == passed,
        "candidate_training_budget": gate.get(
            "candidate_training_environment_steps"
        )
        == 1_000_000,
        "primary_E_was_unbound": gate.get("primary_E_before_candidate_gate")
        is None,
        "full_frozen_threshold_config": gate.get(
            "thresholds_frozen_before_executor_training"
        )
        == value["chained_screen"]["candidate_gate"],
        "checkpoint_hash": gate.get("candidate_checkpoint_sha256")
        == record["checkpoint_sha256"],
        "bank_hash": gate.get("screen_bank_sha256")
        == value["adopted_r30_reference_evidence"]["bank_sha256"],
        "reference_count": gate.get("reference_catastrophic_chain_count")
        == 13,
    }
    failed = sorted(name for name, valid in checks.items() if not valid)
    if failed:
        raise RuntimeError(f"R31 candidate gate changed: {failed}")
    return gate


def status() -> dict:
    _install_r31()
    value = protocol()
    paths = artifact_paths(value)
    gate = verify_candidate_gate(value) if paths["candidate_gate"].is_file() else None
    report = {
        "protocol_id": value["protocol_id"],
        "r30_bank_verified": bool(verify_screen_bank(value)),
        "reference_adoption_exists": paths["control_gate"].is_file(),
        "reference_adoption_verified": (
            bool(verify_positive_control_reference(value)["passed"])
            if paths["control_gate"].is_file()
            else False
        ),
        "r30_original_positive_control_gate_passed": False,
        "training_attempts": len(base._attempt_metadata(paths)),
        "candidate_executor_record_exists": paths["executor"].is_file(),
        "candidate_screen_exists": paths["candidate_screen"].is_file(),
        "candidate_gate_exists": gate is not None,
        "candidate_passed": bool(gate["passed"]) if gate is not None else False,
        "primary_E": (
            gate["bound_executor_training_environment_steps_E"]
            if gate is not None and gate["passed"]
            else None
        ),
        "tfsn_handoff_revision": value["tfsn_handoff"]["method_revision"],
        "r22_and_r28_are_development_not_primary_E": True,
        "r30_executor_training_steps": 0,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=(
            "audit",
            "adopt-r30-reference",
            "prepare",
            "train",
            "screen-candidate",
            "gate-candidate",
            "status",
        ),
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    commands = {
        "audit": audit,
        "adopt-r30-reference": adopt_positive_control_reference,
        "prepare": prepare,
        "screen-candidate": screen_candidate,
        "gate-candidate": gate_candidate,
        "status": status,
    }
    if args.command == "train":
        train(args.device)
    else:
        commands[args.command]()


if __name__ == "__main__":
    main()
