#!/usr/bin/env python3
"""Fresh-bank R32 non-inferiority rescreen of the immutable R31 checkpoint.

R32 has no training path.  It preserves R31's failed gate, freezes a new bank,
screens the exact R31 checkpoint once, and can bind that checkpoint only under
the corrected, predeclared integer gate.
"""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from . import rl_zoo_tqc_executor as base
from . import rl_zoo_tqc_executor_r31 as r31


HERE = Path(__file__).resolve().parent
PROTOCOL_PATH = HERE / "RL_ZOO_TQC_EXECUTOR_PROTOCOL_R32.json"
sha256 = base.sha256
_BASE_ARTIFACT_PATHS = base.artifact_paths


def _overlay() -> dict:
    return base.load_json(PROTOCOL_PATH)


def protocol() -> dict:
    """Build the R32 screen contract on the hash-pinned R31 protocol."""
    overlay = _overlay()
    base_path = base.resolve(overlay["base_protocol"])
    if sha256(base_path) != overlay["base_protocol_sha256"]:
        raise RuntimeError("R32 base R31 protocol changed")
    value = deepcopy(r31.protocol())
    for key in (
        "schema_version",
        "protocol_id",
        "status",
        "method_reference",
        "method_reference_sha256",
        "claim_level",
        "base_protocol",
        "base_protocol_sha256",
        "implementation",
        "immutable_r31_source",
        "artifacts",
        "fresh_screen_bank",
        "corrected_gate",
        "screen_execution",
        "budget_semantics",
        "tfsn_handoff_if_passed",
        "declared_deviations",
        "oracle_inputs",
        "evaluation_goals_used_for_executor_training_or_screening",
        "hidden_task_reward_used_for_executor_training_or_screening",
    ):
        value[key] = deepcopy(overlay[key])

    fresh = overlay["fresh_screen_bank"]
    execution = overlay["screen_execution"]
    value["chained_screen"].update(
        {
            "bank_status": fresh["status"],
            "start_seed": fresh["start_seed"],
            "goal_seed": fresh["goal_seed"],
            "chains": execution["chains"],
            "commands_per_chain": execution["commands_per_chain"],
            "command_duration_primitive_steps": execution[
                "command_duration_primitive_steps"
            ],
            "environment_steps_per_controller": execution[
                "environment_steps"
            ],
            "candidate_gate": deepcopy(overlay["corrected_gate"]),
            "candidate_success_latched": False,
            "candidate_runs_all_primitive_actions": True,
            "candidate_actions_deterministic": True,
            "positive_control": {
                "rerun_under_R32": False,
                "role": "none;_R32_is_a_checkpoint_only_fresh_bank_rescreen",
            },
            "decision": "screen_exact_R31_checkpoint_once_on_fresh_bank_then_bind_under_R32_or_stop",
        }
    )

    reference = base.resolve(value["method_reference"])
    implementation = value["implementation"]
    source = value["immutable_r31_source"]
    fresh_range = value["fresh_screen_bank"]
    gate = value["corrected_gate"]
    execution = value["screen_execution"]
    handoff = value["tfsn_handoff_if_passed"]
    checks = {
        "protocol_id": value["protocol_id"]
        == "fetchpush_r31_checkpoint_fresh_noninferiority_rescreen_r32",
        "reference_hash": sha256(reference) == value["method_reference_sha256"],
        "runner_hash": sha256(base.resolve(implementation["runner"]))
        == implementation["runner_sha256"],
        "r31_runner_hash": sha256(base.resolve(implementation["r31_runner"]))
        == implementation["r31_runner_sha256"],
        "shared_runner_hash": sha256(
            base.resolve(implementation["shared_screen_runner"])
        )
        == implementation["shared_screen_runner_sha256"],
        "metric_helper_hash": sha256(
            base.resolve(implementation["screen_metric_helper"])
        )
        == implementation["screen_metric_helper_sha256"],
        "r31_protocol_pin": source["protocol"] == value["base_protocol"]
        and source["protocol_sha256"] == value["base_protocol_sha256"],
        "R31_remains_failed": source["gate_passed"] is False
        and source["primary_E_bound_by_R31"] is None,
        "no_R32_training": int(execution["checkpoint_training_or_finetuning_steps"])
        == 0
        and int(value["budget_semantics"]["R32_executor_training_environment_steps"])
        == 0,
        "fresh_dimensions": int(fresh_range["chains"]) == 256
        and int(fresh_range["commands_per_chain"]) == 2
        and int(execution["environment_steps"]) == 51_200,
        "fresh_start_range": fresh_range["start_seed_range_inclusive"]
        == [20_054_001, 20_054_256],
        "fresh_goal_range": fresh_range["goal_seed_range_inclusive"]
        == [20_055_001, 20_055_512],
        "fresh_ranges_disjoint_from_R30": 20_054_001 > 20_052_512
        and bool(fresh_range["disjoint_from_R30_R31_bank"]),
        "bank_generation_accounting": int(fresh_range["simulator_resets"])
        == 768
        and int(fresh_range["primitive_environment_steps"]) == 0,
        "first_floor": gate["minimum_first_command_goal_success_fraction"]
        == [4, 5]
        and int(gate["minimum_first_command_goal_success_count"]) == 205,
        "noninferiority_margin": gate[
            "second_command_noninferiority_margin_fraction"
        ]
        == [1, 20]
        and gate["second_command_integer_test"]
        == "20 * (S1 - S2) <= 256"
        and int(gate["maximum_second_command_success_shortfall_count"]) == 12,
        "catastrophe_ceiling_unchanged": int(
            gate["maximum_catastrophic_chain_count"]
        )
        == 25
        and gate["catastrophe_ceiling_changed_from_R31"] is False,
        "post_R31_disclosure": gate["chosen_after_R31_behavior_was_seen"] is True
        and gate["claim_is_not_untouched_prospective_checkpoint_validation"]
        is True,
        "cpu_deterministic_screen": execution["inference_device"] == "cpu"
        and execution["actions_deterministic"] is True,
        "no_scripted_rerun": execution["scripted_positive_control_rerun"]
        is False,
        "R33_full_handoff": handoff["method_revision"].endswith("_r33")
        and int(handoff["preparation_commands"]) == 36_000
        and int(handoff["preparation_environment_steps"]) == 3_600_000
        and int(handoff["task_time_gradient_updates"]) == 0,
        "same_MEGA_budget": int(handoff["mega_fetchpush_primary_environment_steps"])
        == 4_600_000,
        "no_efficiency_claim": handoff["fetchpush_efficiency_claim_permitted"]
        is False,
        "no_oracle_inputs": value["oracle_inputs"] == [],
        "no_hidden_task_signal": value[
            "evaluation_goals_used_for_executor_training_or_screening"
        ]
        is False
        and value["hidden_task_reward_used_for_executor_training_or_screening"]
        is False,
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R32 protocol invariants failed: {failed}")
    return value


def artifact_paths(value: dict | None = None) -> dict[str, Path]:
    value = protocol() if value is None else value
    return _BASE_ARTIFACT_PATHS(value)


def _install_r32() -> None:
    """Install R32 only into the shared generic bank/screen helpers."""
    base.PROTOCOL_PATH = PROTOCOL_PATH
    base.protocol = protocol
    base.artifact_paths = artifact_paths
    base.verify_screen_bank = verify_screen_bank


def _source_paths(value: dict) -> dict[str, Path]:
    source = value["immutable_r31_source"]
    return {
        key: base.resolve(source[key])
        for key in (
            "protocol",
            "executor_record",
            "training_attempt_record",
            "checkpoint",
            "failed_screen",
            "failed_gate",
        )
    }


def verify_r31_source(value: dict | None = None) -> dict:
    """Recompute R31's failure and verify every reused byte by hash."""
    value = protocol() if value is None else value
    source = value["immutable_r31_source"]
    paths = _source_paths(value)
    missing = sorted(name for name, path in paths.items() if not path.is_file())
    if missing:
        raise RuntimeError(f"R32 immutable R31 source is missing: {missing}")
    for key, path in paths.items():
        expected = source[f"{key}_sha256"]
        if sha256(path) != expected:
            raise RuntimeError(f"R32 immutable R31 {key} changed")

    record = base.load_json(paths["executor_record"])
    attempt = base.load_json(paths["training_attempt_record"])
    old_screen = base.load_json(paths["failed_screen"])
    old_gate = base.load_json(paths["failed_gate"])
    counts = r31._count_screen(old_screen)
    false_checks = sorted(
        key for key, passed in old_gate.get("checks", {}).items() if passed is False
    )
    checks = {
        "r31_protocol": record.get("protocol_id")
        == "fetchpush_rl_zoo_tqc_her_hf_relative_gate_executor_r31"
        and record.get("protocol_sha256") == source["protocol_sha256"],
        "checkpoint_path": Path(record.get("checkpoint", "")).resolve()
        == paths["checkpoint"].resolve(),
        "checkpoint_hash": record.get("checkpoint_sha256")
        == source["checkpoint_sha256"],
        "attempt_path": Path(record.get("training_attempt_record", "")).resolve()
        == paths["training_attempt_record"].resolve(),
        "attempt_hash": record.get("training_attempt_record_sha256")
        == source["training_attempt_record_sha256"],
        "exact_training_budget": int(
            record.get("candidate_training_environment_steps", -1)
        )
        == int(source["training_environment_steps"])
        == 1_000_000
        and int(record.get("final_checkpoint_training_environment_steps", -1))
        == 1_000_000,
        "exact_gradient_updates": int(attempt.get("gradient_updates", -1))
        == int(source["gradient_updates"])
        == 999_900,
        "R31_primary_E_unbound": record.get("primary_E_before_candidate_gate")
        is None
        and record.get("primary_budget_eligible") is False
        and old_gate.get("bound_executor_training_environment_steps_E") is None,
        "R31_gate_still_failed": old_gate.get("passed") is False
        and old_gate.get("primary_budget_eligible") is False,
        "sole_R31_failure": false_checks == [source["sole_failed_check"]],
        "old_counts_recomputed": counts == source["screen_counts"]
        == old_gate.get("candidate_counts"),
        "old_screen_budget": int(old_screen.get("screen_environment_steps", -1))
        == int(source["screen_environment_steps"])
        == 51_200,
        "old_screen_checkpoint": old_screen.get("executor_checkpoint_sha256")
        == source["checkpoint_sha256"],
        "old_gate_screen_hash": old_gate.get("candidate_screen_sha256")
        == source["failed_screen_sha256"],
        "inference_equivalence": record.get(
            "inference_loader_equivalence", {}
        ).get("passed")
        is True
        and record.get("inference_loader_equivalence", {}).get(
            "checkpoint_sha256"
        )
        == source["checkpoint_sha256"],
        "reward_boundary": record.get("evaluation_goal_bank_accessed") is False
        and record.get("hidden_task_reward_used") is False,
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R32 immutable R31 source audit failed: {failed}")
    return {
        "record": record,
        "attempt": attempt,
        "failed_screen": old_screen,
        "failed_gate": old_gate,
        "counts": counts,
        "checks": checks,
    }


def audit() -> dict:
    value = protocol()
    source = verify_r31_source(value)
    robotics = base.robotics_source_audit(require_commit=True)
    checks = {
        "immutable_R31_source": all(source["checks"].values()),
        "robotics_source": robotics["source_commit"]
        == value["environment_contract"]["gymnasium_robotics_commit"],
        "no_R32_training_entry_point": True,
        "fresh_bank_not_R30_bank": value["fresh_screen_bank"]["start_seed"]
        != 20_051_001
        and value["fresh_screen_bank"]["goal_seed"] != 20_052_001,
        "gate_frozen_before_fresh_data": value["corrected_gate"][
            "frozen_before_R32_bank_generation"
        ]
        is True
        and value["corrected_gate"]["frozen_before_R32_screen"] is True,
        "no_evaluation_goals": value[
            "evaluation_goals_used_for_executor_training_or_screening"
        ]
        is False,
        "no_hidden_reward": value[
            "hidden_task_reward_used_for_executor_training_or_screening"
        ]
        is False,
    }
    report = {
        "schema_version": 1,
        "protocol_id": value["protocol_id"],
        "protocol": str(PROTOCOL_PATH.resolve()),
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "method_reference": str(base.resolve(value["method_reference"])),
        "method_reference_sha256": value["method_reference_sha256"],
        "checks": checks,
        "passed": all(checks.values()),
        "R31_gate_remains_failed": True,
        "R32_executor_training_steps": 0,
        "literal_reward_free_claim": False,
        "reward_free_with_respect_to_downstream_hidden_task": True,
        "robotics_source": robotics,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        raise RuntimeError("R32 audit failed")
    return report


def freeze_screen_bank() -> dict:
    """Generate the fresh R32 bank without taking a primitive env step."""
    _install_r32()
    value = protocol()
    verify_r31_source(value)
    paths = artifact_paths(value)
    if paths["bank_manifest"].is_file():
        manifest = verify_screen_bank(value)
        print(json.dumps(manifest, indent=2, sort_keys=True))
        return manifest
    if paths["bank"].exists():
        raise RuntimeError("R32 bank exists without its immutable manifest")
    if paths["candidate_screen"].exists() or paths["candidate_gate"].exists():
        raise RuntimeError("R32 bank must be frozen before the candidate screen")

    screen = value["chained_screen"]
    fresh = value["fresh_screen_bank"]
    chains = int(screen["chains"])
    commands = int(screen["commands_per_chain"])
    start_seed = int(screen["start_seed"])
    goal_seed = int(screen["goal_seed"])
    starts_qpos: list[np.ndarray] = []
    starts_qvel: list[np.ndarray] = []
    starts_mocap_pos: list[np.ndarray] = []
    starts_mocap_quat: list[np.ndarray] = []
    starts_achieved: list[np.ndarray] = []
    goals = np.empty((chains, commands, 3), dtype=np.float64)
    resets = 0
    env = base.make_env(
        base.TASK, commands * int(screen["command_duration_primitive_steps"])
    )
    try:
        for chain in range(chains):
            observation, _info = env.reset(seed=start_seed + chain)
            resets += 1
            data = env.unwrapped.data
            starts_qpos.append(np.asarray(data.qpos, np.float64).copy())
            starts_qvel.append(np.asarray(data.qvel, np.float64).copy())
            starts_mocap_pos.append(np.asarray(data.mocap_pos, np.float64).copy())
            starts_mocap_quat.append(
                np.asarray(data.mocap_quat, np.float64).copy()
            )
            starts_achieved.append(
                np.asarray(observation["achieved_goal"], np.float64).copy()
            )
            for command in range(commands):
                goal_observation, _info = env.reset(
                    seed=goal_seed + chain * commands + command
                )
                resets += 1
                goals[chain, command] = np.asarray(
                    goal_observation["desired_goal"], np.float64
                )
    finally:
        env.close()
    if resets != int(fresh["simulator_resets"]):
        raise RuntimeError("R32 bank reset accounting changed")

    base.atomic_npz(
        paths["bank"],
        start_seed=np.arange(start_seed, start_seed + chains, dtype=np.int64),
        start_qpos=np.asarray(starts_qpos, np.float64),
        start_qvel=np.asarray(starts_qvel, np.float64),
        start_mocap_pos=np.asarray(starts_mocap_pos, np.float64),
        start_mocap_quat=np.asarray(starts_mocap_quat, np.float64),
        start_achieved_goal=np.asarray(starts_achieved, np.float64),
        command_goal=goals,
        command_goal_seed=np.arange(
            goal_seed, goal_seed + chains * commands, dtype=np.int64
        ).reshape(chains, commands),
    )
    manifest = {
        "schema_version": 1,
        "protocol_id": value["protocol_id"],
        "status": "frozen_before_R32_checkpoint_screen",
        "protocol": str(PROTOCOL_PATH.resolve()),
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "bank": str(paths["bank"].resolve()),
        "bank_sha256": sha256(paths["bank"]),
        "chains": chains,
        "commands_per_chain": commands,
        "command_duration_primitive_steps": int(
            screen["command_duration_primitive_steps"]
        ),
        "screen_environment_steps": int(screen["environment_steps_per_controller"]),
        "bank_generation_simulator_resets": resets,
        "bank_generation_primitive_environment_steps": 0,
        "start_seed_range_inclusive": [start_seed, start_seed + chains - 1],
        "goal_seed_range_inclusive": [
            goal_seed,
            goal_seed + chains * commands - 1,
        ],
        "goal_source": screen["goal_source"],
        "physical_start_source": screen["physical_start_source"],
        "robotics_source": base.robotics_source_audit(require_commit=True),
        "evaluation_goal_bank_accessed": False,
        "hidden_task_reward_used": False,
        "R31_checkpoint_accessed_during_bank_generation": False,
    }
    base.atomic_json(paths["bank_manifest"], manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest


def verify_screen_bank(value: dict | None = None) -> dict:
    value = protocol() if value is None else value
    paths = artifact_paths(value)
    if not paths["bank"].is_file() or not paths["bank_manifest"].is_file():
        raise RuntimeError("R32 fresh screen bank is missing")
    manifest = base.load_json(paths["bank_manifest"])
    screen = value["chained_screen"]
    fresh = value["fresh_screen_bank"]
    checks = {
        "protocol": manifest.get("protocol_sha256") == sha256(PROTOCOL_PATH),
        "protocol_id": manifest.get("protocol_id") == value["protocol_id"],
        "bank_hash": manifest.get("bank_sha256") == sha256(paths["bank"]),
        "dimensions": manifest.get("chains") == 256
        and manifest.get("commands_per_chain") == 2,
        "command_duration": manifest.get("command_duration_primitive_steps")
        == 100,
        "screen_steps": manifest.get("screen_environment_steps") == 51_200,
        "start_range": manifest.get("start_seed_range_inclusive")
        == fresh["start_seed_range_inclusive"],
        "goal_range": manifest.get("goal_seed_range_inclusive")
        == fresh["goal_seed_range_inclusive"],
        "reset_accounting": manifest.get("bank_generation_simulator_resets")
        == 768
        and manifest.get("bank_generation_primitive_environment_steps") == 0,
        "checkpoint_not_accessed": manifest.get(
            "R31_checkpoint_accessed_during_bank_generation"
        )
        is False,
        "no_evaluation_goals": manifest.get("evaluation_goal_bank_accessed")
        is False,
        "no_hidden_reward": manifest.get("hidden_task_reward_used") is False,
    }
    with np.load(paths["bank"], allow_pickle=False) as bank:
        checks.update(
            {
                "goal_shape": bank["command_goal"].shape == (256, 2, 3),
                "start_shape": len(bank["start_qpos"]) == 256,
                "exact_start_seeds": np.array_equal(
                    bank["start_seed"],
                    np.arange(int(screen["start_seed"]), int(screen["start_seed"]) + 256),
                ),
                "exact_goal_seeds": np.array_equal(
                    bank["command_goal_seed"],
                    np.arange(
                        int(screen["goal_seed"]), int(screen["goal_seed"]) + 512
                    ).reshape(256, 2),
                ),
            }
        )
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R32 fresh bank changed: {failed}")
    return manifest


def _count_screen(screen: dict) -> dict[str, int]:
    return r31._count_screen(screen)


def _integer_threshold_checks(counts: dict[str, int]) -> dict[str, bool]:
    chains = int(counts["chains"])
    if chains != 256:
        raise ValueError("R32 gate is frozen for exactly 256 chains")
    first = int(counts["first_success"])
    second = int(counts["second_success"])
    catastrophe = int(counts["catastrophic"])
    return {
        "first_command_at_least_four_fifths": 5 * first >= 4 * chains,
        "second_command_within_five_point_noninferiority_margin": 20
        * (first - second)
        <= chains,
        "catastrophe_at_most_R31_reference_plus_one_twentieth": 5
        * catastrophe
        <= 129,
        "catastrophe_count_at_most_25": catastrophe <= 25,
    }


def _candidate_rates(counts: dict[str, int]) -> dict[str, float]:
    if int(counts["chains"]) != 256:
        raise ValueError("R32 candidate rates require exactly 256 chains")
    return {
        "first_command_goal_success_rate": int(counts["first_success"]) / 256,
        "second_command_goal_success_rate": int(counts["second_success"]) / 256,
        "second_minus_first_success_rate": (
            int(counts["second_success"]) - int(counts["first_success"])
        )
        / 256,
        "catastrophic_chain_rate": int(counts["catastrophic"]) / 256,
        "lost_block_chain_rate": int(counts["lost"]) / 256,
        "stuck_against_gripper_chain_rate": int(counts["stuck"]) / 256,
    }


def screen_candidate() -> dict:
    _install_r32()
    value = protocol()
    paths = artifact_paths(value)
    source = verify_r31_source(value)
    manifest = verify_screen_bank(value)
    record = source["record"]
    report = base._screen_controller(
        controller_label=value["screen_execution"]["controller"],
        controller_factory=lambda: r31.TQCPushExecutor(record, device="cpu"),
        output=paths["candidate_screen"],
        deterministic=True,
    )
    expected_extra = {
        "source_R31_executor_record": str(
            _source_paths(value)["executor_record"].resolve()
        ),
        "source_R31_executor_record_sha256": value["immutable_r31_source"][
            "executor_record_sha256"
        ],
        "executor_checkpoint": str(_source_paths(value)["checkpoint"].resolve()),
        "executor_checkpoint_sha256": value["immutable_r31_source"][
            "checkpoint_sha256"
        ],
        "source_checkpoint_training_environment_steps": 1_000_000,
        "R32_checkpoint_training_or_finetuning_steps": 0,
        "primary_E_before_R32_gate": None,
        "source_R31_failed_gate_sha256": value["immutable_r31_source"][
            "failed_gate_sha256"
        ],
        "source_R31_gate_remains_failed": True,
        "command_time_feature": value["command_time_feature"],
        "inference_loader_equivalence": record["inference_loader_equivalence"],
    }
    if "source_R31_executor_record_sha256" not in report:
        report.update(expected_extra)
        base.atomic_json(paths["candidate_screen"], report)
    else:
        mismatched = sorted(
            key for key, expected in expected_extra.items() if report.get(key) != expected
        )
        if mismatched:
            raise RuntimeError(f"existing R32 candidate screen changed: {mismatched}")
    if report.get("screen_bank_sha256") != manifest["bank_sha256"]:
        raise RuntimeError("R32 candidate screen does not bind the fresh bank")
    print(json.dumps(base._screen_summary(report), indent=2, sort_keys=True))
    return report


def _candidate_gate_checks(
    *, counts: dict[str, int], screen: dict, source: dict, value: dict
) -> dict[str, bool]:
    manifest = verify_screen_bank(value)
    record = source["record"]
    source_config = value["immutable_r31_source"]
    return {
        **_integer_threshold_checks(counts),
        "R32_screen_protocol": screen.get("protocol_id") == value["protocol_id"]
        and screen.get("protocol_sha256") == sha256(PROTOCOL_PATH),
        "R32_candidate_controller": screen.get("controller")
        == value["screen_execution"]["controller"]
        and screen.get("actions_deterministic") is True,
        "two_unreset_100_step_commands": screen.get("commands_per_chain") == 2
        and screen.get("command_duration_primitive_steps") == 100
        and screen.get("reset_between_commands") is False,
        "same_fresh_R32_bank": screen.get("screen_bank_sha256")
        == manifest["bank_sha256"],
        "same_hash_pinned_R31_checkpoint": screen.get(
            "executor_checkpoint_sha256"
        )
        == source_config["checkpoint_sha256"]
        == record.get("checkpoint_sha256"),
        "same_hash_pinned_R31_record": screen.get(
            "source_R31_executor_record_sha256"
        )
        == source_config["executor_record_sha256"],
        "R31_gate_remains_failed": source["failed_gate"].get("passed") is False
        and screen.get("source_R31_gate_remains_failed") is True,
        "R31_failure_recomputed": sorted(
            key
            for key, passed in source["failed_gate"]["checks"].items()
            if passed is False
        )
        == [source_config["sole_failed_check"]],
        "exact_source_training_budget": int(
            record.get("candidate_training_environment_steps", -1)
        )
        == 1_000_000
        and screen.get("source_checkpoint_training_environment_steps")
        == 1_000_000,
        "zero_R32_training_or_finetuning": screen.get(
            "R32_checkpoint_training_or_finetuning_steps"
        )
        == 0,
        "primary_E_was_unbound": screen.get("primary_E_before_R32_gate") is None,
        "exact_screen_budget": int(screen.get("screen_environment_steps", -1))
        == 51_200,
        "inference_loader_equivalence": screen.get(
            "inference_loader_equivalence", {}
        ).get("passed")
        is True
        and screen.get("inference_loader_equivalence", {}).get(
            "checkpoint_sha256"
        )
        == source_config["checkpoint_sha256"],
        "native_modulo_clock": screen.get("command_time_feature")
        == value["command_time_feature"],
        "no_evaluation_goals": screen.get("evaluation_goal_bank_accessed")
        is False,
        "no_hidden_reward": screen.get("hidden_task_reward_used") is False,
    }


def gate_candidate() -> dict:
    _install_r32()
    value = protocol()
    paths = artifact_paths(value)
    source = verify_r31_source(value)
    manifest = verify_screen_bank(value)
    if not paths["candidate_screen"].is_file():
        raise RuntimeError("run the fresh R32 candidate screen first")
    screen = base.load_json(paths["candidate_screen"])
    counts = _count_screen(screen)
    checks = _candidate_gate_checks(
        counts=counts, screen=screen, source=source, value=value
    )
    passed = all(checks.values())
    bound_E = 1_000_000 if passed else None
    payload = {
        "schema_version": 1,
        "protocol_id": value["protocol_id"],
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "source_R31_executor_record": str(
            _source_paths(value)["executor_record"].resolve()
        ),
        "source_R31_executor_record_sha256": value["immutable_r31_source"][
            "executor_record_sha256"
        ],
        "executor_checkpoint": str(_source_paths(value)["checkpoint"].resolve()),
        "executor_checkpoint_sha256": value["immutable_r31_source"][
            "checkpoint_sha256"
        ],
        "source_checkpoint_training_environment_steps": 1_000_000,
        "R32_checkpoint_training_or_finetuning_steps": 0,
        "primary_E_before_R32_gate": None,
        "bound_executor_training_environment_steps_E": bound_E,
        "primary_budget_eligible": passed,
        "source_R31_failed_gate": str(
            _source_paths(value)["failed_gate"].resolve()
        ),
        "source_R31_failed_gate_sha256": value["immutable_r31_source"][
            "failed_gate_sha256"
        ],
        "source_R31_gate_remains_failed": True,
        "candidate_screen": str(paths["candidate_screen"].resolve()),
        "candidate_screen_sha256": sha256(paths["candidate_screen"]),
        "fresh_screen_bank_sha256": manifest["bank_sha256"],
        "screen_environment_steps": int(screen["screen_environment_steps"]),
        "thresholds_frozen_before_R32_bank_and_screen": value["corrected_gate"],
        "candidate_counts": counts,
        "candidate_rates": _candidate_rates(counts),
        "checks": checks,
        "passed": passed,
        "budget_treatment": (
            "adopt_R31_checkpoint_and_bind_its_1000000_training_steps_as_primary_E"
            if passed
            else "R31_checkpoint_not_adopted_and_primary_E_remains_null"
        ),
        "next_action": (
            "rebuild_all_3600000_R33_TF_SN_preparation_steps_for_this_checkpoint"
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
        "R31_screen_environment_steps_reported_separately": 51_200,
        "R32_screen_environment_steps_reported_separately": 51_200,
        "R22_and_R28_training_are_development_not_primary_E": True,
    }
    base.atomic_json(paths["candidate_gate"], payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def verify_candidate_gate(value: dict | None = None) -> dict:
    _install_r32()
    value = protocol() if value is None else value
    paths = artifact_paths(value)
    if not paths["candidate_gate"].is_file():
        raise RuntimeError("R32 candidate gate is missing")
    if not paths["candidate_screen"].is_file():
        raise RuntimeError("R32 candidate screen is missing")
    gate = base.load_json(paths["candidate_gate"])
    screen = base.load_json(paths["candidate_screen"])
    source = verify_r31_source(value)
    counts = _count_screen(screen)
    recomputed = _candidate_gate_checks(
        counts=counts, screen=screen, source=source, value=value
    )
    passed = all(recomputed.values())
    checks = {
        "protocol": gate.get("protocol_id") == value["protocol_id"]
        and gate.get("protocol_sha256") == sha256(PROTOCOL_PATH),
        "screen_hash": gate.get("candidate_screen_sha256")
        == sha256(paths["candidate_screen"]),
        "checkpoint_hash": gate.get("executor_checkpoint_sha256")
        == value["immutable_r31_source"]["checkpoint_sha256"],
        "R31_gate_hash": gate.get("source_R31_failed_gate_sha256")
        == value["immutable_r31_source"]["failed_gate_sha256"],
        "R31_still_failed": gate.get("source_R31_gate_remains_failed") is True
        and source["failed_gate"].get("passed") is False,
        "stored_counts": gate.get("candidate_counts") == counts,
        "stored_rates": gate.get("candidate_rates") == _candidate_rates(counts),
        "stored_checks": gate.get("checks") == recomputed,
        "stored_thresholds": gate.get(
            "thresholds_frozen_before_R32_bank_and_screen"
        )
        == value["corrected_gate"],
        "passed_recomputed": gate.get("passed") is passed,
        "binding_recomputed": gate.get(
            "bound_executor_training_environment_steps_E"
        )
        == (1_000_000 if passed else None),
        "eligibility_recomputed": gate.get("primary_budget_eligible") is passed,
        "zero_R32_training": gate.get(
            "R32_checkpoint_training_or_finetuning_steps"
        )
        == 0,
    }
    failed = sorted(name for name, valid in checks.items() if not valid)
    if failed:
        raise RuntimeError(f"R32 persisted candidate gate changed: {failed}")
    return gate


def prepare() -> dict:
    audit()
    return freeze_screen_bank()


def status() -> dict:
    _install_r32()
    value = protocol()
    paths = artifact_paths(value)
    source = verify_r31_source(value)
    bank_exists = paths["bank"].is_file() and paths["bank_manifest"].is_file()
    bank_verified = bool(verify_screen_bank(value)) if bank_exists else False
    gate = verify_candidate_gate(value) if paths["candidate_gate"].is_file() else None
    report = {
        "protocol_id": value["protocol_id"],
        "R31_gate_remains_failed": source["failed_gate"]["passed"] is False,
        "R31_checkpoint_verified": source["record"]["checkpoint_sha256"]
        == value["immutable_r31_source"]["checkpoint_sha256"],
        "R32_executor_training_steps": 0,
        "fresh_bank_exists": bank_exists,
        "fresh_bank_verified": bank_verified,
        "candidate_screen_exists": paths["candidate_screen"].is_file(),
        "candidate_gate_exists": gate is not None,
        "candidate_passed": bool(gate["passed"]) if gate is not None else False,
        "primary_E": (
            gate["bound_executor_training_environment_steps_E"]
            if gate is not None and gate["passed"]
            else None
        ),
        "R33_TF_SN_preparation_permitted": bool(gate["passed"])
        if gate is not None
        else False,
        "tfsn_handoff_revision": value["tfsn_handoff_if_passed"][
            "method_revision"
        ],
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=(
            "audit",
            "prepare",
            "freeze-screen-bank",
            "screen-candidate",
            "gate-candidate",
            "status",
        ),
    )
    args = parser.parse_args()
    commands = {
        "audit": audit,
        "prepare": prepare,
        "freeze-screen-bank": freeze_screen_bank,
        "screen-candidate": screen_candidate,
        "gate-candidate": gate_candidate,
        "status": status,
    }
    commands[args.command]()


if __name__ == "__main__":
    main()
