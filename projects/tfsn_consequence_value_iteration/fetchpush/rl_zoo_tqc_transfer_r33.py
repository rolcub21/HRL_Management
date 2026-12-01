#!/usr/bin/env python3
"""R33 full TF-SN rebuild for the R32-bound FetchPush checkpoint."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from . import point1_transfer
from . import rl_zoo_tqc_executor_r31 as r31
from . import rl_zoo_tqc_executor_r32 as r32


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TRANSFER_PROTOCOL_PATH = HERE / "RL_ZOO_TQC_TRANSFER_PROTOCOL_R33.json"
sha256 = r32.sha256
_BASE_EXECUTOR_BUDGET_REPORT = point1_transfer.executor_budget_report


def resolve(relative: str) -> Path:
    return (ROOT / relative).resolve()


def transfer_protocol() -> dict:
    value = json.loads(TRANSFER_PROTOCOL_PATH.read_text())
    implementation = value["implementation"]
    bound = value["bound_executor"]
    checks = {
        "method_reference": sha256(resolve(value["method_reference"]))
        == value["method_reference_sha256"],
        "parent_protocol": sha256(resolve(value["parent_scripted_protocol"]))
        == value["parent_scripted_protocol_sha256"],
        "executor_protocol": sha256(resolve(value["executor_protocol"]))
        == value["executor_protocol_sha256"],
        "entry_point": sha256(resolve(implementation["entry_point"]))
        == implementation["entry_point_sha256"],
        "shared_transfer_runner": sha256(
            resolve(implementation["shared_transfer_runner"])
        )
        == implementation["shared_transfer_runner_sha256"],
        "executor_runtime": sha256(resolve(implementation["executor_runtime"]))
        == implementation["executor_runtime_sha256"],
        "checkpoint_runtime": sha256(
            resolve(implementation["checkpoint_runtime"])
        )
        == implementation["checkpoint_runtime_sha256"],
        "method_revision": value["method_revision"]
        == "fetchpush_R31_checkpoint_noninferiority_transfer_r33",
        "protocol_id": value["protocol_id"] == value["method_revision"],
        "result_variant": value["result_variant"]
        == "rl_zoo_tqc_her_R31_checkpoint_transfer_r33",
        "new_result_directory": value["result_variant"]
        not in {"point1_transfer_r17", "rl_zoo_tqc_her_transfer_r29"},
        "no_scripted_artifact_reuse": value["reuse_scripted_r17_artifacts"]
        is False,
        "R31_stays_failed": bound["R31_gate_remains_failed"] is True,
        "R32_is_adoption": bound["adoption_revision"] == "R32"
        and bound["R32_gate_passed"] is True,
        "fixed_command_duration": int(value["fixed_command_duration"]) == 100,
        "fixed_preparation_commands": int(value["preparation_commands_full"])
        == 36_000,
        "fixed_preparation_breakdown": int(value["bootstrap_tasks_full"])
        * int(value["commands_per_task_full"])
        + 2
        * int(value["alignment_tasks_per_phase_full"])
        * int(value["commands_per_task_full"])
        == 36_000,
        "fixed_preparation_steps": int(value["preparation_commands_full"])
        * int(value["fixed_command_duration"])
        == 3_600_000,
        "zero_task_updates": int(value["task_gradient_updates"]) == 0,
        "final_executor_E": int(
            value["required_final_executor_training_environment_steps_E"]
        )
        == int(bound["executor_training_environment_steps_E"])
        == 1_000_000,
        "primary_total": int(value["comparison_total_primary_environment_steps"])
        == 4_600_000,
        "same_MEGA_budget": int(value["mega_fetchpush_primary_environment_steps"])
        == 4_600_000,
        "actual_budget_formula": value["comparison_primary_formula"]
        == "E + 3600000 + 0_task_time_updates",
        "development_not_in_E": value[
            "executor_training_environment_steps_include_development_attempts"
        ]
        is False
        and value["development_attempt_budget_treatment"]
        == "appendix_development_log_not_primary_E",
        "no_efficiency_claim": value["fetchpush_efficiency_claim_permitted"]
        is False,
        "evaluation_after_preparation": value[
            "preparation_must_complete_before_hidden_goal_evaluation"
        ]
        is True,
        "no_oracle_inputs": value["oracle_inputs"] == [],
    }
    pinned = {
        "executor_record": "executor_record_sha256",
        "checkpoint": "checkpoint_sha256",
        "R31_failed_gate": "R31_failed_gate_sha256",
        "R31_screen": "R31_screen_sha256",
        "R32_gate": "R32_gate_sha256",
        "R32_screen": "R32_screen_sha256",
        "R32_bank": "R32_bank_sha256",
    }
    for name, hash_name in pinned.items():
        path = resolve(bound[name])
        checks[f"bound_{name}"] = path.is_file() and sha256(path) == bound[hash_name]

    parent = json.loads(resolve(value["parent_scripted_protocol"]).read_text())
    inherited = (
        "environment",
        "gymnasium_robotics_commit",
        "task_space",
        "goal_dimension",
        "distance_metric",
        "reach_normalized_distance_enabled",
        "positive_evidence_projection",
        "fixed_command_duration",
        "episode_primitive_steps",
        "derived_command_horizon",
        "preparation_commands_full",
        "bootstrap_tasks_full",
        "alignment_tasks_per_phase_full",
        "commands_per_task_full",
        "development_goal_count",
        "development_episodes_per_goal",
        "development_goal_seed",
        "development_reset_seed",
        "evaluator_success_radius_m",
        "success_radius_read_by_planner",
        "hidden_goals_accessed_during_preparation",
        "task_reward_used_during_preparation",
        "environment_reward_consumed_during_preparation",
        "task_gradient_updates",
        "confirmation_panel_accessed",
        "hub_target_batch_computational",
        "recorded_evidence_prior_weight",
    )
    checks["frozen_method_constants_preserved"] = all(
        value[name] == parent[name] for name in inherited
    )
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R33 transfer protocol changed: {failed}")
    return value


def executor_binding() -> tuple[dict, dict]:
    value = transfer_protocol()
    executor_value = r32.protocol()
    source = r32.verify_r31_source(executor_value)
    gate = r32.verify_candidate_gate(executor_value)
    record = source["record"]
    bound = value["bound_executor"]
    screen = json.loads(resolve(bound["R32_screen"]).read_text())
    checks = {
        "gate_passed": gate.get("passed") is True,
        "gate_action": gate.get("next_action")
        == "rebuild_all_3600000_R33_TF_SN_preparation_steps_for_this_checkpoint",
        "same_checkpoint": gate.get("executor_checkpoint_sha256")
        == record.get("checkpoint_sha256")
        == bound["checkpoint_sha256"],
        "same_executor_record": gate.get("source_R31_executor_record_sha256")
        == bound["executor_record_sha256"],
        "same_executor_protocol": gate.get("protocol_sha256")
        == sha256(resolve(value["executor_protocol"])),
        "R31_still_failed": gate.get("source_R31_gate_remains_failed") is True
        and source["failed_gate"].get("passed") is False,
        "exact_final_executor_E": gate.get(
            "bound_executor_training_environment_steps_E"
        )
        == 1_000_000,
        "exact_R32_screen_budget": gate.get("screen_environment_steps")
        == 51_200,
        "inference_loader_equivalence": screen.get(
            "inference_loader_equivalence", {}
        ).get("passed")
        is True
        and screen.get("inference_loader_equivalence", {}).get(
            "checkpoint_sha256"
        )
        == bound["checkpoint_sha256"],
        "no_R32_training": gate.get(
            "R32_checkpoint_training_or_finetuning_steps"
        )
        == 0,
        "no_hidden_signal": screen.get("evaluation_goal_bank_accessed") is False
        and screen.get("hidden_task_reward_used") is False,
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R32 executor may not be bound to R33: {failed}")

    diagnostic_steps = int(
        record.get("diagnostic_evaluation", {}).get("environment_steps", -1)
    )
    if diagnostic_steps != 20_000:
        raise RuntimeError("R33 executor diagnostic-evaluation accounting changed")
    binding = {
        "executor_type": record["executor_type"],
        "executor_checkpoint": record["checkpoint"],
        "executor_checkpoint_sha256": record["checkpoint_sha256"],
        "executor_training_environment_steps": 1_000_000,
        "executor_training_environment_steps_include_development_attempts": False,
        "final_checkpoint_training_environment_steps": int(
            record["final_checkpoint_training_environment_steps"]
        ),
        "executor_training_gradient_updates": int(
            record["final_checkpoint_gradient_updates"]
        ),
        "executor_diagnostic_evaluation_environment_steps": diagnostic_steps,
        "screen_environment_steps": int(gate["screen_environment_steps"]),
        "R31_screen_environment_steps_development_only": 51_200,
        "R32_screen_environment_steps_reported_separately": 51_200,
        "R32_screen_bank_sha256": gate["fresh_screen_bank_sha256"],
        "gate": str(resolve(bound["R32_gate"])),
        "gate_sha256": bound["R32_gate_sha256"],
        "R31_failed_gate": str(resolve(bound["R31_failed_gate"])),
        "R31_failed_gate_sha256": bound["R31_failed_gate_sha256"],
        "goal_plane_z_m": float(record["goal_plane_z_m"]),
        "transfer_protocol": str(TRANSFER_PROTOCOL_PATH.resolve()),
        "transfer_protocol_sha256": sha256(TRANSFER_PROTOCOL_PATH),
        "executor_protocol": str(resolve(value["executor_protocol"])),
        "executor_protocol_sha256": value["executor_protocol_sha256"],
        "inference_loader_policy_state_dict_exact": bool(
            screen["inference_loader_equivalence"]["policy_state_dict_exact"]
        ),
        "inference_loader_deterministic_action_maximum_absolute_difference": float(
            screen["inference_loader_equivalence"][
                "deterministic_action_maximum_absolute_difference"
            ]
        ),
        "r22_training_environment_steps_development_only": int(
            value["r22_failed_training_environment_steps_development_only"]
        ),
        "r28_training_environment_steps_development_only": int(
            value["r28_failed_training_environment_steps_development_only"]
        ),
        "literal_reward_free_claim": False,
        "reward_free_with_respect_to_downstream_hidden_task": True,
    }
    return binding, record


def _r33_executor_budget_report() -> dict:
    report = _BASE_EXECUTOR_BUDGET_REPORT()
    if point1_transfer.EXECUTOR_BINDING is not None:
        report["executor_training_environment_steps_include_all_attempts"] = False
        report["development_attempts_reported_separately"] = True
        report["R31_gate_remains_failed"] = True
        report["checkpoint_adoption_revision"] = "R32"
    return report


def configure() -> dict:
    value = transfer_protocol()
    binding, record = executor_binding()

    def factory(_task):
        return r31.TQCPushExecutor(record, device="cpu")

    point1_transfer.configure_external_transfer(
        protocol_value=value,
        method_reference=resolve(value["method_reference"]),
        method_revision=value["method_revision"],
        result_variant=value["result_variant"],
        executor_factory=factory,
        executor_binding=binding,
    )
    point1_transfer.executor_budget_report = _r33_executor_budget_report
    return binding


def _phase_status(directory: Path, expected_tasks: int, commands: int) -> dict:
    complete = 0
    invalid: list[str] = []
    for task in range(expected_tasks):
        path = directory / f"task_{task:04d}.npz"
        if not path.is_file():
            continue
        try:
            with np.load(path, allow_pickle=False) as stored:
                rows = int(stored["command"].shape[0])
                primitive_shape = tuple(stored["primitive"].shape[:2])
            if rows != commands or primitive_shape != (commands, 100):
                invalid.append(path.name)
                continue
        except Exception:
            invalid.append(path.name)
            continue
        complete += 1
    return {
        "expected_tasks": expected_tasks,
        "complete_tasks": complete,
        "invalid_tasks": invalid,
        "commands_per_task": commands,
        "completed_commands": complete * commands,
    }


def status() -> dict:
    binding = configure()
    value = transfer_protocol()
    roots = point1_transfer.paths("full")
    commands = int(value["commands_per_task_full"])
    bootstrap = _phase_status(
        roots["bootstrap"], int(value["bootstrap_tasks_full"]), commands
    )
    acquisition = _phase_status(
        roots["acquisition"],
        int(value["alignment_tasks_per_phase_full"]),
        commands,
    )
    return_phase = _phase_status(
        roots["return"],
        int(value["alignment_tasks_per_phase_full"]),
        commands,
    )
    completed = sum(
        phase["completed_commands"]
        for phase in (bootstrap, acquisition, return_phase)
    )
    summary_path = roots["root"] / "preparation_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else None
    ready = bool(
        summary is not None
        and summary.get("rows") == 36_000
        and summary.get("ready_for_evaluation") is True
        and summary.get("executor_binding", {}).get("executor_checkpoint_sha256")
        == binding["executor_checkpoint_sha256"]
        and completed == 36_000
        and not any(
            phase["invalid_tasks"]
            for phase in (bootstrap, acquisition, return_phase)
        )
    )
    report = {
        "protocol_id": value["protocol_id"],
        "result_root": str(roots["root"].resolve()),
        "executor_checkpoint_sha256": binding["executor_checkpoint_sha256"],
        "bound_executor_training_environment_steps_E": 1_000_000,
        "R31_gate_remains_failed": True,
        "R32_gate_passed": True,
        "bootstrap": bootstrap,
        "alignment_acquisition": acquisition,
        "alignment_return": return_phase,
        "completed_preparation_commands": completed,
        "target_preparation_commands": 36_000,
        "completed_preparation_environment_steps": completed * 100,
        "target_preparation_environment_steps": 3_600_000,
        "preparation_summary_exists": summary is not None,
        "ready_for_hidden_goal_evaluation": ready,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def _require_complete_preparation() -> None:
    report = status()
    if not report["ready_for_hidden_goal_evaluation"]:
        raise RuntimeError(
            "R33 hidden-goal evaluation is locked until all 36,000 preparation "
            "commands and the matching preparation summary are complete"
        )


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else None
    if command == "status":
        status()
        return
    if command == "smoke":
        raise RuntimeError(
            "R33 has no smoke route; run the frozen full preparation directly"
        )
    configure()
    if command in {
        "freeze-goals",
        "evaluate",
        "summarize-existing",
        "evaluate-supplied-goal4",
    }:
        _require_complete_preparation()
    point1_transfer.main()


if __name__ == "__main__":
    main()
