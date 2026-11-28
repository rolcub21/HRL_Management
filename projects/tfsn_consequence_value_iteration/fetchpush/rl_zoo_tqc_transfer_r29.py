#!/usr/bin/env python3
"""R29 TF-SN entry point bound to a gate-passed R28 RL Zoo executor."""

from __future__ import annotations

import json
from pathlib import Path

from . import point1_transfer
from .rl_zoo_tqc_executor_r28 import (
    PROTOCOL_PATH as EXECUTOR_PROTOCOL_PATH,
    artifact_paths,
    executor_from_record,
    load_executor_record,
    protocol as executor_protocol,
    sha256,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TRANSFER_PROTOCOL_PATH = HERE / "RL_ZOO_TQC_TRANSFER_PROTOCOL_R29.json"


def resolve(relative: str) -> Path:
    return (ROOT / relative).resolve()


def transfer_protocol() -> dict:
    value = json.loads(TRANSFER_PROTOCOL_PATH.read_text())
    reference = resolve(value["method_reference"])
    parent = resolve(value["parent_scripted_protocol"])
    executor = resolve(value["executor_protocol"])
    implementation = value["implementation"]
    checks = {
        "method_reference": sha256(reference) == value["method_reference_sha256"],
        "parent_protocol": sha256(parent)
        == value["parent_scripted_protocol_sha256"],
        "executor_protocol": sha256(executor)
        == value["executor_protocol_sha256"],
        "entry_point": sha256(resolve(implementation["entry_point"]))
        == implementation["entry_point_sha256"],
        "shared_transfer_runner": sha256(
            resolve(implementation["shared_transfer_runner"])
        )
        == implementation["shared_transfer_runner_sha256"],
        "executor_runtime": sha256(resolve(implementation["executor_runtime"]))
        == implementation["executor_runtime_sha256"],
        "method_revision": value["method_revision"]
        == "fetchpush_rl_zoo_tqc_her_executor_transfer_r29",
        "result_variant": value["result_variant"]
        == "rl_zoo_tqc_her_transfer_r29",
        "new_result_directory": value["result_variant"] != "point1_transfer_r17",
        "no_scripted_artifact_reuse": not bool(value["reuse_scripted_r17_artifacts"]),
        "fixed_command_duration": int(value["fixed_command_duration"]) == 100,
        "fixed_preparation_commands": int(value["preparation_commands_full"])
        == 36_000,
        "fixed_preparation_steps": int(value["preparation_commands_full"])
        * int(value["fixed_command_duration"])
        == 3_600_000,
        "zero_task_updates": int(value["task_gradient_updates"]) == 0,
        "final_executor_E": int(
            value["required_final_executor_training_environment_steps_E"]
        )
        == 1_000_000,
        "primary_total": int(value["comparison_total_primary_environment_steps"])
        == 4_600_000,
        "same_mega_budget": int(value["mega_fetchpush_primary_environment_steps"])
        == 4_600_000,
        "actual_budget_formula": value["comparison_primary_formula"]
        == "E + 3600000 + 0_task_time_updates",
        "development_only": value["superseded_budget_treatment"]
        == "appendix_development_log_not_primary_E",
        "no_efficiency_claim": not bool(value["fetchpush_efficiency_claim_permitted"]),
    }
    parent_value = json.loads(parent.read_text())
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
    checks["r17_method_constants_preserved"] = all(
        value[name] == parent_value[name] for name in inherited
    )
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R29 transfer protocol changed: {failed}")
    return value


def executor_binding() -> tuple[dict, dict]:
    value = executor_protocol()
    paths = artifact_paths(value)
    record = load_executor_record(value)
    if not paths["candidate_gate"].is_file():
        raise RuntimeError("R28 candidate gate is missing")
    gate = json.loads(paths["candidate_gate"].read_text())
    screen = json.loads(Path(gate["candidate_screen"]).read_text())
    checks = {
        "gate_passed": bool(gate.get("passed")),
        "gate_action": gate.get("next_action")
        == "bind_R28_and_rebuild_all_3600000_TF_SN_preparation_steps",
        "same_checkpoint": gate.get("executor_checkpoint_sha256")
        == record["checkpoint_sha256"],
        "same_executor_protocol": gate.get("protocol_sha256")
        == sha256(EXECUTOR_PROTOCOL_PATH),
        "exact_final_executor_E": int(
            gate.get("final_used_executor_training_environment_steps_E", -1)
        )
        == 1_000_000,
        "exact_screen_budget": int(gate.get("screen_environment_steps", -1))
        == 51_200,
        "positive_control_passed": bool(record["positive_control_passed"]),
        "inference_loader_equivalence": bool(
            screen["inference_loader_equivalence"]["passed"]
        ),
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R28 executor may not be bound to R29: {failed}")
    binding = {
        "executor_type": record["executor_type"],
        "executor_checkpoint": record["checkpoint"],
        "executor_checkpoint_sha256": record["checkpoint_sha256"],
        "executor_training_environment_steps": int(
            record["final_used_executor_training_environment_steps_E"]
        ),
        "final_checkpoint_training_environment_steps": int(
            record["final_checkpoint_training_environment_steps"]
        ),
        "executor_training_gradient_updates": int(
            record["final_checkpoint_gradient_updates"]
        ),
        "executor_diagnostic_evaluation_environment_steps": int(
            record["diagnostic_evaluation"]["environment_steps"]
        ),
        "screen_environment_steps": int(gate["screen_environment_steps"]),
        "positive_control_environment_steps": 51_200,
        "screen_bank_sha256": gate["screen_bank_sha256"],
        "gate": str(paths["candidate_gate"].resolve()),
        "gate_sha256": sha256(paths["candidate_gate"]),
        "goal_plane_z_m": float(record["goal_plane_z_m"]),
        "transfer_protocol": str(TRANSFER_PROTOCOL_PATH.resolve()),
        "transfer_protocol_sha256": sha256(TRANSFER_PROTOCOL_PATH),
        "executor_protocol": str(EXECUTOR_PROTOCOL_PATH.resolve()),
        "executor_protocol_sha256": sha256(EXECUTOR_PROTOCOL_PATH),
        "inference_loader_policy_state_dict_exact": bool(
            screen["inference_loader_equivalence"]["policy_state_dict_exact"]
        ),
        "inference_loader_deterministic_action_maximum_absolute_difference": float(
            screen["inference_loader_equivalence"][
                "deterministic_action_maximum_absolute_difference"
            ]
        ),
        "r22_training_environment_steps_development_only": 3_000_000,
        "r26_control_screen_environment_steps_development_only": 102_400,
        "literal_reward_free_claim": False,
        "reward_free_with_respect_to_downstream_hidden_task": True,
    }
    return binding, record


def configure() -> dict:
    value = transfer_protocol()
    binding, record = executor_binding()

    def factory(_task):
        return executor_from_record(record)

    point1_transfer.configure_external_transfer(
        protocol_value=value,
        method_reference=resolve(value["method_reference"]),
        method_revision=value["method_revision"],
        result_variant=value["result_variant"],
        executor_factory=factory,
        executor_binding=binding,
    )
    return binding


def main() -> None:
    configure()
    point1_transfer.main()


if __name__ == "__main__":
    main()
