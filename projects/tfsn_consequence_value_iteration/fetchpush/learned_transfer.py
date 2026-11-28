#!/usr/bin/env python3
"""R25 FetchPush TF-SN entry point bound to a gate-passed learned executor."""

from __future__ import annotations

import json
from pathlib import Path

from . import point1_transfer
from .learned_executor import (
    artifact_paths,
    load_executor_record,
    protocol as executor_protocol,
    sha256,
)
from .learned_executor_inference import executor_from_record, repair_protocol


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TRANSFER_PROTOCOL_PATH = HERE / "LEARNED_TRANSFER_PROTOCOL.json"


def resolve(relative: str) -> Path:
    return (ROOT / relative).resolve()


def transfer_protocol() -> dict:
    value = json.loads(TRANSFER_PROTOCOL_PATH.read_text())
    reference = resolve(value["method_reference"])
    parent = resolve(value["parent_scripted_protocol"])
    executor = resolve(value["executor_protocol"])
    inference_repair = resolve(value["executor_inference_repair_protocol"])
    checks = {
        "method_reference": sha256(reference) == value["method_reference_sha256"],
        "parent_protocol": sha256(parent)
        == value["parent_scripted_protocol_sha256"],
        "executor_protocol": sha256(executor)
        == value["executor_protocol_sha256"],
        "executor_inference_repair_protocol": sha256(inference_repair)
        == value["executor_inference_repair_protocol_sha256"],
        "entry_point": sha256(resolve(value["implementation"]["entry_point"]))
        == value["implementation"]["entry_point_sha256"],
        "shared_transfer_runner": sha256(
            resolve(value["implementation"]["shared_transfer_runner"])
        ) == value["implementation"]["shared_transfer_runner_sha256"],
        "executor_runtime": sha256(
            resolve(value["implementation"]["executor_runtime"])
        ) == value["implementation"]["executor_runtime_sha256"],
        "executor_inference_loader": sha256(
            resolve(value["implementation"]["executor_inference_loader"])
        ) == value["implementation"]["executor_inference_loader_sha256"],
        "method_revision": value["method_revision"]
        == "fetchpush_learned_td3_her_executor_transfer_r25",
        "result_variant": value["result_variant"]
        == "learned_td3_her_transfer_r25",
        "new_result_directory": value["result_variant"] != "point1_transfer_r17",
        "no_scripted_artifact_reuse": not bool(
            value["reuse_scripted_r17_artifacts"]
        ),
        "fixed_command_duration": int(value["fixed_command_duration"]) == 100,
        "fixed_preparation_commands": int(value["preparation_commands_full"])
        == 36_000,
        "fixed_preparation_steps": (
            int(value["preparation_commands_full"])
            * int(value["fixed_command_duration"])
            == 3_600_000
        ),
        "zero_task_updates": int(value["task_gradient_updates"]) == 0,
        "same_mega_clean_run_budget": int(
            value["mega_fetchpush_environment_steps_if_no_restarts"]
        ) == int(value["comparison_total_primary_environment_steps_if_no_restarts"])
        == 6_600_000,
        "actual_budget_formula": value[
            "comparison_total_primary_environment_steps_formula"
        ] == "E + 3600000",
        "no_efficiency_claim": not bool(
            value["fetchpush_efficiency_claim_permitted"]
        ),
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
        raise RuntimeError(f"learned transfer protocol changed: {failed}")
    return value


def executor_binding() -> tuple[dict, dict]:
    executor_value = executor_protocol()
    repair_value = repair_protocol()
    paths = artifact_paths(executor_value)
    record = load_executor_record(executor_value)
    if not paths["gate"].is_file():
        raise RuntimeError("learned executor gate is missing")
    gate = json.loads(paths["gate"].read_text())
    screen = json.loads(Path(gate["screen"]).read_text())
    repair_audit = screen.get("inference_loader_repair", {})
    checks = {
        "gate_passed": bool(gate.get("passed")),
        "gate_action": gate.get("next_action")
        == "bind_executor_and_rebuild_all_3600000_TF_SN_preparation_steps",
        "same_checkpoint": gate.get("executor_checkpoint_sha256")
        == record["checkpoint_sha256"],
        "same_executor_protocol": gate.get("protocol_sha256")
        == sha256(HERE / "LEARNED_EXECUTOR_PROTOCOL.json"),
        "exact_final_checkpoint_training_budget": int(
            gate.get("final_checkpoint_training_environment_steps", -1)
        ) == 3_000_000,
        "exact_screen_budget": int(gate.get("screen_environment_steps", -1))
        == 51_200,
        "inference_loader_equivalence_passed": bool(repair_audit.get("passed")),
        "same_inference_repair_protocol": repair_audit.get(
            "repair_protocol_sha256"
        ) == sha256(HERE / "LEARNED_EXECUTOR_INFERENCE_REPAIR_R24.json"),
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"learned executor may not be bound: {failed}")
    binding = {
        "executor_type": record["executor_type"],
        "executor_checkpoint": record["checkpoint"],
        "executor_checkpoint_sha256": record["checkpoint_sha256"],
        "executor_training_environment_steps": int(
            record["executor_training_environment_steps"]
        ),
        "final_checkpoint_training_environment_steps": int(
            record["final_checkpoint_training_environment_steps"]
        ),
        "executor_training_gradient_updates": int(
            record["executor_training_gradient_batches"]
        ),
        "screen_environment_steps": int(gate["screen_environment_steps"]),
        "screen_bank_sha256": gate["screen_bank_sha256"],
        "gate": str(paths["gate"].resolve()),
        "gate_sha256": sha256(paths["gate"]),
        "goal_plane_z_m": float(record["goal_plane_z_m"]),
        "transfer_protocol": str(TRANSFER_PROTOCOL_PATH.resolve()),
        "transfer_protocol_sha256": sha256(TRANSFER_PROTOCOL_PATH),
        "executor_protocol": str(
            (HERE / "LEARNED_EXECUTOR_PROTOCOL.json").resolve()
        ),
        "executor_protocol_sha256": sha256(
            HERE / "LEARNED_EXECUTOR_PROTOCOL.json"
        ),
        "executor_inference_repair_protocol": str(
            (HERE / "LEARNED_EXECUTOR_INFERENCE_REPAIR_R24.json").resolve()
        ),
        "executor_inference_repair_protocol_sha256": sha256(
            HERE / "LEARNED_EXECUTOR_INFERENCE_REPAIR_R24.json"
        ),
        "executor_inference_loader_sha256": repair_value[
            "implementation_sha256"
        ],
        "inference_loader_policy_state_dict_exact": bool(
            repair_audit["policy_state_dict_exact"]
        ),
        "inference_loader_deterministic_action_maximum_absolute_difference": float(
            repair_audit["deterministic_action_maximum_absolute_difference"]
        ),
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
