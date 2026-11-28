#!/usr/bin/env python3
"""Frozen R28 RL Zoo TQC+HER FetchPush executor pipeline.

R28 reuses the hash-pinned R26 implementation machinery but owns a new
protocol, fresh seeds and artifact root.  Its scripted sanity control stops
acting after first reaching each command goal; the learned candidate does not.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.fetch.hidden_goal.runtime import make_executor

from . import rl_zoo_tqc_executor as base


HERE = Path(__file__).resolve().parent
PROTOCOL_PATH = HERE / "RL_ZOO_TQC_EXECUTOR_PROTOCOL_R28.json"
TASK = base.TASK
sha256 = base.sha256


def protocol() -> dict:
    value = base.load_json(PROTOCOL_PATH)
    reference = base.resolve(value["method_reference"])
    config = base.resolve(value["public_recipe"]["frozen_execution_config"])
    implementation = value["implementation"]
    checks = {
        "reference_hash": sha256(reference) == value["method_reference_sha256"],
        "config_hash": sha256(config)
        == value["public_recipe"]["frozen_execution_config_sha256"],
        "runner_hash": sha256(base.resolve(implementation["runner"]))
        == implementation["runner_sha256"],
        "shared_runner_hash": sha256(base.resolve(implementation["shared_runner"]))
        == implementation["shared_runner_sha256"],
        "screen_metric_helper_hash": sha256(
            base.resolve(implementation["screen_metric_helper"])
        )
        == implementation["screen_metric_helper_sha256"],
        "protocol_id": value["protocol_id"]
        == "fetchpush_rl_zoo_tqc_her_executor_r28",
        "environment": value["environment_contract"]["environment"]
        == "FetchPush-v4",
        "only_environment_diff": value["public_recipe"]["only_recipe_diff"]
        == {
            "field": "environment_key",
            "from": "FetchPush-v1",
            "to": "FetchPush-v4",
        },
        "one_million_training_steps": int(
            value["executor_training"]["environment_steps"]
        )
        == 1_000_000,
        "native_training_horizon": int(
            value["executor_training"]["native_max_episode_steps"]
        )
        == 50,
        "no_normalization": not bool(
            value["public_recipe"]["normalization_enabled"]
        ),
        "no_added_action_noise": not bool(
            value["public_recipe"]["action_noise_added"]
        ),
        "fresh_r28_screen_seeds": int(value["chained_screen"]["start_seed"])
        == 20_041_001
        and int(value["chained_screen"]["goal_seed"]) == 20_042_001,
        "fresh_r28_training_seed": int(
            value["executor_training"]["training_seed"]
        )
        == 20_040_001,
        "screen_steps": int(
            value["chained_screen"]["environment_steps_per_controller"]
        )
        == 51_200,
        "candidate_absolute_floor": float(
            value["chained_screen"]["candidate_gate"][
                "minimum_first_command_goal_success_rate"
            ]
        )
        == 0.8,
        "candidate_second_no_worse": float(
            value["chained_screen"]["candidate_gate"][
                "minimum_second_to_first_success_rate_ratio"
            ]
        )
        == 1.0,
        "candidate_catastrophe_gate": float(
            value["chained_screen"]["candidate_gate"][
                "maximum_catastrophic_chain_rate"
            ]
        )
        == 0.05,
        "success_latched_control": value["chained_screen"]["positive_control"][
            "controller"
        ]
        == "success_latched_scripted_R17_PushExecutor",
        "control_radius": float(
            value["chained_screen"]["positive_control"]["success_latch_radius_m"]
        )
        == 0.05,
        "control_all_steps_counted": bool(
            value["chained_screen"]["positive_control"][
                "all_100_primitive_steps_executed_and_counted"
            ]
        ),
        "control_precedes_training": bool(
            value["chained_screen"]["positive_control"][
                "must_pass_before_executor_training"
            ]
        ),
        "full_preparation": int(value["tfsn_handoff"]["preparation_commands"])
        == 36_000
        and int(value["tfsn_handoff"]["preparation_environment_steps"])
        == 3_600_000,
        "zero_task_updates": int(
            value["tfsn_handoff"]["task_time_gradient_updates"]
        )
        == 0,
        "primary_total": int(
            value["comparison_budget"]["total_primary_environment_steps"]
        )
        == 4_600_000,
        "development_not_primary": value["comparison_budget"][
            "superseded_or_interrupted_attempts"
        ]
        == "appendix_development_log_not_primary_E",
        "mega_same_budget": int(
            value["comparison_budget"]["mega_fetchpush_primary_environment_steps"]
        )
        == 4_600_000,
        "no_efficiency_claim": not bool(
            value["comparison_budget"]["fetchpush_efficiency_claim_permitted"]
        ),
    }
    config_mapping = base.yaml.safe_load(config.read_text())
    checks["single_v4_recipe"] = set(config_mapping) == {"FetchPush-v4"}
    checks["exact_recipe_values"] = (
        config_mapping.get("FetchPush-v4") == base._expected_recipe(value)
    )
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R28 protocol invariants failed: {failed}")
    return value


def _install_r28() -> None:
    """Point the shared implementation at R28 for this process."""
    base.PROTOCOL_PATH = PROTOCOL_PATH
    base.protocol = protocol


class SuccessLatchedScriptedPushExecutor:
    """Zero actions after first entering the command's native success ball."""

    def __init__(self, success_radius_m: float = 0.05) -> None:
        self.inner = make_executor(TASK)
        self.success_radius_m = float(success_radius_m)
        self.target = np.zeros(3, dtype=np.float64)
        self.latched = False

    def set_target(self, view, target: np.ndarray) -> None:
        raw = np.asarray(target, dtype=np.float64).reshape(-1)
        if raw.size != 3:
            raise ValueError("R28 positive-control target must contain XYZ")
        self.target = raw.copy()
        self.latched = False
        self.inner.set_target(view, raw)

    def act(self, view) -> np.ndarray:
        achieved = np.asarray(view.achieved_goal, dtype=np.float64).reshape(3)
        if np.linalg.norm(achieved - self.target) <= self.success_radius_m:
            self.latched = True
        if self.latched:
            return np.zeros(4, dtype=np.float32)
        return np.asarray(self.inner.act(view), dtype=np.float32).reshape(4)


def artifact_paths(value: dict | None = None) -> dict[str, Path]:
    _install_r28()
    return base.artifact_paths(protocol() if value is None else value)


def audit() -> dict:
    _install_r28()
    return base.audit()


def freeze_screen_bank() -> dict:
    _install_r28()
    return base.freeze_screen_bank()


def verify_screen_bank(value: dict | None = None) -> dict:
    _install_r28()
    return base.verify_screen_bank(protocol() if value is None else value)


def screen_positive_control() -> dict:
    _install_r28()
    value = protocol()
    paths = base.artifact_paths(value)
    if paths["attempts"].exists() or paths["checkpoint"].exists():
        raise RuntimeError("positive control must be completed before R28 training")
    radius = float(
        value["chained_screen"]["positive_control"]["success_latch_radius_m"]
    )
    return base._screen_controller(
        controller_label="success_latched_scripted_R17_positive_control",
        controller_factory=lambda: SuccessLatchedScriptedPushExecutor(radius),
        output=paths["control_screen"],
        deterministic=True,
    )


def gate_positive_control() -> dict:
    _install_r28()
    value = protocol()
    paths = base.artifact_paths(value)
    manifest = base.verify_screen_bank(value)
    if not paths["control_screen"].is_file():
        raise RuntimeError("run the R28 success-latched positive control first")
    screen = base.load_json(paths["control_screen"])
    config = value["chained_screen"]["positive_control"]
    checks = {
        "same_frozen_bank": screen["screen_bank_sha256"] == manifest["bank_sha256"],
        "success_latched_controller": screen["controller"]
        == "success_latched_scripted_R17_positive_control",
        "first_command_sanity": float(screen["first_command_goal_success_rate"])
        >= float(config["minimum_first_command_goal_success_rate"]),
        "second_command_sanity": float(screen["second_command_goal_success_rate"])
        >= float(config["minimum_second_command_goal_success_rate"]),
        "catastrophe_sanity": float(screen["catastrophic_chain_rate"])
        <= float(config["maximum_catastrophic_chain_rate"]),
        "exact_interaction_budget": int(screen["screen_environment_steps"])
        == int(value["chained_screen"]["environment_steps_per_controller"]),
        "no_evaluation_goals": not bool(screen["evaluation_goal_bank_accessed"]),
        "no_hidden_reward": not bool(screen["hidden_task_reward_used"]),
    }
    passed = all(checks.values())
    payload = {
        "schema_version": 1,
        "protocol_id": value["protocol_id"],
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "control_screen": str(paths["control_screen"].resolve()),
        "control_screen_sha256": sha256(paths["control_screen"]),
        "screen_bank_sha256": manifest["bank_sha256"],
        "thresholds_frozen_before_executor_training": {
            key: config[key]
            for key in (
                "minimum_first_command_goal_success_rate",
                "minimum_second_command_goal_success_rate",
                "maximum_catastrophic_chain_rate",
            )
        },
        "checks": checks,
        "passed": passed,
        "next_action": (
            "train_final_R28_executor_without_changing_recipe_or_bank"
            if passed
            else "stop_without_executor_training_and_do_not_redraw_R28_bank"
        ),
    }
    base.atomic_json(paths["control_gate"], payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def verify_positive_control_gate(value: dict | None = None) -> dict:
    _install_r28()
    value = protocol() if value is None else value
    paths = base.artifact_paths(value)
    if not paths["control_gate"].is_file():
        raise RuntimeError("R28 success-latched positive-control gate is missing")
    gate = base.load_json(paths["control_gate"])
    checks = {
        "protocol": gate["protocol_sha256"] == sha256(PROTOCOL_PATH),
        "protocol_id": gate["protocol_id"] == value["protocol_id"],
        "passed": bool(gate["passed"]),
        "screen_hash": gate["control_screen_sha256"]
        == sha256(paths["control_screen"]),
        "bank_hash": gate["screen_bank_sha256"]
        == base.verify_screen_bank(value)["bank_sha256"],
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R28 positive-control preflight failed: {failed}")
    return gate


def train(device: str) -> dict:
    _install_r28()
    record = base.train(device)
    # The shared frozen R26 runner used a revision-specific descriptive key.
    # Normalize that label before the R28 record becomes the public artifact.
    if "all_r26_attempt_records" in record:
        record["all_r28_attempt_records"] = record.pop("all_r26_attempt_records")
        base.atomic_json(base.artifact_paths(protocol())["executor"], record)
    return record


def load_executor_record(value: dict | None = None) -> dict:
    _install_r28()
    return base.load_executor_record(protocol() if value is None else value)


TQCPushExecutor = base.TQCPushExecutor


def executor_from_record(record: dict | None = None) -> TQCPushExecutor:
    _install_r28()
    return TQCPushExecutor(load_executor_record() if record is None else record)


def screen_candidate() -> dict:
    _install_r28()
    value = protocol()
    paths = base.artifact_paths(value)
    verify_positive_control_gate(value)
    record = load_executor_record(value)
    equivalence = base.audit_inference_equivalence(Path(record["checkpoint"]))
    report = base._screen_controller(
        controller_label="final_R28_RL_Zoo_TQC_HER_executor",
        controller_factory=lambda: executor_from_record(record),
        output=paths["candidate_screen"],
        deterministic=True,
    )
    if "inference_loader_equivalence" not in report:
        report["inference_loader_equivalence"] = equivalence
        report["executor_checkpoint"] = record["checkpoint"]
        report["executor_checkpoint_sha256"] = record["checkpoint_sha256"]
        base.atomic_json(paths["candidate_screen"], report)
    print(json.dumps(base._screen_summary(report), indent=2, sort_keys=True))
    return report


def gate_candidate() -> dict:
    _install_r28()
    value = protocol()
    paths = base.artifact_paths(value)
    manifest = base.verify_screen_bank(value)
    record = load_executor_record(value)
    if not paths["candidate_screen"].is_file():
        raise RuntimeError("run the R28 candidate chained screen first")
    screen = base.load_json(paths["candidate_screen"])
    config = value["chained_screen"]["candidate_gate"]
    first = float(screen["first_command_goal_success_rate"])
    second = float(screen["second_command_goal_success_rate"])
    catastrophe = float(screen["catastrophic_chain_rate"])
    checks = {
        "first_command_at_least_absolute_floor": first
        >= float(config["minimum_first_command_goal_success_rate"]),
        "second_command_no_worse_than_first": second >= first,
        "catastrophic_chain_rate_at_most_maximum": catastrophe
        <= float(config["maximum_catastrophic_chain_rate"]),
        "same_frozen_bank": screen["screen_bank_sha256"]
        == manifest["bank_sha256"],
        "same_final_checkpoint": screen["executor_checkpoint_sha256"]
        == record["checkpoint_sha256"],
        "exact_training_budget": int(
            record["final_checkpoint_training_environment_steps"]
        )
        == 1_000_000,
        "exact_screen_budget": int(screen["screen_environment_steps"]) == 51_200,
        "final_checkpoint_only": record["eligible_checkpoint"]
        == value["executor_training"]["eligible_checkpoint"],
        "inference_loader_equivalence": bool(
            screen["inference_loader_equivalence"]["passed"]
        ),
        "positive_control_passed": bool(
            verify_positive_control_gate(value)["passed"]
        ),
        "no_evaluation_goals": not bool(screen["evaluation_goal_bank_accessed"]),
        "no_hidden_reward": not bool(screen["hidden_task_reward_used"]),
    }
    passed = all(checks.values())
    payload = {
        "schema_version": 1,
        "protocol_id": value["protocol_id"],
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "executor_record": str(paths["executor"].resolve()),
        "executor_record_sha256": sha256(paths["executor"]),
        "executor_checkpoint": record["checkpoint"],
        "executor_checkpoint_sha256": record["checkpoint_sha256"],
        "final_used_executor_training_environment_steps_E": int(
            record["final_used_executor_training_environment_steps_E"]
        ),
        "candidate_screen": str(paths["candidate_screen"].resolve()),
        "candidate_screen_sha256": sha256(paths["candidate_screen"]),
        "screen_bank_sha256": manifest["bank_sha256"],
        "screen_environment_steps": int(screen["screen_environment_steps"]),
        "thresholds_frozen_before_executor_training": config,
        "candidate": {
            "first_command_goal_success_rate": first,
            "second_command_goal_success_rate": second,
            "second_to_first_success_rate_ratio": (
                second / first if first > 0.0 else None
            ),
            "lost_block_chain_rate": float(screen["lost_block_chain_rate"]),
            "stuck_against_gripper_chain_rate": float(
                screen["stuck_against_gripper_chain_rate"]
            ),
            "catastrophic_chain_rate": catastrophe,
        },
        "checks": checks,
        "passed": passed,
        "next_action": (
            "bind_R28_and_rebuild_all_3600000_TF_SN_preparation_steps"
            if passed
            else "stop_without_TF_SN_preparation_or_hidden_goal_evaluation"
        ),
        "primary_budget_if_bound": {
            "executor_training_E": 1_000_000,
            "tfsn_preparation": 3_600_000,
            "task_time_updates": 0,
            "total": 4_600_000,
        },
        "r22_training_steps_disclosed_as_development_not_primary_E": 3_000_000,
        "r26_control_screen_steps_disclosed_as_development_not_primary_E": 102_400,
    }
    base.atomic_json(paths["candidate_gate"], payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def status() -> dict:
    _install_r28()
    value = protocol()
    paths = base.artifact_paths(value)
    report = {
        "protocol_id": value["protocol_id"],
        "screen_bank_frozen": paths["bank"].is_file()
        and paths["bank_manifest"].is_file(),
        "positive_control_screen_exists": paths["control_screen"].is_file(),
        "positive_control_gate_exists": paths["control_gate"].is_file(),
        "positive_control_passed": (
            bool(base.load_json(paths["control_gate"])["passed"])
            if paths["control_gate"].is_file()
            else False
        ),
        "training_attempts": len(base._attempt_metadata(paths)),
        "executor_record_exists": paths["executor"].is_file(),
        "candidate_screen_exists": paths["candidate_screen"].is_file(),
        "candidate_gate_exists": paths["candidate_gate"].is_file(),
        "candidate_passed": (
            bool(base.load_json(paths["candidate_gate"])["passed"])
            if paths["candidate_gate"].is_file()
            else False
        ),
        "primary_E_if_final_executor_is_bound": 1_000_000,
        "r22_and_r26_are_development_not_primary_E": True,
        "parallel_with_antmaze_permitted": True,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=(
            "audit",
            "freeze-screen-bank",
            "screen-positive-control",
            "gate-positive-control",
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
        "freeze-screen-bank": freeze_screen_bank,
        "screen-positive-control": screen_positive_control,
        "gate-positive-control": gate_positive_control,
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
