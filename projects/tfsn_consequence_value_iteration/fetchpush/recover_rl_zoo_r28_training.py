#!/usr/bin/env python3
"""Finalize a completed R28 training run after the metadata-only crash.

R28 attempt 2 completed its one-million-step RL Zoo subprocess and wrote the
final checkpoint, but the frozen runner then tried to cast SB3's serialized
``ConstantSchedule`` to ``float``.  This utility does not train or step an
environment.  It validates the original frozen protocol and completed
checkpoint, records the loader representation explicitly, and promotes that
checkpoint using the same audits as the frozen runner.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

from . import rl_zoo_tqc_executor_r28 as r28


HERE = Path(__file__).resolve().parent
RECOVERY_SCRIPT = Path(__file__).resolve()


def _constant_schedule_audit(schedule, expected: float) -> dict:
    points = (1.0, 0.5, 0.0)
    if callable(schedule):
        values = [float(schedule(point)) for point in points]
    else:
        values = [float(schedule)] * len(points)
    if not all(np.isfinite(value) for value in values):
        raise RuntimeError(f"non-finite learning-rate schedule: {values}")
    if not all(np.isclose(value, expected, rtol=0.0, atol=1e-12) for value in values):
        raise RuntimeError(
            f"checkpoint learning-rate schedule {values} does not equal {expected}"
        )
    return {
        "serialized_type": f"{type(schedule).__module__}.{type(schedule).__qualname__}",
        "serialized_repr": repr(schedule),
        "progress_remaining": list(points),
        "values": values,
        "constant_value": values[0],
    }


def _stored_checkpoint_data(checkpoint: Path) -> dict:
    from stable_baselines3.common.save_util import load_from_zip_file

    data, _params, _variables = load_from_zip_file(str(checkpoint), device="cpu")
    return data


def _model_contract(checkpoint: Path, model, value: dict) -> tuple[dict, dict]:
    stored = _stored_checkpoint_data(checkpoint)
    expected_lr = float(
        value["public_recipe"]["explicit_hyperparameters"]["learning_rate"]
    )
    schedule_audit = _constant_schedule_audit(stored["learning_rate"], expected_lr)
    contract = {
        "learning_rate": schedule_audit["constant_value"],
        "buffer_size": int(stored["buffer_size"]),
        "learning_starts": int(stored["learning_starts"]),
        "batch_size": int(stored["batch_size"]),
        "tau": float(stored["tau"]),
        "gamma": float(stored["gamma"]),
        "gradient_steps": int(stored["gradient_steps"]),
        "ent_coef": str(stored["ent_coef"]),
        "target_update_interval": int(stored["target_update_interval"]),
        "target_entropy": str(stored["target_entropy"]),
        "top_quantiles_to_drop_per_net": int(
            stored["top_quantiles_to_drop_per_net"]
        ),
        "use_sde": bool(stored["use_sde"]),
        "n_steps": int(stored["n_steps"]),
        "normalize": model.get_vec_normalize_env() is not None,
    }
    return contract, schedule_audit


def recover(attempt_index: int = 2, *, device: str = "cpu") -> dict:
    r28._install_r28()
    base = r28.base
    value = r28.protocol()
    base.audit()
    manifest = r28.verify_screen_bank(value)
    control_gate = r28.verify_positive_control_gate(value)
    paths = base.artifact_paths(value)

    if paths["executor"].is_file():
        record = r28.load_executor_record(value)
        if int(record["training_attempt"]) != int(attempt_index):
            raise RuntimeError("existing executor record belongs to another attempt")
        print(json.dumps(record, indent=2, sort_keys=True))
        return record
    if paths["candidate_screen"].exists() or paths["candidate_gate"].exists():
        raise RuntimeError("candidate screening exists before executor recovery")

    paths["training_lock"].parent.mkdir(parents=True, exist_ok=True)
    lock = paths["training_lock"].open("a+")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        lock.close()
        raise RuntimeError("another R28 training/finalization process is running") from error

    try:
        attempt_dir = paths["attempts"] / f"attempt_{attempt_index:04d}"
        metadata_path = paths["attempts"] / f"attempt_{attempt_index:04d}.json"
        metadata = base.load_json(metadata_path)
        expected_steps = int(value["executor_training"]["environment_steps"])
        checks = {
            "attempt": int(metadata["attempt"]) == int(attempt_index),
            "protocol_id": metadata["protocol_id"] == value["protocol_id"],
            "protocol_hash": metadata["protocol_sha256"]
            == base.sha256(r28.PROTOCOL_PATH),
            "subprocess_succeeded": int(metadata.get("subprocess_returncode", -1)) == 0,
            "target_steps": int(metadata["target_training_environment_steps"])
            == expected_steps,
            "complete_monitor_steps": base._completed_monitor_steps(attempt_dir)
            == expected_steps,
            "metadata_only_failure": metadata.get("error_type") == "TypeError"
            or metadata.get("status") == "completed_final_checkpoint",
            "not_previously_primary": not bool(metadata.get("primary_budget_eligible"))
            or metadata.get("status") == "completed_final_checkpoint",
        }
        failed = sorted(name for name, passed in checks.items() if not passed)
        if failed:
            raise RuntimeError(f"R28 attempt is not recovery-eligible: {failed}")

        log_folder = attempt_dir / "rl_zoo_logs"
        final_models = sorted(log_folder.glob("tqc/FetchPush-v4_*/FetchPush-v4.zip"))
        if len(final_models) != 1:
            raise RuntimeError(f"expected one completed final model, found {final_models}")
        original_checkpoint = final_models[0]
        run_dir = original_checkpoint.parent
        saved_config = base._find_single(run_dir, "FetchPush-v4/config.yml")
        saved_recipe_audit = base._verify_saved_recipe(saved_config, value)

        model, env = base._load_final_training_model(original_checkpoint, device=device)
        try:
            training_steps = int(model.num_timesteps)
            gradient_updates = int(model._n_updates)
            model_contract, schedule_audit = _model_contract(
                original_checkpoint, model, value
            )
        finally:
            env.close()
        if training_steps != expected_steps:
            raise RuntimeError(
                f"checkpoint contains {training_steps}, not {expected_steps}, training steps"
            )

        diagnostic_evaluation = base._evaluation_interactions(run_dir)
        expected_eval_steps = int(
            value["executor_training"][
                "planned_diagnostic_evaluation_environment_steps"
            ]
        )
        if diagnostic_evaluation["environment_steps"] != expected_eval_steps:
            raise RuntimeError("unexpected diagnostic-evaluation interaction count")
        equivalence = base.audit_inference_equivalence(original_checkpoint)

        paths["checkpoint"].parent.mkdir(parents=True, exist_ok=True)
        if paths["checkpoint"].exists():
            if base.sha256(paths["checkpoint"]) != base.sha256(original_checkpoint):
                raise RuntimeError("existing promoted checkpoint differs from attempt 2")
        else:
            temporary = paths["checkpoint"].with_name(
                f".{paths['checkpoint'].name}.{os.getpid()}.tmp.zip"
            )
            shutil.copy2(original_checkpoint, temporary)
            os.replace(temporary, paths["checkpoint"])
        if base.sha256(paths["checkpoint"]) != base.sha256(original_checkpoint):
            raise RuntimeError("checkpoint changed during recovery promotion")

        reset_env = base.make_env(base.TASK, 50)
        try:
            initial_observation, _info = reset_env.reset(
                seed=int(value["executor_training"]["training_seed"])
            )
            goal_plane_z = float(initial_observation["desired_goal"][2])
        finally:
            reset_env.close()

        finalized = time.time()
        failed_finalization_time = float(metadata["finished_unix_time"])
        recovery_audit = {
            "reason": "post_training_metadata_float_cast_rejected_SB3_ConstantSchedule",
            "recovery_script": str(RECOVERY_SCRIPT),
            "recovery_script_sha256": base.sha256(RECOVERY_SCRIPT),
            "training_rerun": False,
            "additional_training_environment_steps": 0,
            "original_error_type": metadata.get("error_type"),
            "original_failed_finalization_unix_time": failed_finalization_time,
            "record_finalized_unix_time": finalized,
            "learning_rate_schedule_audit": schedule_audit,
            "stored_checkpoint_hyperparameters_used": True,
            "inspection_loader_buffer_size_override_excluded": True,
        }
        metadata.pop("error_type", None)
        metadata.update(
            {
                "status": "completed_final_checkpoint",
                "primary_budget_eligible": True,
                "training_environment_steps": training_steps,
                "gradient_updates": gradient_updates,
                "diagnostic_evaluation_environment_steps": diagnostic_evaluation[
                    "environment_steps"
                ],
                "original_checkpoint": str(original_checkpoint.resolve()),
                "original_checkpoint_sha256": base.sha256(original_checkpoint),
                "finished_unix_time": finalized,
                "post_training_finalization_recovery": recovery_audit,
            }
        )
        base.atomic_json(metadata_path, metadata)

        record = {
            "schema_version": 1,
            "protocol_id": value["protocol_id"],
            "protocol": str(r28.PROTOCOL_PATH.resolve()),
            "protocol_sha256": base.sha256(r28.PROTOCOL_PATH),
            "claim_level": value["claim_level"],
            "executor_type": "RL_Zoo_v2.7.0_SB3_Contrib_TQC_v2.7.1_with_HER",
            "checkpoint": str(paths["checkpoint"].resolve()),
            "checkpoint_sha256": base.sha256(paths["checkpoint"]),
            "eligible_checkpoint": value["executor_training"]["eligible_checkpoint"],
            "final_used_executor_training_environment_steps_E": training_steps,
            "final_checkpoint_training_environment_steps": training_steps,
            "final_checkpoint_gradient_updates": gradient_updates,
            "superseded_and_interrupted_attempts_budget_treatment": (
                "appendix_development_log_not_primary_E"
            ),
            "training_attempt": attempt_index,
            "training_attempt_record": str(metadata_path.resolve()),
            "training_attempt_record_sha256": base.sha256(metadata_path),
            "all_r28_attempt_records": base._attempt_metadata(paths),
            "rl_zoo_original_checkpoint": str(original_checkpoint.resolve()),
            "rl_zoo_original_checkpoint_sha256": base.sha256(original_checkpoint),
            "rl_zoo_saved_recipe_audit": saved_recipe_audit,
            "effective_model_contract": model_contract,
            "post_training_finalization_recovery": recovery_audit,
            "diagnostic_evaluation": diagnostic_evaluation,
            "diagnostic_evaluation_checkpoint_selection_used": False,
            "inference_loader_equivalence": equivalence,
            "training_seed": int(value["executor_training"]["training_seed"]),
            "goal_plane_z_m": goal_plane_z,
            "screen_bank": str(paths["bank"].resolve()),
            "screen_bank_sha256": manifest["bank_sha256"],
            "positive_control_gate": str(paths["control_gate"].resolve()),
            "positive_control_gate_sha256": base.sha256(paths["control_gate"]),
            "positive_control_passed": bool(control_gate["passed"]),
            "package_versions": base.package_versions(),
            "wall_clock_seconds": failed_finalization_time
            - float(metadata["started_unix_time"]),
            "generic_goal_achievement_signal_used": True,
            "hindsight_relabelled_goal_achievement_signal_used": True,
            "literal_reward_free_claim": False,
            "reward_free_with_respect_to_downstream_hidden_task": True,
            "evaluation_goal_bank_accessed": False,
            "hidden_task_reward_used": False,
        }
        base.atomic_json(paths["executor"], record)
        print(json.dumps(record, indent=2, sort_keys=True))
        return record
    finally:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", type=int, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    recover(args.attempt, device=args.device)


if __name__ == "__main__":
    main()
