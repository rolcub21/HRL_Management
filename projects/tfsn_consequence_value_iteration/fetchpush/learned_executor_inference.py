#!/usr/bin/env python3
"""Inference-only loader repair for the frozen R22 FetchPush executor.

The R22 checkpoint was trained with ``HerReplayBuffer``.  Stable-Baselines3
therefore requires an environment while reconstructing the model, even for
prediction.  This module replaces only the unused inference replay buffer with
a one-slot ``DictReplayBuffer`` and audits exact actor/action equivalence before
the frozen chained screen runs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.fetch.hidden_goal.runtime import get_task, make_env

from . import learned_executor as base


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REPAIR_PROTOCOL_PATH = HERE / "LEARNED_EXECUTOR_INFERENCE_REPAIR_R24.json"


def resolve(relative: str) -> Path:
    return (ROOT / relative).resolve()


def repair_protocol() -> dict:
    value = json.loads(REPAIR_PROTOCOL_PATH.read_text())
    checks = {
        "parent_executor_protocol": base.sha256(
            resolve(value["parent_executor_protocol"])
        )
        == value["parent_executor_protocol_sha256"],
        "executor_record": base.sha256(resolve(value["executor_record"]))
        == value["executor_record_sha256"],
        "executor_checkpoint": base.sha256(resolve(value["executor_checkpoint"]))
        == value["executor_checkpoint_sha256"],
        "screen_bank": base.sha256(resolve(value["screen_bank"]))
        == value["screen_bank_sha256"],
        "implementation": base.sha256(resolve(value["implementation"]))
        == value["implementation_sha256"],
        "inference_only": value["scope"] == "inference_deserialization_only",
        "actor_unchanged": not bool(value["repair"]["actor_weights_modified"]),
        "checkpoint_unchanged": not bool(value["repair"]["checkpoint_modified"]),
        "screen_bank_unchanged": not bool(value["repair"]["screen_bank_modified"]),
        "thresholds_unchanged": not bool(
            value["repair"]["screen_thresholds_modified"]
        ),
        "zero_audit_environment_steps": int(
            value["equivalence_audit"]["environment_steps"]
        )
        == 0,
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"inference-loader repair changed: {failed}")
    return value


def load_inference_model(checkpoint: Path, *, device: str = "cpu"):
    from stable_baselines3 import TD3
    from stable_baselines3.common.buffers import DictReplayBuffer

    return TD3.load(
        str(Path(checkpoint).resolve()),
        device=device,
        custom_objects={
            "replay_buffer_class": DictReplayBuffer,
            "replay_buffer_kwargs": {},
            "buffer_size": 1,
        },
    )


class InferenceCompatibleLearnedPushExecutor(base.LearnedPushExecutor):
    """R22 executor with an inference-only replay-buffer replacement."""

    def __init__(
        self,
        checkpoint: Path,
        goal_plane_z_m: float,
        checkpoint_sha256: str | None = None,
        device: str = "cpu",
    ) -> None:
        checkpoint = Path(checkpoint).resolve()
        if checkpoint_sha256 is not None and base.sha256(checkpoint) != checkpoint_sha256:
            raise RuntimeError("learned executor checkpoint hash changed")
        self.model = load_inference_model(checkpoint, device=device)
        self.goal_plane_z_m = float(goal_plane_z_m)
        self.target = np.zeros(3, dtype=np.float32)


def executor_from_record(
    record: dict | None = None,
) -> InferenceCompatibleLearnedPushExecutor:
    repair_protocol()
    record = base.load_executor_record() if record is None else record
    return InferenceCompatibleLearnedPushExecutor(
        Path(record["checkpoint"]),
        float(record["goal_plane_z_m"]),
        checkpoint_sha256=record["checkpoint_sha256"],
        device="cpu",
    )


def audit_action_equivalence() -> dict:
    import torch
    from stable_baselines3 import TD3

    value = repair_protocol()
    audit = value["equivalence_audit"]
    checkpoint = resolve(value["executor_checkpoint"])
    env = make_env(get_task("push"), 100)
    try:
        reference = TD3.load(
            str(checkpoint),
            env=env,
            device="cpu",
            custom_objects={"buffer_size": 1},
        )
        candidate = load_inference_model(checkpoint, device="cpu")
        reference_state = reference.policy.state_dict()
        candidate_state = candidate.policy.state_dict()
        same_keys = tuple(reference_state) == tuple(candidate_state)
        exact_state = same_keys and all(
            torch.equal(reference_state[key], candidate_state[key])
            for key in reference_state
        )
        maximum_delta = 0.0
        seed_start = int(audit["deterministic_action_reset_seed_start"])
        seed_count = int(audit["deterministic_action_reset_seed_count"])
        for seed in range(seed_start, seed_start + seed_count):
            observation, _info = env.reset(seed=seed)
            reference_action, _state = reference.predict(
                observation, deterministic=True
            )
            candidate_action, _state = candidate.predict(
                observation, deterministic=True
            )
            maximum_delta = max(
                maximum_delta,
                float(np.max(np.abs(reference_action - candidate_action))),
            )
    finally:
        env.close()
    checks = {
        "policy_state_dict_keys_identical": bool(same_keys),
        "policy_state_dict_exact": bool(exact_state),
        "deterministic_actions_exact": maximum_delta
        <= float(audit["maximum_allowed_action_absolute_difference"]),
        "checkpoint_unchanged": base.sha256(checkpoint)
        == value["executor_checkpoint_sha256"],
    }
    report = {
        "schema_version": 1,
        "repair_protocol_id": value["protocol_id"],
        "repair_protocol": str(REPAIR_PROTOCOL_PATH.resolve()),
        "repair_protocol_sha256": base.sha256(REPAIR_PROTOCOL_PATH),
        "implementation": str(Path(__file__).resolve()),
        "implementation_sha256": base.sha256(Path(__file__).resolve()),
        "checkpoint_sha256": value["executor_checkpoint_sha256"],
        "policy_state_dict_exact": bool(exact_state),
        "deterministic_action_reset_seed_start": seed_start,
        "deterministic_action_reset_seed_count": seed_count,
        "deterministic_action_maximum_absolute_difference": maximum_delta,
        "environment_steps": 0,
        "evaluation_goal_bank_accessed": False,
        "hidden_task_reward_used": False,
        "checks": checks,
        "passed": all(checks.values()),
    }
    if not report["passed"]:
        raise RuntimeError(f"inference-loader equivalence audit failed: {checks}")
    return report


def screen() -> dict:
    equivalence = audit_action_equivalence()
    base.executor_from_record = executor_from_record
    report = base.screen()
    report["inference_loader_repair"] = equivalence
    paths = base.artifact_paths()
    base.atomic_json(paths["screen"], report)
    print(json.dumps({"inference_loader_repair": equivalence}, indent=2, sort_keys=True))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("audit", "screen"))
    args = parser.parse_args()
    if args.command == "audit":
        print(json.dumps(audit_action_equivalence(), indent=2, sort_keys=True))
    else:
        screen()


if __name__ == "__main__":
    main()
