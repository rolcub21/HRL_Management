#!/usr/bin/env python3
"""Postmortem audit for the terminally failed R22 FetchPush executor.

This audit never trains, updates, selects, or repairs the R22 policy.  It uses
independent native FetchPush reset seeds and reports its environment interaction
separately from executor training, the frozen screen, and TF-SN preparation.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.fetch.hidden_goal.runtime import (
    PushExecutor,
    get_task,
    hide_native_target,
    make_env,
    object_contact,
    restore_state,
    sanitize_observation,
    set_hidden_goal,
)

from . import learned_executor as base
from .learned_executor_inference import executor_from_record


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARTIFACT_ROOT = (
    ROOT
    / "projects/tfsn_consequence_value_iteration/results/fetchpush/learned_executor_r22"
)
OUTPUT = ARTIFACT_ROOT / "audit/failure_audit.json"
DIAGNOSTIC_SEED_START = 20024001
DIAGNOSTIC_EPISODES = 64
HORIZON = 100
EXPECTED = {
    "protocol": "207d2ba3fa65130a24e3ed9d3a32b5e908bf3e27a5028ad6e462ef1a7c4bf991",
    "executor_record": "42437097daa3e837e0a9725cd62db34fc1a17c0969624d82f371e022426673ac",
    "checkpoint": "f7e5bdfaa9ef27453a7b423777331c36c2b29c0f6d90c9ee76418fc036f723c3",
    "screen_bank": "457b0c16cf339ff27ec70eceaeead4548b3e22d3f4130abc070857fb0356ddd1",
    "screen": "1ffa86a856917caf6ca310f8ffd4cfea524ab6da55ce05786c50fe6385228041",
}


def summarize(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "minimum": float(array.min()),
        "maximum": float(array.max()),
        "p10": float(np.quantile(array, 0.1)),
        "p90": float(np.quantile(array, 0.9)),
    }


def screen_postmortem() -> dict:
    screen_path = ARTIFACT_ROOT / "screen/screen.json"
    gate_path = ARTIFACT_ROOT / "screen/gate.json"
    bank_path = ARTIFACT_ROOT / "screen_bank/bank.npz"
    screen = json.loads(screen_path.read_text())
    gate = json.loads(gate_path.read_text())
    rows = screen["rows"]
    with np.load(bank_path, allow_pickle=False) as bank:
        starts = np.asarray(bank["start_achieved_goal"], dtype=np.float64)
    commands: dict[str, dict] = {}
    for command in (0, 1):
        command_rows = []
        for chain in range(256):
            row = rows[2 * chain + command]
            start = (
                starts[chain]
                if command == 0
                else np.asarray(rows[2 * chain]["endpoint_xyz"], dtype=np.float64)
            )
            goal = np.asarray(row["goal_xyz"], dtype=np.float64)
            endpoint = np.asarray(row["endpoint_xyz"], dtype=np.float64)
            initial_distance = float(np.linalg.norm(start - goal))
            endpoint_distance = float(np.linalg.norm(endpoint - goal))
            command_rows.append({
                "success": bool(row["success"]),
                "already_successful": initial_distance <= 0.05,
                "initial_distance_m": initial_distance,
                "best_distance_m": float(row["best_goal_distance_m"]),
                "endpoint_distance_m": endpoint_distance,
                "block_displacement_m": float(np.linalg.norm(endpoint - start)),
                "progress_m": initial_distance - endpoint_distance,
            })
        success = np.asarray([row["success"] for row in command_rows], dtype=bool)
        already = np.asarray(
            [row["already_successful"] for row in command_rows], dtype=bool
        )
        movement = [row["block_displacement_m"] for row in command_rows]
        progress = [row["progress_m"] for row in command_rows]
        best_improvement = [
            row["initial_distance_m"] - row["best_distance_m"]
            for row in command_rows
        ]
        commands[f"command_{command + 1}"] = {
            "successes": int(success.sum()),
            "success_rate": float(success.mean()),
            "initially_within_5cm": int(already.sum()),
            "successes_already_within_5cm": int(np.sum(success & already)),
            "successes_requiring_new_goal_acquisition": int(
                np.sum(success & ~already)
            ),
            "block_displacement_m": summarize(movement),
            "fraction_block_displacement_at_most_1mm": float(
                np.mean(np.asarray(movement) <= 0.001)
            ),
            "fraction_block_displacement_over_2cm": float(
                np.mean(np.asarray(movement) > 0.02)
            ),
            "goal_progress_m": summarize(progress),
            "fraction_best_distance_improvement_over_1cm": float(
                np.mean(np.asarray(best_improvement) > 0.01)
            ),
        }
    return {
        "gate_passed": bool(gate["passed"]),
        "gate_checks": gate["checks"],
        "candidate": gate["candidate"],
        "commands": commands,
    }


def snapshot(env) -> dict[str, np.ndarray]:
    data = env.unwrapped.data
    return {
        "qpos": np.asarray(data.qpos, dtype=np.float64).copy(),
        "qvel": np.asarray(data.qvel, dtype=np.float64).copy(),
        "mocap_pos": np.asarray(data.mocap_pos, dtype=np.float64).copy(),
        "mocap_quat": np.asarray(data.mocap_quat, dtype=np.float64).copy(),
    }


def rollout(env, executor, state: dict, goal: np.ndarray) -> dict:
    observation = restore_state(env, goal=goal, **state)
    set_hidden_goal(env, goal)
    hide_native_target(env)
    view = sanitize_observation(observation)
    executor.set_target(view, goal)
    initial_object = np.asarray(observation["achieved_goal"], dtype=np.float64)
    initial_gripper = np.asarray(observation["observation"][:3], dtype=np.float64)
    initial_distance = float(np.linalg.norm(initial_object - goal))
    distances = [initial_distance]
    object_rows = [initial_object.copy()]
    gripper_rows = [initial_gripper.copy()]
    action_rows = []
    contacts = []
    for step in range(HORIZON):
        action = np.asarray(executor.act(sanitize_observation(observation)), np.float32)
        action_rows.append(action.copy())
        observation, _reward, terminated, truncated, _info = env.step(action)
        achieved = np.asarray(observation["achieved_goal"], dtype=np.float64)
        object_rows.append(achieved.copy())
        gripper_rows.append(
            np.asarray(observation["observation"][:3], dtype=np.float64).copy()
        )
        distances.append(float(np.linalg.norm(achieved - goal)))
        contacts.append(bool(object_contact(env)))
        if (terminated or truncated) and step != HORIZON - 1:
            raise RuntimeError("diagnostic environment ended before 100 steps")
    objects = np.asarray(object_rows)
    grippers = np.asarray(gripper_rows)
    actions = np.asarray(action_rows)
    contacts_array = np.asarray(contacts, dtype=bool)
    grip_object_distance = np.linalg.norm(grippers - objects, axis=1)
    return {
        "initially_within_5cm": initial_distance <= 0.05,
        "success_any": bool(np.min(distances) <= 0.05),
        "endpoint_success": bool(distances[-1] <= 0.05),
        "initial_goal_distance_m": initial_distance,
        "best_goal_distance_m": float(np.min(distances)),
        "endpoint_goal_distance_m": float(distances[-1]),
        "best_goal_improvement_m": initial_distance - float(np.min(distances)),
        "endpoint_goal_progress_m": initial_distance - float(distances[-1]),
        "endpoint_block_displacement_m": float(
            np.linalg.norm(objects[-1] - objects[0])
        ),
        "maximum_block_displacement_m": float(
            np.max(np.linalg.norm(objects - objects[0], axis=1))
        ),
        "endpoint_gripper_displacement_m": float(
            np.linalg.norm(grippers[-1] - grippers[0])
        ),
        "maximum_gripper_displacement_m": float(
            np.max(np.linalg.norm(grippers - grippers[0], axis=1))
        ),
        "minimum_gripper_object_distance_m": float(grip_object_distance.min()),
        "object_contact_ever": bool(contacts_array.any()),
        "object_contact_step_fraction": float(contacts_array.mean()),
        "mean_action": actions.mean(axis=0).astype(float).tolist(),
        "mean_absolute_action": np.abs(actions).mean(axis=0).astype(float).tolist(),
        "action_saturation_fraction": (np.abs(actions) >= 0.95)
        .mean(axis=0)
        .astype(float)
        .tolist(),
    }


def summarize_rollouts(rows: list[dict]) -> dict:
    boolean_keys = (
        "initially_within_5cm",
        "success_any",
        "endpoint_success",
        "object_contact_ever",
    )
    scalar_keys = (
        "initial_goal_distance_m",
        "best_goal_distance_m",
        "endpoint_goal_distance_m",
        "best_goal_improvement_m",
        "endpoint_goal_progress_m",
        "endpoint_block_displacement_m",
        "maximum_block_displacement_m",
        "endpoint_gripper_displacement_m",
        "maximum_gripper_displacement_m",
        "minimum_gripper_object_distance_m",
        "object_contact_step_fraction",
    )
    result = {
        f"{key}_rate": float(np.mean([row[key] for row in rows]))
        for key in boolean_keys
    }
    result.update({key: summarize([row[key] for row in rows]) for key in scalar_keys})
    for key in ("mean_action", "mean_absolute_action", "action_saturation_fraction"):
        matrix = np.asarray([row[key] for row in rows], dtype=np.float64)
        result[f"episode_mean_{key}"] = matrix.mean(axis=0).tolist()
    result["new_acquisition_rate_excluding_initial_success"] = float(np.mean([
        row["success_any"] and not row["initially_within_5cm"] for row in rows
    ]))
    return result


def independent_diagnostic() -> dict:
    learned = executor_from_record()
    scripted = PushExecutor()
    env = make_env(get_task("push"), HORIZON)
    learned_rows = []
    scripted_rows = []
    goal_action_deltas = []
    try:
        for index in range(DIAGNOSTIC_EPISODES):
            seed = DIAGNOSTIC_SEED_START + index
            observation, _info = env.reset(seed=seed)
            state = snapshot(env)
            goal = np.asarray(observation["desired_goal"], dtype=np.float64)
            center = np.asarray([1.3419, 0.7491, goal[2]], dtype=np.float64)
            alternate_goal = 2.0 * center - goal
            actual = dict(observation)
            alternate = dict(observation)
            actual["desired_goal"] = goal.astype(np.float32)
            alternate["desired_goal"] = alternate_goal.astype(np.float32)
            actual_action, _state = learned.model.predict(actual, deterministic=True)
            alternate_action, _state = learned.model.predict(
                alternate, deterministic=True
            )
            goal_action_deltas.append(
                float(np.linalg.norm(actual_action - alternate_action))
            )
            learned_rows.append(rollout(env, learned, state, goal))
            scripted_rows.append(rollout(env, scripted, state, goal))
            if (index + 1) % 8 == 0:
                print(
                    f"R22 failure audit {index + 1}/{DIAGNOSTIC_EPISODES}",
                    flush=True,
                )
    finally:
        env.close()
    return {
        "seed_range_inclusive": [
            DIAGNOSTIC_SEED_START,
            DIAGNOSTIC_SEED_START + DIAGNOSTIC_EPISODES - 1,
        ],
        "episodes_per_executor": DIAGNOSTIC_EPISODES,
        "steps_per_episode": HORIZON,
        "diagnostic_environment_steps": 2 * DIAGNOSTIC_EPISODES * HORIZON,
        "training_environment_steps": 0,
        "tfsn_preparation_environment_steps": 0,
        "task_time_gradient_updates": 0,
        "evaluation_goal_bank_accessed": False,
        "hidden_task_reward_used": False,
        "learned": summarize_rollouts(learned_rows),
        "scripted_positive_control": summarize_rollouts(scripted_rows),
        "learned_initial_action_change_under_reflected_native_goal": summarize(
            goal_action_deltas
        ),
        "rows": {
            "learned": learned_rows,
            "scripted_positive_control": scripted_rows,
        },
    }


def main() -> None:
    protocol_path = HERE / "LEARNED_EXECUTOR_PROTOCOL.json"
    executor_path = ARTIFACT_ROOT / "training/executor.json"
    checkpoint_path = ARTIFACT_ROOT / "training/final_model.zip"
    bank_path = ARTIFACT_ROOT / "screen_bank/bank.npz"
    screen_path = ARTIFACT_ROOT / "screen/screen.json"
    integrity = {
        "protocol": base.sha256(protocol_path) == EXPECTED["protocol"],
        "executor_record": base.sha256(executor_path)
        == EXPECTED["executor_record"],
        "checkpoint": base.sha256(checkpoint_path) == EXPECTED["checkpoint"],
        "screen_bank": base.sha256(bank_path) == EXPECTED["screen_bank"],
        "screen": base.sha256(screen_path) == EXPECTED["screen"],
    }
    if not all(integrity.values()):
        raise RuntimeError(f"R22 evidence changed before failure audit: {integrity}")
    report = {
        "schema_version": 1,
        "audit_id": "fetchpush_r22_terminal_failure_postmortem_v1",
        "scope": "diagnosis_only_no_executor_selection_or_training",
        "source": str(Path(__file__).resolve()),
        "source_sha256": base.sha256(Path(__file__).resolve()),
        "artifact_integrity": integrity,
        "screen_postmortem": screen_postmortem(),
        "independent_native_goal_diagnostic": independent_diagnostic(),
        "limitations": [
            "training_stdout_was_not_persisted_so_the_full_learning_curve_cannot_be_reconstructed",
            "the_final_only_checkpoint_rule_prevents_localizing_when_policy_collapse_occurred",
            "the_postmortem_can_identify_failure_mechanisms_but_cannot_prove_a_unique_optimizer_level_root_cause_from_one_seed",
        ],
    }
    base.atomic_json(OUTPUT, report)
    summary = dict(report)
    summary["independent_native_goal_diagnostic"] = dict(
        report["independent_native_goal_diagnostic"]
    )
    summary["independent_native_goal_diagnostic"].pop("rows")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
