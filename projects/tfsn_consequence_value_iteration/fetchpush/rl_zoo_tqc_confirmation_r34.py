#!/usr/bin/env python3
"""Post-R33 supplied-goal diagnosis and prospective FetchPush confirmation."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import point1_transfer as transfer
from . import rl_zoo_tqc_transfer_r33 as r33
from projects.tfsn_consequence_value_iteration.pointmaze.fields import (
    SuppliedGoalField,
    TaskFields,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL_PATH = HERE / "FETCHPUSH_CONFIRMATION_PROTOCOL_R34.json"


def resolve(relative: str) -> Path:
    return (ROOT / relative).resolve()


def protocol() -> dict:
    value = json.loads(PROTOCOL_PATH.read_text())
    expected = {
        "protocol_id": "fetchpush_R33_learned_executor_fresh_confirmation_r34",
        "base_method_revision": "fetchpush_R31_checkpoint_noninferiority_transfer_r33",
        "claim_level": "prospective_fresh_nine_goal_confirmation_single_preparation",
        "goal_count": 9,
        "episodes_per_goal": 8,
        "supplied_goal_index_zero_based": 3,
        "confirmation_goal_seed": 17027001,
        "confirmation_reset_seed": 17028001,
        "task_gradient_updates": 0,
        "method_changed_after_development": False,
        "preparation_changed_after_development": False,
        "confirmation_outcomes_accessed_at_freeze": False,
    }
    checks = {
        name: value.get(name) == wanted for name, wanted in expected.items()
    }
    checks.update({
        "method_reference": transfer.sha256(resolve(value["method_reference"]))
        == value["method_reference_sha256"],
        "confirmation_reference": transfer.sha256(
            resolve(value["confirmation_reference"])
        )
        == value["confirmation_reference_sha256"],
        "base_protocol": transfer.sha256(resolve(value["base_protocol"]))
        == value["base_protocol_sha256"],
        "implementation": transfer.sha256(resolve(value["implementation"]))
        == value["implementation_sha256"],
        "development_panel": transfer.sha256(
            resolve(value["development_panel"])
        )
        == value["development_panel_sha256"],
        "development_result": transfer.sha256(
            resolve(value["development_result"])
        )
        == value["development_result_sha256"],
        "preparation_summary": transfer.sha256(
            resolve(value["preparation_summary"])
        )
        == value["preparation_summary_sha256"],
        "r32_gate": transfer.sha256(resolve(value["r32_gate"]))
        == value["r32_gate_sha256"],
        "r32_screen": transfer.sha256(resolve(value["r32_screen"]))
        == value["r32_screen_sha256"],
        "fresh_seeds": value["confirmation_goal_seed"]
        != value["development_goal_seed"]
        and value["confirmation_reset_seed"]
        != value["development_reset_seed"],
        "same_reported_panel": value["confirmation_panel"][
            "same_panel_for_TF_SN_MEGA_SGM_and_direct_executor"
        ]
        is True,
        "one_shot": value["confirmation_panel"]["evaluation_attempts"] == 1,
        "no_oracle": value["oracle_inputs"] == [],
    })
    for name, artifact in value["frozen_r33_artifacts"].items():
        path = resolve(artifact["path"])
        checks[f"artifact_{name}"] = (
            path.is_file() and transfer.sha256(path) == artifact["sha256"]
        )
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"FetchPush R34 confirmation protocol changed: {failed}")
    return value


def result_paths(value: dict | None = None) -> dict[str, Path]:
    value = protocol() if value is None else value
    root = resolve(value["result_root"])
    return {
        "root": root,
        "supplied_goal3": root / "supplied_goal3.json",
        "confirmation": root / "confirmation",
        "started": root / "confirmation/evaluation_started.json",
        "summary": root / "confirmation/summary.json",
        "panel": resolve(value["confirmation_panel"]["artifact"]),
    }


def _common(value: dict, phase: str) -> dict:
    return {
        "schema_version": 1,
        "protocol": str(PROTOCOL_PATH.resolve()),
        "protocol_sha256": transfer.sha256(PROTOCOL_PATH),
        "protocol_id": value["protocol_id"],
        "base_method_revision": value["base_method_revision"],
        "method_reference": str(resolve(value["method_reference"])),
        "method_reference_sha256": value["method_reference_sha256"],
        "phase": phase,
        "executor_checkpoint_sha256": value["executor_checkpoint_sha256"],
        "preparation_summary": str(resolve(value["preparation_summary"])),
        "preparation_summary_sha256": value["preparation_summary_sha256"],
        "task_gradient_updates": 0,
        "hidden_goal_visible_to_executor": False,
        "confirmation_outcomes_accessed_at_protocol_freeze": False,
        "executor_budget": transfer.executor_budget_report(),
    }


def verify_handoff() -> tuple[dict, dict]:
    value = protocol()
    binding = r33.configure()
    gate = json.loads(resolve(value["r32_gate"]).read_text())
    screen = json.loads(resolve(value["r32_screen"]).read_text())
    preparation = json.loads(resolve(value["preparation_summary"]).read_text())
    development = json.loads(resolve(value["development_result"]).read_text())
    checks = {
        "r31_remains_failed": gate.get("source_R31_gate_remains_failed") is True,
        "r32_passed": gate.get("passed") is True,
        "r32_fresh_bank": gate.get("fresh_screen_bank_sha256")
        == value["r32_fresh_screen_bank_sha256"],
        "r32_checkpoint": gate.get("executor_checkpoint_sha256")
        == value["executor_checkpoint_sha256"],
        "screen_checkpoint": screen.get("executor_checkpoint_sha256")
        == value["executor_checkpoint_sha256"],
        "binding_checkpoint": binding["executor_checkpoint_sha256"]
        == value["executor_checkpoint_sha256"],
        "preparation_ready": preparation.get("ready_for_evaluation") is True,
        "preparation_rows": int(preparation.get("rows", -1)) == 36_000,
        "preparation_checkpoint": preparation.get("executor_binding", {}).get(
            "executor_checkpoint_sha256"
        )
        == value["executor_checkpoint_sha256"],
        "development_consumed": development.get("goals") == 9
        and development.get("episodes_per_goal") == 8,
        "development_not_confirmation": development.get(
            "confirmation_panel_accessed"
        )
        is False,
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R33-to-R34 handoff failed: {failed}")
    return value, checks


def _verify_confirmation_panel(value: dict, panel: dict) -> None:
    expected = value["confirmation_panel"]
    if panel.get("status") != "frozen_before_confirmation_outcome_evaluation":
        raise RuntimeError("confirmation panel status changed")
    if panel.get("goal_seed") != value["confirmation_goal_seed"]:
        raise RuntimeError("confirmation panel goal seed changed")
    if panel.get("reset_seed") != value["confirmation_reset_seed"]:
        raise RuntimeError("confirmation panel reset seed changed")
    if len(panel.get("goals_xyz", [])) != value["goal_count"]:
        raise RuntimeError("confirmation panel goal count changed")
    if panel.get("episodes_per_goal") != value["episodes_per_goal"]:
        raise RuntimeError("confirmation panel episode count changed")
    if panel.get("confirmation_panel") is not True:
        raise RuntimeError("confirmation panel label changed")
    if panel.get("generation_rule") != expected["generation_rule"]:
        raise RuntimeError("confirmation panel generation rule changed")
    if panel.get("development_exact_coordinate_overlap") != 0:
        raise RuntimeError("confirmation panel overlaps development coordinates")


def freeze_confirmation_panel() -> dict:
    value, _checks = verify_handoff()
    paths = result_paths(value)
    if paths["panel"].is_file():
        panel = json.loads(paths["panel"].read_text())
        _verify_confirmation_panel(value, panel)
        return panel
    development = json.loads(resolve(value["development_panel"]).read_text())
    development_goals = {
        tuple(np.asarray(goal, np.float64).tolist())
        for goal in development["goals_xyz"]
    }
    env = transfer.make_env(
        transfer.TASK, int(transfer.PROTOCOL["episode_primitive_steps"])
    )
    goals = []
    try:
        for index in range(int(value["goal_count"])):
            observation, _info = env.reset(
                seed=int(value["confirmation_goal_seed"]) + index
            )
            goals.append(
                np.asarray(observation["desired_goal"], np.float64).tolist()
            )
    finally:
        env.close()
    overlap = sum(tuple(goal) in development_goals for goal in goals)
    panel = {
        "schema_version": 1,
        "protocol_id": value["protocol_id"],
        "status": "frozen_before_confirmation_outcome_evaluation",
        "confirmation_panel": True,
        "goal_seed": int(value["confirmation_goal_seed"]),
        "goal_seed_range_inclusive": [
            int(value["confirmation_goal_seed"]),
            int(value["confirmation_goal_seed"]) + int(value["goal_count"]) - 1,
        ],
        "reset_seed": int(value["confirmation_reset_seed"]),
        "episodes_per_goal": int(value["episodes_per_goal"]),
        "generation_rule": value["confirmation_panel"]["generation_rule"],
        "goals_xyz": goals,
        "development_panel_sha256": value["development_panel_sha256"],
        "development_exact_coordinate_overlap": int(overlap),
        "outcomes_accessed_for_selection": False,
        "same_panel_for_TF_SN_MEGA_SGM_and_direct_executor": True,
    }
    _verify_confirmation_panel(value, panel)
    transfer.atomic_json(paths["panel"], panel)
    return panel


def evaluate_supplied_goal3(device: str) -> dict:
    value, _checks = verify_handoff()
    paths = result_paths(value)
    if paths["supplied_goal3"].exists():
        raise RuntimeError("R34 supplied-goal-3 diagnostic already exists")
    goal_index = int(value["supplied_goal_index_zero_based"])
    development = json.loads(resolve(value["development_panel"]).read_text())
    goal = np.asarray(development["goals_xyz"][goal_index], np.float64)
    episodes = int(value["episodes_per_goal"])
    planner = transfer.load_runtime("full", "final", device)
    env = transfer.make_env(
        transfer.TASK, int(transfer.PROTOCOL["episode_primitive_steps"])
    )
    executor = transfer.executor_instance()
    horizon = int(transfer.PROTOCOL["derived_command_horizon"])
    planner.reset_task_memory()
    fields = SuppliedGoalField(planner.sigma, goal[:2])
    rows = []
    try:
        for episode in range(episodes):
            observation = transfer._reset(
                env,
                int(value["development_reset_seed"])
                + goal_index * 10_000 + episode,
            )
            transfer.set_hidden_goal(env, goal)
            transfer.hide_native_target(env)
            planner.begin_episode()
            success = False
            best_distance = float("inf")
            commands = []
            for command_index in range(horizon):
                state, start_xy, _view = transfer.state_from_observation(observation)
                command, diagnostic = planner.choose(
                    state, command_index, fields
                )
                primitive, path_xy, rewards = transfer._execute(
                    env, executor, command, hidden_goal=goal
                )
                observation = env.unwrapped._get_obs()
                endpoint = primitive[-1]
                planner.observe_transition(state, command, endpoint)
                planner.observe_passage(path_xy, rewards)
                distance = np.linalg.norm(path_xy - goal[None, :2], axis=1)
                best_distance = min(best_distance, float(distance.min()))
                contact = bool(np.any(rewards > 0))
                success = success or contact
                commands.append({
                    "command_index": int(command_index),
                    "start_xy": start_xy.astype(float).tolist(),
                    "command_xy": np.asarray(command, float).tolist(),
                    "endpoint_xy": endpoint[:2].astype(float).tolist(),
                    "best_goal_distance_m": float(distance.min()),
                    "contact": contact,
                    "predicted_value": (
                        None if diagnostic.get("selected_value") is None
                        else float(diagnostic["selected_value"])
                    ),
                })
            planner.end_episode(success, endpoint[:2])
            row = {
                "episode": episode + 1,
                "success": bool(success),
                "best_goal_distance_m": float(best_distance),
                "commands": commands,
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    finally:
        env.close()
    report = {
        **_common(value, "supplied_development_goal_3_component_diagnostic"),
        "claim_level": "supplied_goal_component_diagnostic_only",
        "declared_deviations": [
            "consumed_development_goal_index_3_is_supplied_to_the_planner"
        ],
        "oracle_inputs": ["consumed_development_goal_index_3_xy"],
        "confirmation_panel_accessed": False,
        "hidden_goal_visible_to_planner": True,
        "goal_index_zero_based": goal_index,
        "goal_xyz": goal.tolist(),
        "episodes": episodes,
        "commands_per_episode": horizon,
        "successful_episodes": int(sum(row["success"] for row in rows)),
        "success_rate": float(np.mean([row["success"] for row in rows])),
        "best_goal_distance_m": float(min(
            row["best_goal_distance_m"] for row in rows
        )),
        "diagnostic_interpretation": {
            "any_success": "development_miss_is_search_limited",
            "no_success": "development_miss_is_consistent_with_local_execution_or_routing_limit",
        },
        "planner_diagnostics": planner.diagnostics(),
        "rows": rows,
        "success_radius_role": "evaluator_only",
    }
    transfer.atomic_json(paths["supplied_goal3"], report)
    print(json.dumps(report, indent=2))
    return report


def _create_attempt_marker(path: Path, value: dict, panel: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    marker = {
        "schema_version": 1,
        "protocol_id": value["protocol_id"],
        "protocol_sha256": transfer.sha256(PROTOCOL_PATH),
        "panel_sha256": transfer.sha256(result_paths(value)["panel"]),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "single_confirmation_attempt_started",
        "goals": len(panel["goals_xyz"]),
        "episodes_per_goal": value["episodes_per_goal"],
    }
    try:
        with path.open("x") as stream:
            stream.write(json.dumps(marker, indent=2, sort_keys=True) + "\n")
    except FileExistsError as error:
        raise RuntimeError(
            "R34 confirmation attempt was already started; automatic rerun is forbidden"
        ) from error


def evaluate_confirmation(device: str) -> dict:
    value, _checks = verify_handoff()
    paths = result_paths(value)
    if not paths["supplied_goal3"].is_file():
        raise RuntimeError("run the supplied-goal-3 diagnostic before confirmation")
    if paths["summary"].is_file():
        raise RuntimeError("R34 confirmation was already completed; rerun forbidden")
    panel = freeze_confirmation_panel()
    _verify_confirmation_panel(value, panel)
    _create_attempt_marker(paths["started"], value, panel)

    planner = transfer.load_runtime("full", "final", device)
    env = transfer.make_env(
        transfer.TASK, int(transfer.PROTOCOL["episode_primitive_steps"])
    )
    executor = transfer.executor_instance()
    episodes = int(value["episodes_per_goal"])
    horizon = int(transfer.PROTOCOL["derived_command_horizon"])
    rows = []
    try:
        for goal_index, raw_goal in enumerate(panel["goals_xyz"]):
            goal = np.asarray(raw_goal, np.float64)
            planner.reset_task_memory()
            fields = TaskFields(planner.sigma, 2)
            successes, first = [], None
            for episode in range(episodes):
                observation = transfer._reset(
                    env,
                    int(value["confirmation_reset_seed"])
                    + goal_index * 10_000 + episode,
                )
                transfer.set_hidden_goal(env, goal)
                transfer.hide_native_target(env)
                planner.begin_episode()
                episode_success = False
                for command_index in range(horizon):
                    state, _xy, _view = transfer.state_from_observation(observation)
                    command, _diagnostic = planner.choose(
                        state, command_index, fields
                    )
                    primitive, path_xy, rewards = transfer._execute(
                        env, executor, command, hidden_goal=goal
                    )
                    observation = env.unwrapped._get_obs()
                    endpoint = primitive[-1]
                    planner.observe_transition(state, command, endpoint)
                    fields.extend(path_xy, rewards)
                    planner.observe_passage(path_xy, rewards)
                    episode_success = episode_success or bool(np.any(rewards > 0))
                planner.end_episode(fields.contacted, endpoint[:2])
                if episode_success and first is None:
                    first = episode
                successes.append(bool(episode_success))
            row = {
                "goal_index": goal_index,
                "goal_xyz": goal.tolist(),
                "first_contact_episode": first,
                "successes": successes,
                "acquired": first is not None,
                "conditional_return": (
                    float(np.mean(successes[first + 1:]))
                    if first is not None and first + 1 < len(successes) else None
                ),
                "planner_diagnostics": planner.diagnostics(),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    finally:
        env.close()

    acquired = sum(row["acquired"] for row in rows)
    returns = [
        row["conditional_return"] for row in rows
        if row["conditional_return"] is not None
    ]
    report = {
        **_common(value, "fresh_hidden_goal_confirmation"),
        "claim_level": value["claim_level"],
        "declared_deviations": value["declared_deviations"],
        "oracle_inputs": [],
        "confirmation_panel_accessed": True,
        "confirmation_outcomes_accessed": True,
        "confirmation_attempts": 1,
        "panel": str(paths["panel"]),
        "panel_sha256": transfer.sha256(paths["panel"]),
        "goal_generation_outcomes_consulted": False,
        "same_panel_for_TF_SN_MEGA_SGM_and_direct_executor": True,
        "hidden_goal_accessed_by_evaluator": True,
        "hidden_goal_accessed_by_planner_executor_or_models": False,
        "goals": len(rows),
        "episodes_per_goal": episodes,
        "acquired_goals": int(acquired),
        "acquisition_rate": float(acquired / len(rows)),
        "pooled_task_mean_conditional_return": (
            float(np.mean(returns)) if returns else None
        ),
        **transfer.acquisition_summary(rows, episodes),
        "rows": rows,
        "success_radius_role": "evaluator_only",
    }
    transfer.atomic_json(paths["summary"], report)
    print(json.dumps(report, indent=2))
    return report


def audit() -> dict:
    value, checks = verify_handoff()
    paths = result_paths(value)
    panel = None
    if paths["panel"].is_file():
        panel = json.loads(paths["panel"].read_text())
        _verify_confirmation_panel(value, panel)
    report = {
        "schema_version": 1,
        "passed": True,
        "protocol_id": value["protocol_id"],
        "protocol_sha256": transfer.sha256(PROTOCOL_PATH),
        "handoff_checks": checks,
        "r32_gate_passed_before_r33_preparation": True,
        "r31_gate_remains_failed": True,
        "r32_gate_sha256": value["r32_gate_sha256"],
        "executor_checkpoint_sha256": value["executor_checkpoint_sha256"],
        "development_result_sha256": value["development_result_sha256"],
        "supplied_goal3_complete": paths["supplied_goal3"].is_file(),
        "confirmation_panel_frozen": panel is not None,
        "confirmation_attempt_started": paths["started"].is_file(),
        "confirmation_complete": paths["summary"].is_file(),
        "next_action": (
            "record_complete_no_rerun"
            if paths["summary"].is_file()
            else "run_supplied_goal3"
            if not paths["supplied_goal3"].is_file()
            else "run_confirmation_once"
        ),
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command", choices=(
            "audit", "freeze-confirmation-panel", "supplied-goal3",
            "evaluate-confirmation",
        )
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.command == "audit":
        audit()
    elif args.command == "freeze-confirmation-panel":
        print(json.dumps(freeze_confirmation_panel(), indent=2))
    elif args.command == "supplied-goal3":
        evaluate_supplied_goal3(args.device)
    else:
        evaluate_confirmation(args.device)


if __name__ == "__main__":
    main()
