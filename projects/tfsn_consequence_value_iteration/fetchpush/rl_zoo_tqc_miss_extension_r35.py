#!/usr/bin/env python3
"""Post-hoc extended acquisition diagnostic for the two R34 misses."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from scripts.fetch.hidden_goal.runtime import object_contact, sanitize_observation

from . import point1_transfer as transfer
from . import rl_zoo_tqc_confirmation_r34 as r34
from .learned_executor import command_screen_metrics
from projects.tfsn_consequence_value_iteration.pointmaze.fields import TaskFields


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL_PATH = HERE / "FETCHPUSH_MISS_EXTENSION_PROTOCOL_R35.json"


def resolve(relative: str) -> Path:
    return (ROOT / relative).resolve()


def protocol() -> dict:
    value = json.loads(PROTOCOL_PATH.read_text())
    expected = {
        "protocol_id": "fetchpush_R34_misses_extended_acquisition_r35",
        "claim_level": "posthoc_outcome_selected_extended_budget_diagnostic_only",
        "selected_goal_indices_zero_based": [5, 6],
        "episodes_per_goal": 32,
        "original_confirmation_episodes_per_goal": 8,
        "reset_seed": 18_000_001,
        "task_gradient_updates": 0,
        "hidden_goal_visible_to_planner_executor_or_models": False,
        "confirmation_result_replaced": False,
    }
    checks = {name: value.get(name) == wanted for name, wanted in expected.items()}
    checks.update({
        "reference": transfer.sha256(resolve(value["method_reference"]))
        == value["method_reference_sha256"],
        "parent_protocol": transfer.sha256(resolve(value["parent_protocol"]))
        == value["parent_protocol_sha256"],
        "parent_summary": transfer.sha256(resolve(value["parent_summary"]))
        == value["parent_summary_sha256"],
        "parent_panel": transfer.sha256(resolve(value["parent_panel"]))
        == value["parent_panel_sha256"],
        "screen_metrics": transfer.sha256(
            resolve(value["executor_screen_metric_protocol"])
        ) == value["executor_screen_metric_protocol_sha256"],
        "implementation": transfer.sha256(resolve(value["implementation"]))
        == value["implementation_sha256"],
        "four_times_budget": value["episodes_per_goal"]
        == 4 * value["original_confirmation_episodes_per_goal"],
        "exact_steps": value["diagnostic_environment_steps"]
        == len(value["selected_goal_indices_zero_based"])
        * value["episodes_per_goal"]
        * value["primitive_steps_per_episode"],
        "fresh_resets": value["reset_seeds_disjoint_from_R33_and_R34"] is True,
        "outcome_selected": value["goals_selected_after_R34_outcomes"] is True,
        "no_oracle_input": value["oracle_inputs"] == [],
    })
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"FetchPush R35 protocol changed: {failed}")
    return value


def paths(value: dict | None = None) -> dict[str, Path]:
    value = protocol() if value is None else value
    root = resolve(value["result_root"])
    return {
        "root": root,
        "started": root / "evaluation_started.json",
        "trajectories": root / "trajectories.npz",
        "summary": root / "summary.json",
    }


def verify_parent() -> tuple[dict, dict, dict]:
    value = protocol()
    r34_value, handoff = r34.verify_handoff()
    summary = json.loads(resolve(value["parent_summary"]).read_text())
    panel = json.loads(resolve(value["parent_panel"]).read_text())
    selected = value["selected_goal_indices_zero_based"]
    missed = [
        int(row["goal_index"])
        for row in summary["rows"]
        if row["acquired"] is False
    ]
    checks = {
        **{f"r34_{name}": passed for name, passed in handoff.items()},
        "same_parent_protocol": transfer.sha256(r34.PROTOCOL_PATH)
        == value["parent_protocol_sha256"],
        "R34_complete": summary.get("phase") == "fresh_hidden_goal_confirmation"
        and summary.get("confirmation_attempts") == 1,
        "R34_exact_result": summary.get("acquired_goals") == 7
        and summary.get("goals") == 9
        and summary.get("episodes_per_goal") == 8,
        "selected_exact_R34_misses": missed == selected,
        "same_panel": summary.get("panel_sha256") == value["parent_panel_sha256"],
        "same_checkpoint": summary.get("executor_checkpoint_sha256")
        == r34_value["executor_checkpoint_sha256"],
        "zero_updates": summary.get("task_gradient_updates") == 0,
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R34-to-R35 handoff failed: {failed}")
    return value, summary, panel


def _execute_diagnostic(env, executor, command: np.ndarray, hidden_goal: np.ndarray):
    observation = env.unwrapped._get_obs()
    _state, _goal, view = transfer.state_from_observation(observation)
    executor.set_target(view, np.asarray(command, np.float32))
    states, achieved_xy, achieved_xyz, rewards, contacts, actions = [], [], [], [], [], []
    for _ in range(transfer.COMMAND_STEPS):
        action = np.asarray(
            executor.act(sanitize_observation(observation)), np.float32
        ).reshape(4)
        observation, _reward, _terminated, _truncated, _info = env.step(action)
        state, achieved, view = transfer.state_from_observation(observation)
        xyz = np.asarray(view.achieved_goal, np.float64).reshape(3)
        states.append(state)
        achieved_xy.append(achieved)
        achieved_xyz.append(xyz)
        rewards.append(float(np.linalg.norm(xyz - hidden_goal) <= 0.05))
        contacts.append(bool(object_contact(env)))
        actions.append(action)
    return (
        np.asarray(states, np.float32),
        np.asarray(achieved_xy, np.float32),
        np.asarray(achieved_xyz, np.float32),
        np.asarray(rewards, np.float32),
        np.asarray(contacts, bool),
        np.asarray(actions, np.float32),
    )


def _selection_diagnostic(raw: dict) -> dict:
    keys = (
        "phase", "acquisition_controller", "hub_bank_index", "hub_node_index",
        "hub_xy", "hub_contact_probability", "hub_route_reachability",
        "hub_combined_score", "route_evidence_records", "selected_value",
    )
    output = {}
    for key in keys:
        if key not in raw or raw[key] is None:
            continue
        item = raw[key]
        if isinstance(item, np.ndarray):
            item = item.astype(float).tolist()
        elif isinstance(item, (np.integer, np.floating)):
            item = item.item()
        output[key] = item
    return output


def _create_marker(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    marker = {
        "schema_version": 1,
        "protocol_id": value["protocol_id"],
        "protocol_sha256": transfer.sha256(PROTOCOL_PATH),
        "parent_summary_sha256": value["parent_summary_sha256"],
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "single_posthoc_diagnostic_attempt_started",
    }
    try:
        with path.open("x") as stream:
            stream.write(json.dumps(marker, indent=2, sort_keys=True) + "\n")
    except FileExistsError as error:
        raise RuntimeError("R35 diagnostic attempt already started; rerun forbidden") from error


def evaluate(device: str) -> dict:
    value, parent, panel = verify_parent()
    output = paths(value)
    if output["summary"].is_file():
        raise RuntimeError("R35 diagnostic is complete; rerun forbidden")
    _create_marker(output["started"], value)

    # R34 verification configures the immutable R33 checkpoint and paths.
    planner = transfer.load_runtime("full", "final", device)
    env = transfer.make_env(
        transfer.TASK, int(value["primitive_steps_per_episode"])
    )
    executor = transfer.executor_instance()
    horizon = int(transfer.PROTOCOL["derived_command_horizon"])
    screen = json.loads(
        resolve(value["executor_screen_metric_protocol"]).read_text()
    )["chained_screen"]

    goal_rows = []
    trajectory_goal, trajectory_episode, trajectory_command = [], [], []
    trajectory_command_xy, trajectory_achieved_xyz = [], []
    trajectory_contact, trajectory_action = [], [], []
    steps = 0
    try:
        for goal_index in value["selected_goal_indices_zero_based"]:
            goal = np.asarray(panel["goals_xyz"][goal_index], np.float64)
            planner.reset_task_memory()
            fields = TaskFields(planner.sigma, 2)
            episodes = []
            first_contact = None
            for episode in range(int(value["episodes_per_goal"])):
                reset_seed = int(value["reset_seed"]) + goal_index * 10_000 + episode
                observation = transfer._reset(env, reset_seed)
                transfer.set_hidden_goal(env, goal)
                transfer.hide_native_target(env)
                planner.begin_episode()
                episode_success = False
                command_rows = []
                for command_index in range(horizon):
                    state, start_xy, _view = transfer.state_from_observation(observation)
                    command, diagnostic = planner.choose(state, command_index, fields)
                    primitive, path_xy, achieved_xyz, rewards, contacts, actions = (
                        _execute_diagnostic(env, executor, command, goal)
                    )
                    steps += len(path_xy)
                    observation = env.unwrapped._get_obs()
                    endpoint = primitive[-1]
                    planner.observe_transition(state, command, endpoint)
                    fields.extend(path_xy, rewards)
                    planner.observe_passage(path_xy, rewards)
                    metrics = command_screen_metrics(
                        achieved_xyz,
                        contacts,
                        goal,
                        success_radius=float(screen["success_radius_m"]),
                        lost_drop=float(screen["lost_block_definition"]["drop_m"]),
                        contact_window=int(
                            screen["stuck_against_gripper_definition"][
                                "terminal_contact_window_steps"
                            ]
                        ),
                        maximum_stuck_motion=float(
                            screen["stuck_against_gripper_definition"][
                                "maximum_block_motion_over_window_m"
                            ]
                        ),
                    )
                    episode_success = episode_success or metrics["success"]
                    command_rows.append({
                        "command_index": command_index,
                        "start_xy": start_xy.astype(float).tolist(),
                        "command_xy": np.asarray(command, float).tolist(),
                        "endpoint_xyz": achieved_xyz[-1].astype(float).tolist(),
                        **metrics,
                        "planner_selection": _selection_diagnostic(diagnostic),
                    })
                    trajectory_goal.append(goal_index)
                    trajectory_episode.append(episode)
                    trajectory_command.append(command_index)
                    trajectory_command_xy.append(np.asarray(command, np.float32))
                    trajectory_achieved_xyz.append(achieved_xyz)
                    trajectory_contact.append(contacts)
                    trajectory_action.append(actions)
                planner.end_episode(fields.contacted, endpoint[:2])
                if episode_success and first_contact is None:
                    first_contact = episode
                row = {
                    "episode": episode + 1,
                    "reset_seed": reset_seed,
                    "success": bool(episode_success),
                    "best_goal_distance_m": float(min(
                        command["best_goal_distance_m"] for command in command_rows
                    )),
                    "lost_block": bool(any(
                        command["lost_block"] for command in command_rows
                    )),
                    "stuck_against_gripper": bool(any(
                        command["stuck_against_gripper"] for command in command_rows
                    )),
                    "commands": command_rows,
                }
                episodes.append(row)
                print(json.dumps({
                    "goal_index": goal_index,
                    **{key: row[key] for key in (
                        "episode", "success", "best_goal_distance_m",
                        "lost_block", "stuck_against_gripper",
                    )},
                }), flush=True)
            successes = [row["success"] for row in episodes]
            goal_rows.append({
                "goal_index": goal_index,
                "goal_xyz": goal.tolist(),
                "first_contact_episode_zero_based": first_contact,
                "acquired": first_contact is not None,
                "successes": successes,
                "conditional_return": (
                    float(np.mean(successes[first_contact + 1:]))
                    if first_contact is not None and first_contact + 1 < len(successes)
                    else None
                ),
                "best_goal_distance_m": float(min(
                    row["best_goal_distance_m"] for row in episodes
                )),
                "lost_block_episodes": int(sum(row["lost_block"] for row in episodes)),
                "stuck_episodes": int(sum(
                    row["stuck_against_gripper"] for row in episodes
                )),
                "diagnostic_classification": (
                    "acquired_with_additional_hidden_search_budget"
                    if first_contact is not None
                    else "persistent_nonacquisition_under_four_times_budget"
                ),
                "planner_diagnostics": planner.diagnostics(),
                "episodes": episodes,
            })
    finally:
        env.close()

    if steps != int(value["diagnostic_environment_steps"]):
        raise RuntimeError(f"R35 interaction accounting changed: {steps}")
    transfer.atomic_npz(
        output["trajectories"],
        goal_index=np.asarray(trajectory_goal, np.int16),
        episode=np.asarray(trajectory_episode, np.int16),
        command_index=np.asarray(trajectory_command, np.int8),
        command_xy=np.asarray(trajectory_command_xy, np.float32),
        achieved_xyz=np.asarray(trajectory_achieved_xyz, np.float32),
        object_contact=np.asarray(trajectory_contact, bool),
        action=np.asarray(trajectory_action, np.float32),
    )
    acquired = sum(row["acquired"] for row in goal_rows)
    report = {
        "schema_version": 1,
        "protocol": str(PROTOCOL_PATH.resolve()),
        "protocol_sha256": transfer.sha256(PROTOCOL_PATH),
        "protocol_id": value["protocol_id"],
        "phase": "posthoc_extended_hidden_goal_acquisition_diagnostic",
        "claim_level": value["claim_level"],
        "declared_deviations": value["declared_deviations"],
        "oracle_inputs": [],
        "goals_selected_after_R34_outcomes": True,
        "confirmation_result_replaced": False,
        "parent_confirmation_acquired_goals": parent["acquired_goals"],
        "parent_confirmation_goals": parent["goals"],
        "parent_summary": str(resolve(value["parent_summary"])),
        "parent_summary_sha256": value["parent_summary_sha256"],
        "parent_panel_sha256": value["parent_panel_sha256"],
        "selected_goal_indices_zero_based": value["selected_goal_indices_zero_based"],
        "episodes_per_goal": value["episodes_per_goal"],
        "commands_per_episode": horizon,
        "diagnostic_environment_steps": steps,
        "task_gradient_updates": 0,
        "hidden_goal_visible_to_planner_executor_or_models": False,
        "primary_budget_unchanged": True,
        "primary_environment_step_budget": 4_600_000,
        "diagnostic_interactions_reported_separately": True,
        "acquired_goals": acquired,
        "acquisition_rate": float(acquired / len(goal_rows)),
        "trajectories": str(output["trajectories"]),
        "trajectories_sha256": transfer.sha256(output["trajectories"]),
        "rows": goal_rows,
    }
    transfer.atomic_json(output["summary"], report)
    print(json.dumps(report, indent=2))
    return report


def audit() -> dict:
    value, _summary, _panel = verify_parent()
    output = paths(value)
    report = {
        "schema_version": 1,
        "passed": True,
        "protocol_id": value["protocol_id"],
        "protocol_sha256": transfer.sha256(PROTOCOL_PATH),
        "selected_goal_indices_zero_based": value["selected_goal_indices_zero_based"],
        "episodes_per_goal": value["episodes_per_goal"],
        "diagnostic_environment_steps": value["diagnostic_environment_steps"],
        "confirmation_result_preserved": True,
        "attempt_started": output["started"].is_file(),
        "complete": output["summary"].is_file(),
        "next_action": (
            "record_complete_no_rerun"
            if output["summary"].is_file()
            else "run_extended_miss_diagnostic_once"
        ),
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("audit", "evaluate"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.command == "audit":
        audit()
    else:
        evaluate(args.device)


if __name__ == "__main__":
    main()
