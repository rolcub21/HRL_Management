#!/usr/bin/env python3
"""Post-sealed native OGBench evaluation of frozen R40, preparation seed 0."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    long_route_paired_r37 as r37,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    stochastic_landing_router_r39 as r39,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    stochastic_landing_router_r40 as r40,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_bootstrap import (
    atomic_json,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = HERE / "NATIVE_R40_PROTOCOL_R42.json"
EVALUATION_REVISION = "tfsn_ogbench_antmaze_large_native_r40_seed0_r42"
METHOD_REVISION = r40.METHOD_REVISION


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_protocol(path: Path = PROTOCOL) -> dict:
    value = json.loads(Path(path).read_text())
    expected = {
        "protocol_id": EVALUATION_REVISION,
        "evaluation_revision": EVALUATION_REVISION,
        "method_revision_under_test": METHOD_REVISION,
        "native_task_rows_already_accessed_before_R42": True,
        "sealed_hidden_goal_panel_loaded_by_R42": False,
    }
    for key, item in expected.items():
        if value.get(key) != item:
            raise RuntimeError(f"R42 protocol has another {key}")
    environment = value["environment"]
    panel = value["panel"]
    if panel["task_ids"] != [1, 2, 3, 4, 5]:
        raise RuntimeError("R42 native task IDs changed")
    if int(panel["episodes_per_task"]) != 50:
        raise RuntimeError("R42 no longer uses 50 episodes per native task")
    if int(environment["primitive_steps_per_episode"]) != 1000:
        raise RuntimeError("R42 native horizon changed")
    if int(environment["commands_per_episode"]) != (
        int(environment["primitive_steps_per_episode"])
        // int(environment["command_duration_primitive_steps"])
    ):
        raise RuntimeError("R42 command horizon is not T/tau")
    if value["evaluation_independence"]["online_endpoint_correction"] != (
        "reset_before_every_physical_episode"
    ):
        raise RuntimeError("R42 corrections are not independent by episode")
    reference = resolve(value["method_reference"])
    if r40.r39.sha256(reference) != value["method_reference_sha256"]:
        raise RuntimeError("R42 method reference changed")
    for item in value["pinned_artifacts"].values():
        path = resolve(item["path"])
        if r40.r39.sha256(path) != item["sha256"]:
            raise RuntimeError(f"R42 pinned artifact changed: {path}")
    return value


def audit(args) -> dict:
    protocol = load_protocol(args.protocol)
    r40_protocol = r40.load_protocol(args.r40_protocol)
    old = json.loads(resolve(
        protocol["pinned_artifacts"]["R31_original_TF_SN_native_summary"]["path"]
    ).read_text())
    direct = json.loads(resolve(
        protocol["pinned_artifacts"]["R32_direct_CRL_native_summary"]["path"]
    ).read_text())
    preparation = resolve(protocol["preparation"]["path"])
    final_audit = preparation / "audit/final_specification.json"
    checks = {
        "preparation_argument_matches_protocol": args.preparation.resolve()
        == preparation.resolve(),
        "preparation_protocol_argument_matches": args.preparation_protocol.resolve()
        == resolve(protocol["preparation"]["protocol"]).resolve(),
        "preparation_seed_is_zero": int(args.preparation_seed) == 0,
        "executor_freeze_argument_matches_pin": args.executor_freeze.resolve()
        == resolve(protocol["pinned_artifacts"]["executor_freeze"]["path"]).resolve(),
        "R40_protocol_argument_matches_pin": args.r40_protocol.resolve()
        == resolve(protocol["pinned_artifacts"]["R40_protocol"]["path"]).resolve(),
        "R40_adoption_argument_matches_pin": args.adoption.resolve()
        == resolve(protocol["pinned_artifacts"]["R40_transition_adoption"]["path"]).resolve(),
        "R40_revision_matches": r40_protocol["method_revision"] == METHOD_REVISION,
        "R40_adoption_passed": json.loads(args.adoption.read_text()).get("passed")
        is True,
        "preparation_seed0_final_audit_passed": final_audit.is_file()
        and json.loads(final_audit.read_text()).get("passed") is True,
        "R31_fixed_comparison_is_0p268": bool(np.isclose(
            float(old["success_rate_mean_across_preparation_seeds"]), 0.268
        )),
        "R32_fixed_comparison_is_0p78": bool(np.isclose(
            float(direct["success_rate"]), 0.78
        )),
        "five_native_tasks": protocol["panel"]["task_ids"] == [1, 2, 3, 4, 5],
        "fifty_episodes_per_task": int(protocol["panel"]["episodes_per_task"])
        == 50,
        "independent_episode_corrections": protocol["evaluation_independence"][
            "cross_episode_learning"
        ] is False,
        "success_radius_evaluator_only": not protocol["environment"][
            "success_radius_read_by_planner"
        ],
        "hidden_panel_not_loaded": not protocol[
            "sealed_hidden_goal_panel_loaded_by_R42"
        ],
        "post_sealed_status_declared": protocol[
            "native_task_rows_already_accessed_before_R42"
        ] is True,
    }
    payload = {
        "schema_version": 1,
        "evaluation_revision": EVALUATION_REVISION,
        "method_revision_under_test": METHOD_REVISION,
        "claim_level": protocol["claim_level"],
        "declared_deviations": protocol["declared_deviations"],
        "oracle_inputs": protocol["oracle_inputs"],
        "checks": checks,
        "passed": all(checks.values()),
        "native_task_rows_accessed_by_audit": False,
        "sealed_hidden_goal_panel_loaded": False,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / "preflight.json", payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["passed"]:
        raise RuntimeError(f"R42 preflight failed: {checks}")
    return payload


def reset_seed(base: int, task_index: int, episode: int) -> int:
    return int(base) + 100_003 * int(task_index) + int(episode)


def censor_interrupted_command(planner) -> None:
    planner.pending_start = None
    planner.pending_command = None
    planner.pending_destination = None


def execute_until_success(
    env, executor, start_state, command_xy, native_goal_xy, radius, command_steps
):
    start = np.asarray(start_state, np.float32).reshape(29)
    command = np.asarray(command_xy, np.float32).reshape(2)
    goal = np.asarray(native_goal_xy, np.float32).reshape(2)
    executor.begin_command(start, command)
    env.native.set_goal(goal_xy=goal)
    trajectory = [start.copy()]
    for primitive_step in range(int(command_steps)):
        action = executor.action(trajectory[-1], command)
        observation, _reward, terminated, truncated, info = env.env.step(action)
        state = np.asarray(observation, np.float32).reshape(29)
        if not np.isfinite(state).all():
            raise RuntimeError("R42 encountered a non-finite native state")
        trajectory.append(state)
        reached = bool(np.linalg.norm(state[:2] - goal) <= float(radius))
        if reached:
            if float(info.get("success", 0.0)) != 1.0:
                raise RuntimeError("R42 contact disagrees with OGBench success")
            return np.asarray(trajectory, np.float32), primitive_step + 1
        if terminated or truncated:
            raise RuntimeError("R42 environment ended before success or horizon")
    return np.asarray(trajectory, np.float32), None


def evaluate_episode(protocol, planner, executor, env, task_id, task_index, episode):
    base = int(protocol["panel"]["evaluation_seed"])
    seed = reset_seed(base, task_index, episode)
    np.random.seed(seed)
    state, goal = env.reset_native_task(int(task_id), seed)
    planner.rng = np.random.default_rng(seed)
    planner.seed = seed
    planner.goal_key = None
    planner.reset_online_correction_task()
    executor.reset_seed(seed)
    field = r37.r36.r29.r56.R56SuppliedGoalField(
        float(r37.r36.r29.r48.SIGMA), goal
    )
    online_states: list[np.ndarray] = []
    memory = [state.copy()]
    radius = float(protocol["environment"]["success_radius_m_evaluator_only"])
    command_steps = int(protocol["environment"][
        "command_duration_primitive_steps"
    ])
    closest = float(np.linalg.norm(state[:2] - goal))
    success = closest <= radius
    steps_to_goal = 0 if success else None
    commands = []
    for command_index in range(int(protocol["environment"]["commands_per_episode"])):
        if success:
            break
        command_start = state.copy()
        command, diagnostic = planner.choose(
            state, command_index, field, online_states, [memory]
        )
        trajectory, contact_step = execute_until_success(
            env, executor, state, command, goal, radius, command_steps
        )
        distance = np.linalg.norm(trajectory[1:, :2] - goal[None], axis=1)
        closest = min(closest, float(distance.min()))
        success = contact_step is not None
        local_steps = int(contact_step) if success else command_steps
        if success:
            steps_to_goal = command_index * command_steps + local_steps
            censor_interrupted_command(planner)
        endpoint = trajectory[local_steps]
        commands.append({
            "command_index": int(command_index),
            "primitive_steps": int(local_steps),
            "start_xy": command_start[:2].astype(float).tolist(),
            "command_xy": np.asarray(command, np.float32).astype(float).tolist(),
            "selected_destination_xy": diagnostic[
                "selected_link_destination_xy"
            ],
            "selected_score": float(diagnostic["selected_score"]),
            "selected_unsupported_mass_mean": float(diagnostic[
                "selected_unsupported_mass_mean"
            ]),
            "endpoint_xy": endpoint[:2].astype(float).tolist(),
            "minimum_goal_distance_m": float(distance[:local_steps].min()),
            "contact": bool(success),
        })
        online_states.extend(row.copy() for row in trajectory[1:local_steps + 1])
        memory.extend(row.copy() for row in trajectory[1:local_steps + 1])
        state = endpoint.copy()
    if not success:
        planner._ingest_pending(online_states)
    landing = r39.selected_command_landing_calibration(planner)
    return {
        "episode": int(episode),
        "reset_seed": int(seed),
        "native_task_id": int(task_id),
        "start_xy": memory[0][:2].astype(float).tolist(),
        "goal_xy": goal.astype(float).tolist(),
        "success": bool(success),
        "minimum_goal_distance_m": float(closest),
        "primitive_steps_to_goal": steps_to_goal,
        "commands_executed": len(commands),
        "starting_value": float(commands[0]["selected_score"]) if commands else 1.0,
        "value_table_minimum": float(planner.values.min()),
        "value_table_maximum": float(planner.values.max()),
        "online_endpoint_observations": int(len(planner.online_endpoints)),
        "selected_command_landing_calibration": landing,
        "selected_command_unsupported_mass": list(planner.selected_unsupported_rows),
        "correction_reset_before_episode": True,
        "commands": commands,
    }


def evaluate(args) -> dict:
    protocol = load_protocol(args.protocol)
    audit(args)
    summary_path = args.output / "summary.json"
    if summary_path.is_file():
        saved = json.loads(summary_path.read_text())
        if saved.get("evaluation_revision") != EVALUATION_REVISION:
            raise RuntimeError("saved R42 summary has another revision")
        print(json.dumps(saved, indent=2, sort_keys=True))
        return saved
    r40_protocol = r40.load_protocol(args.r40_protocol)
    runtime_args = argparse.Namespace(**vars(args))
    runtime_args.protocol = args.r40_protocol
    planner, executor, env, _consequence = r40.load_runtime(
        runtime_args, r40_protocol
    )
    rows = []
    try:
        for task_index, task_id in enumerate(protocol["panel"]["task_ids"]):
            task_path = args.output / f"task_{int(task_id):03d}.json"
            if task_path.is_file():
                row = json.loads(task_path.read_text())
                if row.get("evaluation_revision") != EVALUATION_REVISION:
                    raise RuntimeError("saved R42 task has another revision")
                rows.append(row)
                continue
            episodes = []
            for episode in range(int(protocol["panel"]["episodes_per_task"])):
                episodes.append(evaluate_episode(
                    protocol, planner, executor, env,
                    int(task_id), task_index, episode,
                ))
                if (episode + 1) % 10 == 0:
                    print(
                        f"R42 native task={task_id}/5 "
                        f"episode={episode + 1}/50 "
                        f"success={np.mean([row['success'] for row in episodes]):.3f}",
                        flush=True,
                    )
            row = {
                "schema_version": 1,
                "evaluation_revision": EVALUATION_REVISION,
                "method_revision_under_test": METHOD_REVISION,
                "native_task_id": int(task_id),
                "episodes": episodes,
                "success_rate": float(np.mean([
                    episode["success"] for episode in episodes
                ])),
                "mean_minimum_distance_m": float(np.mean([
                    episode["minimum_goal_distance_m"] for episode in episodes
                ])),
            }
            atomic_json(task_path, row)
            rows.append(row)
            print(
                f"R42 native task={task_id}/5 "
                f"success={row['success_rate']:.3f}", flush=True
            )
    finally:
        env.close()
    episodes = [episode for row in rows for episode in row["episodes"]]
    success = np.asarray([episode["success"] for episode in episodes], bool)
    start_value = np.asarray([
        episode["starting_value"] for episode in episodes
    ], np.float64)
    landing = r40._aggregate_landing([{
        "episodes": [{"R40": episode} for episode in episodes]
    }])
    unsupported = np.asarray([
        item["unsupported_mass_mean"]
        for episode in episodes
        for item in episode["selected_command_unsupported_mass"]
    ], np.float64)
    old_rate = float(protocol["comparisons"]["R31_original_TF_SN_success_rate"])
    direct_rate = float(protocol["comparisons"]["R32_direct_CRL_success_rate"])
    checks = {
        "five_native_tasks": len(rows) == 5,
        "two_hundred_fifty_independent_episodes": len(episodes) == 250,
        "every_correction_reset": all(
            episode["correction_reset_before_episode"] for episode in episodes
        ),
        "online_evidence_never_exceeds_one_episode": all(
            episode["online_endpoint_observations"]
            <= int(protocol["environment"]["commands_per_episode"])
            for episode in episodes
        ),
        "values_bounded": bool(np.all((start_value >= 0.0) & (start_value <= 1.0 + 1e-6))),
        "landing_calibration_reported": landing["observations"] > 0,
        "unsupported_mass_reported": len(unsupported) > 0,
        "hidden_panel_not_loaded": True,
    }
    payload = {
        "schema_version": 1,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": r40.r39.sha256(args.protocol),
        "evaluation_revision": EVALUATION_REVISION,
        "method_revision_under_test": METHOD_REVISION,
        "claim_level": protocol["claim_level"],
        "preparation_seed": 0,
        "tasks": len(rows),
        "episodes_per_task": int(protocol["panel"]["episodes_per_task"]),
        "episodes": len(episodes),
        "success_count": int(success.sum()),
        "success_rate": float(success.mean()),
        "success_rate_by_task": {
            str(row["native_task_id"]): row["success_rate"] for row in rows
        },
        "R31_original_TF_SN_success_rate": old_rate,
        "R42_minus_R31": float(success.mean() - old_rate),
        "R32_direct_CRL_success_rate": direct_rate,
        "R42_minus_direct_CRL": float(success.mean() - direct_rate),
        "starting_value_mean": float(start_value.mean()),
        "starting_value_observed_success_rate": float(success.mean()),
        "starting_value_brier_score": float(np.mean(np.square(
            start_value - success.astype(np.float64)
        ))),
        "selected_command_landing_distribution_calibration": landing,
        "selected_command_unsupported_mass": {
            "commands": int(len(unsupported)),
            "mean": float(unsupported.mean()),
            "p90": float(np.quantile(unsupported, 0.9)),
            "maximum": float(unsupported.max()),
        },
        "online_correction_scope": "reset_before_every_physical_episode",
        "native_success_is_any_point_in_episode": True,
        "checks": checks,
        "passed": all(checks.values()),
        "native_task_rows_accessed": True,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used_by_planner_executor_or_models": False,
        "rows": rows,
    }
    atomic_json(summary_path, payload)
    print(json.dumps({
        key: payload[key] for key in (
            "success_count", "success_rate", "success_rate_by_task",
            "R31_original_TF_SN_success_rate", "R42_minus_R31",
            "R32_direct_CRL_success_rate", "R42_minus_direct_CRL",
            "starting_value_brier_score",
            "selected_command_landing_distribution_calibration",
            "selected_command_unsupported_mass", "checks", "passed",
        )
    }, indent=2, sort_keys=True))
    return payload


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser()
    value.add_argument("command", choices=("audit", "evaluate"))
    value.add_argument("--protocol", type=Path, default=PROTOCOL)
    value.add_argument("--r40-protocol", type=Path, required=True)
    value.add_argument("--preparation", type=Path, required=True)
    value.add_argument("--preparation-protocol", type=Path, required=True)
    value.add_argument("--preparation-seed", type=int, default=0)
    value.add_argument("--executor-freeze", type=Path, required=True)
    value.add_argument("--train-dataset", type=Path, required=True)
    value.add_argument("--validation-dataset", type=Path, required=True)
    value.add_argument("--adoption", type=Path, required=True)
    value.add_argument("--output", type=Path, required=True)
    value.add_argument("--device", default="cuda")
    return value


def main() -> None:
    args = parser().parse_args()
    if args.command == "audit":
        audit(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
