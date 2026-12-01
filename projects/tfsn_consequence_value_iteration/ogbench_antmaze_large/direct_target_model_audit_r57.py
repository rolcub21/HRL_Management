#!/usr/bin/env python3
"""R57: audit the consequence model on direct CRL's exact-target commands."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    hard_topological_routing_r44 as r44,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    native_r47_flip_discrimination_r52 as r52,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    stochastic_landing_router_r39 as r39,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    target_candidate_router_r55 as r55,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_bootstrap import (
    atomic_json,
    atomic_npz,
)
from projects.tfsn_consequence_value_iteration.shared.stochastic_landing_backup import (
    quaternion_uprightness,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = HERE / "DIRECT_TARGET_MODEL_AUDIT_PROTOCOL_R57.json"
REVISION = "tfsn_ogbench_antmaze_large_direct_target_model_audit_r57"


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_protocol(path: Path = PROTOCOL) -> dict:
    value = json.loads(Path(path).read_text())
    expected = {
        "protocol_id": REVISION,
        "audit_revision": REVISION,
        "claim_level": "post_sealed_development_dynamics_diagnostic_only",
        "command_population": (
            "every_exact_final_target_command_executed_by_direct_CRL_"
            "until_first_evaluator_contact"
        ),
        "model_parameters_changed": False,
        "training_performed": False,
        "acceptance_gate": None,
        "native_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
    }
    for key, item in expected.items():
        if value.get(key) != item:
            raise RuntimeError(f"R57 protocol has another {key}")
    execution = value["execution"]
    if int(execution["commands_per_episode"]) != (
        int(execution["primitive_steps_per_episode"])
        // int(execution["fixed_command_duration"])
    ):
        raise RuntimeError("R57 horizon is not T/tau")
    for item in value["pinned_inputs"].values():
        pinned = resolve(item["path"])
        if r39.sha256(pinned) != item["sha256"]:
            raise RuntimeError(f"R57 pinned input changed: {pinned}")
    return value


def distribution(values: np.ndarray) -> dict:
    array = np.asarray(values, np.float64).reshape(-1)
    array = array[np.isfinite(array)]
    if not len(array):
        return {
            "count": 0,
            "mean": None,
            "q10": None,
            "q50": None,
            "q90": None,
            "maximum": None,
        }
    return {
        "count": int(len(array)),
        "mean": float(array.mean()),
        "q10": float(np.quantile(array, 0.10)),
        "q50": float(np.quantile(array, 0.50)),
        "q90": float(np.quantile(array, 0.90)),
        "maximum": float(array.max()),
    }


def correlation(left: np.ndarray, right: np.ndarray) -> float | None:
    x = np.asarray(left, np.float64).reshape(-1)
    y = np.asarray(right, np.float64).reshape(-1)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x) < 2 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def original_direct_outcomes(summary: dict) -> dict[tuple[int, int], bool]:
    return {
        (int(row["task_id"]), int(episode["episode"])): bool(
            episode["direct_XY"]["success"]
        )
        for row in summary["rows"]
        for episode in row["episodes"]
    }


def audit(args) -> dict:
    protocol = load_protocol(args.protocol)
    r44_protocol = r44.load_protocol(args.r44_protocol)
    panel_args = argparse.Namespace(**vars(args))
    panel_args.protocol = args.r44_protocol
    panel = r44.load_panel(panel_args, r44_protocol)
    r55_summary = json.loads(
        resolve(protocol["pinned_inputs"]["R55_summary"]["path"]).read_text()
    )
    checks = {
        "R55_summary_passed": r55_summary.get("passed") is True,
        "R55_development_gate_passed": r55_summary.get(
            "development_gate_passed"
        ) is True,
        "forty_frozen_R44_tasks": len(panel["tasks"]) == 40,
        "four_episodes_per_task": protocol["panel"][
            "episodes_per_task"
        ] == 4,
        "one_hundred_sixty_episode_keys": len(
            original_direct_outcomes(r55_summary)
        ) == 160,
        "ten_commands": protocol["execution"]["commands_per_episode"] == 10,
        "tau_unchanged": protocol["execution"][
            "fixed_command_duration"
        ] == 100,
        "model_parameters_unchanged": not protocol[
            "model_parameters_changed"
        ],
        "native_rows_absent": not protocol["native_task_rows_loaded"],
        "sealed_hidden_absent": not protocol[
            "sealed_hidden_goal_panel_loaded"
        ],
        "task_reward_absent": not protocol["task_reward_used"],
    }
    payload = {
        "schema_version": 1,
        "audit_revision": REVISION,
        "claim_level": protocol["claim_level"],
        "declared_deviations": protocol["declared_deviations"],
        "oracle_inputs": protocol["oracle_inputs"],
        "panel": str(args.panel.resolve()),
        "panel_sha256": r39.sha256(args.panel),
        "checks": checks,
        "passed": all(checks.values()),
        "native_ogbench_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["passed"]:
        raise RuntimeError(f"R57 preflight failed: {checks}")
    return payload


def collect_direct_commands(args, protocol, panel, executor, env) -> tuple[dict, dict]:
    artifact = args.output / "direct_target_commands.npz"
    episodes_path = args.output / "direct_replay.json"
    if artifact.is_file() and episodes_path.is_file():
        episodes = json.loads(episodes_path.read_text())
        with np.load(artifact, allow_pickle=False) as stored:
            arrays = {key: np.asarray(stored[key]) for key in stored.files}
        return arrays, episodes

    collections: dict[str, list[np.ndarray | int | float | bool]] = {
        "task_id": [],
        "episode": [],
        "command_index": [],
        "start_state": [],
        "target_xy": [],
        "endpoint_state": [],
        "command_distance_m": [],
        "actual_displacement_m": [],
        "actual_target_progress_m": [],
        "actual_endpoint_target_distance_m": [],
        "actual_minimum_target_distance_m": [],
        "actual_endpoint_alive": [],
        "actual_any_point_contact": [],
    }
    episode_rows = []
    radius = float(protocol["execution"]["success_radius_m_evaluator_only"])
    for task in panel["tasks"]:
        task_id = int(task["task_id"])
        for episode in range(int(protocol["panel"]["episodes_per_task"])):
            seed = r44.r37.reset_seed(
                int(protocol["execution"]["evaluation_seed"]),
                task_id,
                episode,
            )
            state, goal = r44.reset_self_drawn_task(env, task, seed)
            executor.reset_seed(seed)
            closest = float(np.linalg.norm(state[:2] - goal))
            success = closest <= radius
            commands = 0
            for command_index in range(
                int(protocol["execution"]["commands_per_episode"])
            ):
                if success:
                    break
                start = state.copy()
                trajectory = env.execute(executor, start, goal)
                endpoint = trajectory[-1].copy()
                distance = np.linalg.norm(
                    trajectory[1:, :2] - goal[None], axis=1
                )
                contact = bool(np.any(distance <= radius))
                closest = min(closest, float(distance.min()))
                start_distance = float(np.linalg.norm(start[:2] - goal))
                endpoint_distance = float(
                    np.linalg.norm(endpoint[:2] - goal)
                )
                collections["task_id"].append(task_id)
                collections["episode"].append(episode)
                collections["command_index"].append(command_index)
                collections["start_state"].append(start)
                collections["target_xy"].append(goal.copy())
                collections["endpoint_state"].append(endpoint)
                collections["command_distance_m"].append(start_distance)
                collections["actual_displacement_m"].append(float(
                    np.linalg.norm(endpoint[:2] - start[:2])
                ))
                collections["actual_target_progress_m"].append(
                    start_distance - endpoint_distance
                )
                collections["actual_endpoint_target_distance_m"].append(
                    endpoint_distance
                )
                collections["actual_minimum_target_distance_m"].append(
                    float(distance.min())
                )
                collections["actual_endpoint_alive"].append(bool(
                    quaternion_uprightness(endpoint[None, 3:7])[0] > 0.0
                ))
                collections["actual_any_point_contact"].append(contact)
                commands += 1
                state = endpoint
                if contact:
                    success = True
                    break
            episode_rows.append({
                "task_id": task_id,
                "episode": episode,
                "reset_seed": int(seed),
                "success": bool(success),
                "commands_executed": commands,
                "minimum_distance_m": closest,
            })
        print(f"R57 direct replay task={task_id + 1}/40", flush=True)

    arrays = {
        "task_id": np.asarray(collections["task_id"], np.int16),
        "episode": np.asarray(collections["episode"], np.int8),
        "command_index": np.asarray(collections["command_index"], np.int8),
        "start_state": np.asarray(collections["start_state"], np.float32),
        "target_xy": np.asarray(collections["target_xy"], np.float32),
        "endpoint_state": np.asarray(collections["endpoint_state"], np.float32),
        "command_distance_m": np.asarray(
            collections["command_distance_m"], np.float32
        ),
        "actual_displacement_m": np.asarray(
            collections["actual_displacement_m"], np.float32
        ),
        "actual_target_progress_m": np.asarray(
            collections["actual_target_progress_m"], np.float32
        ),
        "actual_endpoint_target_distance_m": np.asarray(
            collections["actual_endpoint_target_distance_m"], np.float32
        ),
        "actual_minimum_target_distance_m": np.asarray(
            collections["actual_minimum_target_distance_m"], np.float32
        ),
        "actual_endpoint_alive": np.asarray(
            collections["actual_endpoint_alive"], bool
        ),
        "actual_any_point_contact": np.asarray(
            collections["actual_any_point_contact"], bool
        ),
    }
    atomic_npz(artifact, **arrays)
    episodes = {
        "schema_version": 1,
        "audit_revision": REVISION,
        "episodes": episode_rows,
    }
    atomic_json(episodes_path, episodes)
    return arrays, episodes


def model_predictions(planner, arrays: dict, sigma: float) -> dict:
    states = arrays["start_state"]
    commands = arrays["target_xy"]
    endpoints = arrays["endpoint_state"]
    members = len(planner.consequence.members)
    endpoint_rows, displacement_rows, progress_rows = [], [], []
    arrival_rows, near_rows, dead_rows, unsupported_rows = [], [], [], []
    start_distance = np.linalg.norm(states[:, :2] - commands, axis=1)
    for member in range(members):
        outcome = planner._model_member_outcomes(states, commands, member)
        live = outcome.live_mass
        live_total = live.sum(axis=1)
        endpoint = np.divide(
            (live[..., None] * outcome.spatial_mean_xy).sum(axis=1),
            live_total[:, None],
            out=np.full((len(states), 2), np.nan, np.float32),
            where=live_total[:, None] > 0.0,
        )
        destination_distance = np.linalg.norm(
            outcome.spatial_mean_xy - commands[:, None], axis=2
        )
        realized_distance = np.linalg.norm(
            outcome.spatial_mean_xy - endpoints[:, None, :2], axis=2
        )
        endpoint_rows.append(endpoint)
        displacement_rows.append(np.linalg.norm(endpoint - states[:, :2], axis=1))
        progress_rows.append(
            start_distance - np.linalg.norm(endpoint - commands, axis=1)
        )
        arrival_rows.append((live * (destination_distance <= sigma)).sum(axis=1))
        near_rows.append((live * (realized_distance <= sigma)).sum(axis=1))
        dead_rows.append(outcome.dead_mass)
        unsupported_rows.append(outcome.truncated_mass)
    return {
        "member_endpoint_xy": np.stack(endpoint_rows, axis=1).astype(np.float32),
        "member_displacement_m": np.stack(displacement_rows, axis=1).astype(
            np.float32
        ),
        "member_target_progress_m": np.stack(progress_rows, axis=1).astype(
            np.float32
        ),
        "member_target_arrival_probability": np.stack(
            arrival_rows, axis=1
        ).astype(np.float32),
        "member_live_mass_near_actual_endpoint": np.stack(
            near_rows, axis=1
        ).astype(np.float32),
        "member_dead_mass": np.stack(dead_rows, axis=1).astype(np.float32),
        "member_unsupported_mass": np.stack(
            unsupported_rows, axis=1
        ).astype(np.float32),
    }


def selected_waypoint_calibration(summary: dict) -> dict:
    rows = [
        episode["R40"]["selected_command_landing_calibration"]
        for task in summary["rows"]
        for episode in task["episodes"]
        if episode["R40"]["selected_command_landing_calibration"].get(
            "observations", 0
        )
    ]
    count = sum(int(row["observations"]) for row in rows)

    def weighted(key: str) -> float | None:
        if not count:
            return None
        return float(sum(
            int(row["observations"]) * float(row[key]) for row in rows
        ) / count)

    return {
        "observations": int(count),
        "observed_destination_arrival_rate": weighted(
            "observed_destination_arrival_rate"
        ),
        "pessimistic_predicted_destination_arrival_mean": weighted(
            "pessimistic_predicted_destination_arrival_mean"
        ),
        "observed_inversion_rate": weighted("observed_inversion_rate"),
        "predicted_inversion_rate_mean": weighted(
            "predicted_inversion_rate_mean"
        ),
    }


def summarize_direct(arrays: dict, predictions: dict, sigma: float) -> dict:
    endpoint = predictions["member_endpoint_xy"]
    ensemble_endpoint = np.nanmean(endpoint, axis=1)
    ensemble_spread = np.sqrt(np.nanmean(np.square(
        np.linalg.norm(endpoint - ensemble_endpoint[:, None], axis=2)
    ), axis=1))
    displacement = predictions["member_displacement_m"]
    progress = predictions["member_target_progress_m"]
    arrival = predictions["member_target_arrival_probability"]
    near_actual = predictions["member_live_mass_near_actual_endpoint"]
    dead = predictions["member_dead_mass"]
    unsupported = predictions["member_unsupported_mass"]
    actual_dead = (~arrays["actual_endpoint_alive"]).astype(np.float32)
    actual_endpoint_arrival = (
        arrays["actual_endpoint_alive"]
        & (arrays["actual_endpoint_target_distance_m"] <= sigma)
    ).astype(np.float32)
    predicted_dead = dead.mean(axis=1)
    pessimistic_arrival = arrival.min(axis=1)
    ensemble_mean_arrival = arrival.mean(axis=1)
    endpoint_error = np.linalg.norm(
        ensemble_endpoint - arrays["endpoint_state"][:, :2], axis=1
    )
    displacement_prediction = np.nanmean(displacement, axis=1)
    progress_prediction = np.nanmean(progress, axis=1)
    return {
        "commands": int(len(arrays["task_id"])),
        "command_distance_m": distribution(arrays["command_distance_m"]),
        "actual_displacement_m": distribution(arrays["actual_displacement_m"]),
        "predicted_displacement_m_ensemble_mean": distribution(
            displacement_prediction
        ),
        "predicted_minus_actual_displacement_m": distribution(
            displacement_prediction - arrays["actual_displacement_m"]
        ),
        "actual_target_progress_m": distribution(
            arrays["actual_target_progress_m"]
        ),
        "predicted_target_progress_m_ensemble_mean": distribution(
            progress_prediction
        ),
        "predicted_minus_actual_target_progress_m": distribution(
            progress_prediction - arrays["actual_target_progress_m"]
        ),
        "ensemble_endpoint_error_m": distribution(endpoint_error),
        "between_member_endpoint_spread_m": distribution(ensemble_spread),
        "live_mass_near_actual_endpoint_ensemble_mean": distribution(
            near_actual.mean(axis=1)
        ),
        "observed_endpoint_arrival_at_landing_sigma": float(
            actual_endpoint_arrival.mean()
        ),
        "predicted_endpoint_arrival_ensemble_mean": float(
            ensemble_mean_arrival.mean()
        ),
        "predicted_endpoint_arrival_pessimistic_mean": float(
            pessimistic_arrival.mean()
        ),
        "endpoint_arrival_pessimistic_brier": float(np.mean(np.square(
            pessimistic_arrival - actual_endpoint_arrival
        ))),
        "observed_any_point_evaluator_contact_rate_per_command": float(
            arrays["actual_any_point_contact"].mean()
        ),
        "any_point_contact_but_not_endpoint_arrival_count": int(np.sum(
            arrays["actual_any_point_contact"].astype(bool)
            & ~actual_endpoint_arrival.astype(bool)
        )),
        "observed_endpoint_inversion_rate": float(actual_dead.mean()),
        "predicted_dead_mass_mean": float(predicted_dead.mean()),
        "dead_mass_brier": float(np.mean(np.square(
            predicted_dead - actual_dead
        ))),
        "dead_mass_auc": r52.rank_auc(predicted_dead, actual_dead),
        "unsupported_mass_ensemble_mean": distribution(
            unsupported.mean(axis=1)
        ),
        "member_displacement_mean_m": np.nanmean(
            displacement, axis=0
        ).astype(float).tolist(),
        "member_target_progress_mean_m": np.nanmean(
            progress, axis=0
        ).astype(float).tolist(),
        "member_dead_mass_mean": dead.mean(axis=0).astype(float).tolist(),
        "command_distance_correlations": {
            "with_endpoint_error": correlation(
                arrays["command_distance_m"], endpoint_error
            ),
            "with_ensemble_spread": correlation(
                arrays["command_distance_m"], ensemble_spread
            ),
            "with_live_mass_near_actual_endpoint": correlation(
                arrays["command_distance_m"], near_actual.mean(axis=1)
            ),
        },
    }


def evaluate(args) -> dict:
    protocol = load_protocol(args.protocol)
    preflight = audit(args)
    report_path = args.output / "report.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text())
        if report.get("audit_revision") != REVISION:
            raise RuntimeError("saved R57 report has another revision")
        print(json.dumps(report, indent=2, sort_keys=True))
        return report

    r44_protocol = r44.load_protocol(args.r44_protocol)
    panel_args = argparse.Namespace(**vars(args))
    panel_args.protocol = args.r44_protocol
    panel = r44.load_panel(panel_args, r44_protocol)
    r55_protocol = r55.load_protocol(args.r55_protocol)
    runtime_args = argparse.Namespace(**vars(args))
    runtime_args.protocol = args.r55_protocol
    planner, executor, env, _summary = r55.load_runtime(
        runtime_args, r55_protocol
    )
    try:
        arrays, replay = collect_direct_commands(
            args, protocol, panel, executor, env
        )
    finally:
        env.close()

    r55_summary = json.loads(
        resolve(protocol["pinned_inputs"]["R55_summary"]["path"]).read_text()
    )
    original = original_direct_outcomes(r55_summary)
    replay_outcomes = {
        (int(row["task_id"]), int(row["episode"])): bool(row["success"])
        for row in replay["episodes"]
    }
    sigma = float(planner.transition_report["landing_alias_radius_m"]) / float(
        json.loads(args.preparation_protocol.read_text())[
            "alignment_controller"
        ]["landing_alias_truncation_sigmas"]
    )
    predictions = model_predictions(planner, arrays, sigma)
    prediction_path = args.output / "direct_target_predictions.npz"
    atomic_npz(prediction_path, **predictions)
    direct = summarize_direct(arrays, predictions, sigma)
    selected = selected_waypoint_calibration(r55_summary)
    checks = {
        "preflight_passed": preflight["passed"] is True,
        "direct_replay_has_all_episode_keys": set(replay_outcomes) == set(original),
        "direct_replay_matches_R55_outcomes": replay_outcomes == original,
        "at_least_one_direct_target_command": len(arrays["task_id"]) > 0,
        "all_full_states_are_29D": arrays["start_state"].shape[1:] == (29,)
        and arrays["endpoint_state"].shape[1:] == (29,),
        "all_model_predictions_finite": all(
            np.isfinite(value).all() for value in predictions.values()
        ),
        "no_model_or_training_change": protocol["model_parameters_changed"]
        is False and protocol["training_performed"] is False,
        "native_rows_not_loaded": True,
        "sealed_hidden_not_loaded": True,
    }
    payload = {
        "schema_version": 1,
        "audit_revision": REVISION,
        "claim_level": protocol["claim_level"],
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": r39.sha256(args.protocol),
        "landing_sigma_m": sigma,
        "direct_target_commands": direct,
        "R55_selected_waypoint_commands_reference": selected,
        "direct_replay": str((args.output / "direct_replay.json").resolve()),
        "direct_replay_sha256": r39.sha256(args.output / "direct_replay.json"),
        "command_artifact": str(
            (args.output / "direct_target_commands.npz").resolve()
        ),
        "command_artifact_sha256": r39.sha256(
            args.output / "direct_target_commands.npz"
        ),
        "prediction_artifact": str(prediction_path.resolve()),
        "prediction_artifact_sha256": r39.sha256(prediction_path),
        "predeclared_reading": protocol["predeclared_reading"],
        "checks": checks,
        "passed": all(checks.values()),
        "native_ogbench_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
    }
    atomic_json(report_path, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["passed"]:
        raise RuntimeError(f"R57 evaluation checks failed: {checks}")
    return payload


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser()
    value.add_argument("command", choices=("audit", "evaluate"))
    value.add_argument("--protocol", type=Path, default=PROTOCOL)
    value.add_argument("--r55-protocol", type=Path, required=True)
    value.add_argument("--r44-protocol", type=Path, required=True)
    value.add_argument("--preparation", type=Path, required=True)
    value.add_argument("--preparation-protocol", type=Path, required=True)
    value.add_argument("--preparation-seed", type=int, default=0)
    value.add_argument("--executor-freeze", type=Path, required=True)
    value.add_argument("--train-dataset", type=Path, required=True)
    value.add_argument("--validation-dataset", type=Path, required=True)
    value.add_argument("--panel", type=Path, required=True)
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
