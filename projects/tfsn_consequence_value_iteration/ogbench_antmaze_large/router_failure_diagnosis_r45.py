#!/usr/bin/env python3
"""Posthoc localization of R40 failures in the frozen R44 logs."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    first_arrival_router_r36 as r36,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    router_efficiency_r34 as r34,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.audit_executor import (
    sha256,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_bootstrap import (
    atomic_json,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = HERE / "R40_FAILURE_DIAGNOSIS_PROTOCOL_R45.json"


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def finite_mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def finite_median(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None


def fraction(numerator: int, denominator: int) -> float | None:
    return float(numerator / denominator) if denominator else None


def cell_label(native, xy: np.ndarray) -> str:
    xy = np.asarray(xy, np.float64).reshape(2)
    column = int(np.rint((xy[0] + float(native._offset_x)) / float(native._maze_unit)))
    row = int(np.rint((xy[1] + float(native._offset_y)) / float(native._maze_unit)))
    maze = np.asarray(native.maze_map)
    row = int(np.clip(row, 0, maze.shape[0] - 1))
    column = int(np.clip(column, 0, maze.shape[1] - 1))
    return f"r{row:02d}_c{column:02d}"


def top_counts(counter: Counter, native, limit: int = 12) -> list[dict]:
    rows = []
    for cell, count in sorted(
        counter.items(), key=lambda item: (-item[1], item[0])
    )[:limit]:
        row, column = (int(value) for value in str(cell)[1:].split("_c"))
        rows.append({
            "cell": str(cell),
            "cell_center_xy": [
                column * float(native._maze_unit) - float(native._offset_x),
                row * float(native._maze_unit) - float(native._offset_y),
            ],
            "count": int(count),
        })
    return rows


def command_rows(episode: dict, geometry, native, sigma: float) -> list[dict]:
    result = []
    previous = []
    commands = episode["commands"]
    if commands:
        previous.append(np.asarray(commands[0]["start_xy"], np.float64))
    for command in commands:
        start = np.asarray(command["start_xy"], np.float64)
        endpoint = np.asarray(command["endpoint_xy"], np.float64)
        command_xy = np.asarray(command["command_xy"], np.float64)
        destination = np.asarray(command["selected_destination_xy"], np.float64)
        displacement = float(np.linalg.norm(endpoint - start))
        destination_error = float(np.linalg.norm(endpoint - destination))
        revisit_distance = (
            float(min(np.linalg.norm(endpoint - item) for item in previous))
            if previous else float("inf")
        )
        command_crosses = not bool(geometry.visible(start[None], command_xy)[0])
        destination_crosses = not bool(
            geometry.visible(start[None], destination)[0]
        )
        progress = float(command["signed_geodesic_progress_m"])
        arrived = destination_error <= sigma
        row = {
            "command_index": int(command["command_index"]),
            "start_cell": cell_label(native, start),
            "command_cell": cell_label(native, command_xy),
            "destination_cell": cell_label(native, destination),
            "endpoint_cell": cell_label(native, endpoint),
            "displacement_m": displacement,
            "destination_error_m": destination_error,
            "arrived_at_selected_destination": bool(arrived),
            "low_motion_at_landing_sigma": bool(displacement <= sigma),
            "endpoint_revisit_at_landing_sigma": bool(revisit_distance <= sigma),
            "revisit_distance_m": revisit_distance,
            "signed_geodesic_progress_m": progress,
            "negative_geodesic_progress": bool(progress < 0.0),
            "nonpositive_geodesic_progress": bool(progress <= 0.0),
            "forward_progress_despite_destination_miss": bool(
                not arrived and progress > 0.0
            ),
            "straight_command_segment_crosses_wall": bool(command_crosses),
            "straight_destination_segment_crosses_wall": bool(destination_crosses),
        }
        result.append(row)
        previous.append(endpoint)
    return result


def top_transition_families(
    rows: list[dict], target_field: str, limit: int = 16
) -> list[dict]:
    grouped: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        grouped.setdefault(
            (row["start_cell"], row[target_field]), []
        ).append(row)
    result = []
    for (start, target), members in sorted(
        grouped.items(), key=lambda item: (-len(item[1]), item[0])
    )[:limit]:
        result.append({
            "start_cell": start,
            "target_cell": target,
            "commands": len(members),
            "arrived_fraction": fraction(sum(
                row["arrived_at_selected_destination"] for row in members
            ), len(members)),
            "low_motion_fraction": fraction(sum(
                row["low_motion_at_landing_sigma"] for row in members
            ), len(members)),
            "revisit_fraction": fraction(sum(
                row["endpoint_revisit_at_landing_sigma"] for row in members
            ), len(members)),
            "negative_progress_fraction": fraction(sum(
                row["negative_geodesic_progress"] for row in members
            ), len(members)),
            "wall_crossing_fraction": fraction(sum(
                row[
                    "straight_command_segment_crosses_wall"
                    if target_field == "command_cell"
                    else "straight_destination_segment_crosses_wall"
                ]
                for row in members
            ), len(members)),
            "mean_signed_geodesic_progress_m": finite_mean([
                row["signed_geodesic_progress_m"] for row in members
            ]),
        })
    return result


def summarize_commands(rows: list[dict]) -> dict:
    count = len(rows)
    boolean_fields = [
        "arrived_at_selected_destination",
        "low_motion_at_landing_sigma",
        "endpoint_revisit_at_landing_sigma",
        "negative_geodesic_progress",
        "nonpositive_geodesic_progress",
        "forward_progress_despite_destination_miss",
        "straight_command_segment_crosses_wall",
        "straight_destination_segment_crosses_wall",
    ]
    result = {"commands": int(count)}
    for field in boolean_fields:
        total = sum(bool(row[field]) for row in rows)
        result[f"{field}_count"] = int(total)
        result[f"{field}_fraction"] = fraction(total, count)
    missed = [row for row in rows if not row["arrived_at_selected_destination"]]
    result.update({
        "mean_displacement_m": finite_mean([row["displacement_m"] for row in rows]),
        "median_displacement_m": finite_median([row["displacement_m"] for row in rows]),
        "mean_signed_geodesic_progress_m": finite_mean(
            [row["signed_geodesic_progress_m"] for row in rows]
        ),
        "median_signed_geodesic_progress_m": finite_median(
            [row["signed_geodesic_progress_m"] for row in rows]
        ),
        "destination_miss_mean_signed_geodesic_progress_m": finite_mean(
            [row["signed_geodesic_progress_m"] for row in missed]
        ),
        "destination_miss_median_signed_geodesic_progress_m": finite_median(
            [row["signed_geodesic_progress_m"] for row in missed]
        ),
    })
    return result


def load_inputs(protocol_path: Path) -> tuple[dict, dict, dict, float]:
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("protocol_id") != "tfsn_ogbench_antmaze_large_r40_failure_diagnosis_r45":
        raise RuntimeError("R45 protocol id changed")
    loaded = {}
    for key, item in protocol["inputs"].items():
        path = resolve(item["path"])
        if sha256(path) != item["sha256"]:
            raise RuntimeError(f"R45 pinned input changed: {key}")
        loaded[key] = json.loads(path.read_text())
    summary = loaded["R44_summary"]
    panel = loaded["R44_panel"]
    consequence = loaded["preparation_consequence_summary"]
    if summary.get("evaluation_revision") != "tfsn_ogbench_antmaze_large_hard_topological_routing_r44":
        raise RuntimeError("R45 input is not the R44 summary")
    if panel.get("native_ogbench_task_rows_loaded") is not False:
        raise RuntimeError("R45 panel accessed native rows")
    sigma = float(consequence["landing_sigma_m"])
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise RuntimeError("R45 landing sigma is invalid")
    return protocol, summary, panel, sigma


def evaluate(args: argparse.Namespace) -> dict:
    protocol, summary, panel, sigma = load_inputs(args.protocol)
    tasks = {int(row["task_id"]): row for row in panel["tasks"]}
    env = r36.r29.RewardFreeLargeEnv()
    try:
        geometry = r34.MazeVisibilityGeodesic(env.native)
        native = env.native
        episodes = []
        for task_row in summary["rows"]:
            task_id = int(task_row["task_id"])
            task = tasks[task_id]
            for paired in task_row["episodes"]:
                routed = paired["R40"]
                direct = paired["direct_XY"]
                commands = command_rows(routed, geometry, native, sigma)
                calibration = routed["selected_command_landing_calibration"]
                observed_inversion_rate = float(
                    calibration.get("observed_inversion_rate", 0.0)
                )
                success = bool(routed["success"])
                direct_success = bool(direct["success"])
                if success and direct_success:
                    pair_outcome = "both_success"
                elif success:
                    pair_outcome = "R40_only"
                elif direct_success:
                    pair_outcome = "direct_XY_only"
                else:
                    pair_outcome = "both_fail"
                minimum = float(routed["minimum_distance_m"])
                if success:
                    failure_partition = None
                elif observed_inversion_rate > 0.0:
                    failure_partition = "inversion_affected"
                elif minimum <= sigma:
                    failure_partition = "precision_near_miss_without_observed_inversion"
                else:
                    failure_partition = "far_route_failure_without_observed_inversion"
                episodes.append({
                    "task_id": task_id,
                    "base_route": int(task["base_route"]),
                    "direction": task["direction"],
                    "start_ij": task["start_ij"],
                    "goal_ij": task["goal_ij"],
                    "start_topology": task["start_topology"],
                    "goal_topology": task["goal_topology"],
                    "episode": int(paired["episode"]),
                    "reset_seed": int(paired["reset_seed"]),
                    "pair_outcome": pair_outcome,
                    "R40_success": success,
                    "direct_XY_success": direct_success,
                    "failure_partition": failure_partition,
                    "minimum_goal_distance_m": minimum,
                    "initial_geodesic_m": float(
                        routed["commands"][0]["start_geodesic_m"]
                    ),
                    "final_geodesic_m": float(
                        routed["commands"][-1]["endpoint_geodesic_m"]
                    ),
                    "episode_signed_geodesic_progress_m": float(
                        routed["signed_geodesic_progress_m"]
                    ),
                    "observed_inversion_rate": observed_inversion_rate,
                    "predicted_inversion_probability": float(
                        calibration.get("predicted_inversion_rate_mean", 0.0)
                    ),
                    "first_selected_score": float(
                        routed["commands"][0]["selected_score"]
                    ),
                    "commands": commands,
                })
    finally:
        env.close()

    failures = [row for row in episodes if not row["R40_success"]]
    successes = [row for row in episodes if row["R40_success"]]
    direct_only = [row for row in failures if row["direct_XY_success"]]
    both_fail = [row for row in failures if not row["direct_XY_success"]]
    all_commands = [command for row in episodes for command in row["commands"]]
    failure_commands = [command for row in failures for command in row["commands"]]
    success_commands = [command for row in successes for command in row["commands"]]

    partitions = Counter(row["failure_partition"] for row in failures)
    failed_tasks = Counter(row["task_id"] for row in failures)
    failed_routes = Counter(row["base_route"] for row in failures)
    failed_start_cells = Counter(command["start_cell"] for command in failure_commands)
    wall_start_cells = Counter(
        command["start_cell"] for command in failure_commands
        if command["straight_command_segment_crosses_wall"]
    )
    revisit_cells = Counter(
        command["endpoint_cell"] for command in failure_commands
        if command["endpoint_revisit_at_landing_sigma"]
    )
    low_motion_cells = Counter(
        command["start_cell"] for command in failure_commands
        if command["low_motion_at_landing_sigma"]
    )

    per_task = []
    for task_id in sorted(tasks):
        rows = [row for row in episodes if row["task_id"] == task_id]
        task_failures = [row for row in rows if not row["R40_success"]]
        if not task_failures:
            continue
        commands = [item for row in task_failures for item in row["commands"]]
        per_task.append({
            "task_id": task_id,
            "base_route": int(tasks[task_id]["base_route"]),
            "direction": tasks[task_id]["direction"],
            "start_ij": tasks[task_id]["start_ij"],
            "goal_ij": tasks[task_id]["goal_ij"],
            "start_topology": tasks[task_id]["start_topology"],
            "goal_topology": tasks[task_id]["goal_topology"],
            "R40_failures": len(task_failures),
            "direct_XY_successes_among_R40_failures": sum(
                row["direct_XY_success"] for row in task_failures
            ),
            "failure_partitions": dict(sorted(Counter(
                row["failure_partition"] for row in task_failures
            ).items())),
            "mean_minimum_goal_distance_m": finite_mean(
                [row["minimum_goal_distance_m"] for row in task_failures]
            ),
            "mean_episode_signed_geodesic_progress_m": finite_mean(
                [row["episode_signed_geodesic_progress_m"] for row in task_failures]
            ),
            "command_diagnostics": summarize_commands(commands),
        })
    per_task.sort(key=lambda row: (-row["R40_failures"], row["task_id"]))

    failure_episode_rows = []
    for row in failures:
        command_summary = summarize_commands(row["commands"])
        failure_episode_rows.append({
            key: row[key] for key in (
                "task_id", "base_route", "direction", "episode", "reset_seed",
                "pair_outcome", "failure_partition", "minimum_goal_distance_m",
                "initial_geodesic_m", "final_geodesic_m",
                "episode_signed_geodesic_progress_m", "observed_inversion_rate",
                "predicted_inversion_probability", "first_selected_score",
            )
        } | {"command_diagnostics": command_summary})

    payload = {
        "schema_version": 1,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256(args.protocol),
        "method_revision_under_diagnosis": protocol[
            "method_revision_under_diagnosis"
        ],
        "claim_level": protocol["claim_level"],
        "declared_deviations": protocol["declared_deviations"],
        "oracle_inputs": protocol["oracle_inputs"],
        "source_R44_summary_sha256": protocol["inputs"]["R44_summary"]["sha256"],
        "landing_sigma_m": sigma,
        "episodes": len(episodes),
        "R40_failed_episodes": len(failures),
        "R40_successful_episodes": len(successes),
        "failure_partitions_are_observed_signatures_not_proven_causes": True,
        "failure_partitions": dict(sorted(partitions.items())),
        "paired_outcomes_within_R40_failures": {
            "direct_XY_only": len(direct_only),
            "both_fail": len(both_fail),
        },
        "failure_episode_metrics": {
            "mean_minimum_goal_distance_m": finite_mean(
                [row["minimum_goal_distance_m"] for row in failures]
            ),
            "median_minimum_goal_distance_m": finite_median(
                [row["minimum_goal_distance_m"] for row in failures]
            ),
            "mean_episode_signed_geodesic_progress_m": finite_mean(
                [row["episode_signed_geodesic_progress_m"] for row in failures]
            ),
            "mean_first_selected_score": finite_mean(
                [row["first_selected_score"] for row in failures]
            ),
            "mean_predicted_inversion_probability": finite_mean(
                [row["predicted_inversion_probability"] for row in failures]
            ),
            "mean_observed_inversion_rate": finite_mean(
                [row["observed_inversion_rate"] for row in failures]
            ),
        },
        "successful_episode_metrics": {
            "mean_first_selected_score": finite_mean(
                [row["first_selected_score"] for row in successes]
            ),
            "mean_predicted_inversion_probability": finite_mean(
                [row["predicted_inversion_probability"] for row in successes]
            ),
            "mean_observed_inversion_rate": finite_mean(
                [row["observed_inversion_rate"] for row in successes]
            ),
        },
        "command_diagnostics": {
            "all_R40": summarize_commands(all_commands),
            "R40_successful_episodes": summarize_commands(success_commands),
            "R40_failed_episodes": summarize_commands(failure_commands),
            "direct_XY_only_failures": summarize_commands([
                command for row in direct_only for command in row["commands"]
            ]),
            "both_fail": summarize_commands([
                command for row in both_fail for command in row["commands"]
            ]),
        },
        "localization": {
            "tasks_with_failures": [
                {"task_id": int(key), "failures": int(value)}
                for key, value in sorted(
                    failed_tasks.items(), key=lambda item: (-item[1], item[0])
                )
            ],
            "base_routes_with_failures": [
                {"base_route": int(key), "failures": int(value)}
                for key, value in sorted(
                    failed_routes.items(), key=lambda item: (-item[1], item[0])
                )
            ],
            "failed_episode_command_start_cells": top_counts(
                failed_start_cells, native
            ),
            "wall_facing_command_start_cells": top_counts(
                wall_start_cells, native
            ),
            "revisited_endpoint_cells": top_counts(revisit_cells, native),
            "low_motion_command_start_cells": top_counts(
                low_motion_cells, native
            ),
            "repeated_command_cell_transition_families": (
                top_transition_families(failure_commands, "command_cell")
            ),
            "repeated_selected_destination_cell_transition_families": (
                top_transition_families(failure_commands, "destination_cell")
            ),
        },
        "per_task_failures": per_task,
        "failure_episodes": failure_episode_rows,
        "no_new_evaluation": True,
        "task_reward_used": False,
        "native_task_rows_loaded": False,
        "native_task_coordinates_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "projects/tfsn_consequence_value_iteration/results/"
        "ogbench_antmaze_large_r18/r40_failure_diagnosis_r45/report.json",
    )
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
