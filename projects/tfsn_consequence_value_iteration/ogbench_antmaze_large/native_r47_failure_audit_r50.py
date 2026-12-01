#!/usr/bin/env python3
"""Posthoc localization of the remaining R49 seed-0 native failures."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    router_efficiency_r34 as r34,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    router_failure_diagnosis_r45 as r45,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.audit_executor import (
    sha256,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_bootstrap import (
    atomic_json,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.executor import (
    RewardFreeLargeEnv,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = HERE / "NATIVE_R47_FAILURE_AUDIT_PROTOCOL_R50.json"
AUDIT_REVISION = "tfsn_ogbench_antmaze_large_native_r47_seed0_failure_audit_r50"


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def fraction(numerator: int, denominator: int) -> float | None:
    return float(numerator / denominator) if denominator else None


def finite_mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def finite_median(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None


def quantiles(values: list[float]) -> dict | None:
    if not values:
        return None
    array = np.asarray(values, np.float64)
    return {
        "q10": float(np.quantile(array, 0.10)),
        "q25": float(np.quantile(array, 0.25)),
        "q50": float(np.quantile(array, 0.50)),
        "q75": float(np.quantile(array, 0.75)),
        "q90": float(np.quantile(array, 0.90)),
    }


def load_protocol(path: Path = PROTOCOL) -> dict:
    value = json.loads(Path(path).read_text())
    expected = {
        "protocol_id": AUDIT_REVISION,
        "evaluation_revision_under_diagnosis": (
            "tfsn_ogbench_antmaze_large_native_r47_multiseed_r49"
        ),
        "method_revision_under_diagnosis": (
            "tfsn_ogbench_antmaze_large_explicit_unsupported_landing_r40"
        ),
        "preparation_revision_under_diagnosis": (
            "tfsn_ogbench_antmaze_large_r40_routing_aligned_preparation_r47"
        ),
        "preparation_seed": 0,
        "native_task_rows_reopened": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
    }
    for key, item in expected.items():
        if value.get(key) != item:
            raise RuntimeError(f"R50 protocol has another {key}")
    reference = resolve(value["method_reference"])
    if sha256(reference) != value["method_reference_sha256"]:
        raise RuntimeError("R50 method reference changed")
    for name, item in value["pinned_inputs"].items():
        path = resolve(item["path"])
        if sha256(path) != item["sha256"]:
            raise RuntimeError(f"R50 pinned input changed: {name}")
    return value


def classify_failure(
    episode: dict, landing_sigma: float, success_radius: float
) -> str | None:
    if bool(episode["success"]):
        return None
    observed_inversion = float(
        episode["selected_command_landing_calibration"][
            "observed_inversion_rate"
        ]
    )
    if observed_inversion > 0.0:
        return "inversion_affected"
    minimum = float(episode["minimum_goal_distance_m"])
    if minimum <= success_radius:
        raise RuntimeError("failed R49 episode entered the evaluator success radius")
    if minimum <= landing_sigma:
        return "precision_near_miss_without_observed_inversion"
    return "far_route_failure_without_observed_inversion"


def annotate_commands(
    episode: dict,
    geodesic: r34.MazeVisibilityGeodesic,
    native,
    landing_sigma: float,
) -> list[dict]:
    commands = episode["commands"]
    if not commands:
        return []
    goal = np.asarray(episode["goal_xy"], np.float64)
    starts = np.asarray([row["start_xy"] for row in commands], np.float64)
    endpoints = np.asarray([row["endpoint_xy"] for row in commands], np.float64)
    destinations = np.asarray(
        [row["selected_destination_xy"] for row in commands], np.float64
    )
    commanded = np.asarray([row["command_xy"] for row in commands], np.float64)
    distances = geodesic.distance(
        np.concatenate((starts, endpoints), axis=0), goal
    )
    start_distance = distances[: len(commands)]
    endpoint_distance = distances[len(commands) :]
    seen = [starts[0]]
    result = []
    for index, source in enumerate(commands):
        start = starts[index]
        endpoint = endpoints[index]
        destination = destinations[index]
        command = commanded[index]
        progress = float(start_distance[index] - endpoint_distance[index])
        displacement = float(np.linalg.norm(endpoint - start))
        destination_error = float(np.linalg.norm(endpoint - destination))
        revisit_distance = float(min(
            np.linalg.norm(endpoint - previous) for previous in seen
        ))
        result.append({
            "command_index": int(source["command_index"]),
            "primitive_steps": int(source["primitive_steps"]),
            "start_cell": r45.cell_label(native, start),
            "command_cell": r45.cell_label(native, command),
            "destination_cell": r45.cell_label(native, destination),
            "endpoint_cell": r45.cell_label(native, endpoint),
            "displacement_m": displacement,
            "destination_error_m": destination_error,
            "arrived_at_selected_destination": bool(
                destination_error <= landing_sigma
            ),
            "low_motion_at_landing_sigma": bool(
                displacement <= landing_sigma
            ),
            "endpoint_revisit_at_landing_sigma": bool(
                revisit_distance <= landing_sigma
            ),
            "revisit_distance_m": revisit_distance,
            "start_geodesic_m": float(start_distance[index]),
            "endpoint_geodesic_m": float(endpoint_distance[index]),
            "signed_geodesic_progress_m": progress,
            "signed_geodesic_progress_per_100_steps_m": float(
                progress * 100.0 / int(source["primitive_steps"])
            ),
            "negative_geodesic_progress": bool(progress < 0.0),
            "nonpositive_geodesic_progress": bool(progress <= 0.0),
            "forward_progress_despite_destination_miss": bool(
                destination_error > landing_sigma and progress > 0.0
            ),
            "straight_command_segment_crosses_wall": bool(
                not geodesic.visible(start[None], command)[0]
            ),
            "straight_destination_segment_crosses_wall": bool(
                not geodesic.visible(start[None], destination)[0]
            ),
            "selected_score": float(source["selected_score"]),
            "selected_unsupported_mass_mean": float(
                source["selected_unsupported_mass_mean"]
            ),
        })
        seen.append(endpoint)
    return result


def summarize_commands(rows: list[dict]) -> dict:
    count = len(rows)
    steps = sum(int(row["primitive_steps"]) for row in rows)
    boolean_fields = (
        "arrived_at_selected_destination",
        "low_motion_at_landing_sigma",
        "endpoint_revisit_at_landing_sigma",
        "negative_geodesic_progress",
        "nonpositive_geodesic_progress",
        "forward_progress_despite_destination_miss",
        "straight_command_segment_crosses_wall",
        "straight_destination_segment_crosses_wall",
    )
    result = {"commands": int(count), "primitive_steps": int(steps)}
    for field in boolean_fields:
        total = sum(bool(row[field]) for row in rows)
        result[f"{field}_count"] = int(total)
        result[f"{field}_fraction"] = fraction(total, count)
    progress = [float(row["signed_geodesic_progress_m"]) for row in rows]
    displacement = [float(row["displacement_m"]) for row in rows]
    destination_error = [float(row["destination_error_m"]) for row in rows]
    unsupported = [
        float(row["selected_unsupported_mass_mean"]) for row in rows
    ]
    result.update({
        "aggregate_signed_geodesic_progress_m": float(sum(progress)),
        "aggregate_signed_geodesic_progress_per_100_steps_m": (
            float(sum(progress) * 100.0 / steps) if steps else None
        ),
        "mean_signed_geodesic_progress_m": finite_mean(progress),
        "median_signed_geodesic_progress_m": finite_median(progress),
        "mean_displacement_m": finite_mean(displacement),
        "median_displacement_m": finite_median(displacement),
        "destination_error_m_quantiles": quantiles(destination_error),
        "selected_unsupported_mass_mean": finite_mean(unsupported),
        "selected_unsupported_mass_maximum": (
            float(max(unsupported)) if unsupported else None
        ),
    })
    return result


def calibration_summary(episodes: list[dict]) -> dict:
    observations = 0
    observed_arrivals = 0.0
    predicted_arrivals = 0.0
    observed_inversions = 0.0
    predicted_inversions = 0.0
    for episode in episodes:
        row = episode["selected_command_landing_calibration"]
        count = int(row["observations"])
        observations += count
        observed_arrivals += count * float(
            row["observed_destination_arrival_rate"]
        )
        predicted_arrivals += count * float(
            row["pessimistic_predicted_destination_arrival_mean"]
        )
        observed_inversions += count * float(row["observed_inversion_rate"])
        predicted_inversions += count * float(
            row["predicted_inversion_rate_mean"]
        )
    return {
        "noncensored_observations": int(observations),
        "observed_destination_arrival_rate": (
            float(observed_arrivals / observations) if observations else None
        ),
        "predicted_destination_arrival_rate": (
            float(predicted_arrivals / observations) if observations else None
        ),
        "observed_inversion_rate": (
            float(observed_inversions / observations) if observations else None
        ),
        "predicted_inversion_rate": (
            float(predicted_inversions / observations) if observations else None
        ),
    }


def score_auc(successes: list[dict], failures: list[dict]) -> float | None:
    if not successes or not failures:
        return None
    good = np.asarray([row["starting_value"] for row in successes], np.float64)
    bad = np.asarray([row["starting_value"] for row in failures], np.float64)
    difference = good[:, None] - bad[None]
    return float((np.sum(difference > 0.0) + 0.5 * np.sum(difference == 0.0)) / difference.size)


def summarize_episodes(rows: list[dict]) -> dict:
    return {
        "episodes": len(rows),
        "mean_starting_value": finite_mean([
            float(row["starting_value"]) for row in rows
        ]),
        "mean_minimum_goal_distance_m": finite_mean([
            float(row["minimum_goal_distance_m"]) for row in rows
        ]),
        "minimum_goal_distance_m_quantiles": quantiles([
            float(row["minimum_goal_distance_m"]) for row in rows
        ]),
        "inversion_affected_episodes": sum(
            float(row["selected_command_landing_calibration"][
                "observed_inversion_rate"
            ]) > 0.0
            for row in rows
        ),
        "mean_observed_inversion_rate": finite_mean([
            float(row["selected_command_landing_calibration"][
                "observed_inversion_rate"
            ])
            for row in rows
        ]),
        "mean_predicted_inversion_rate": finite_mean([
            float(row["selected_command_landing_calibration"][
                "predicted_inversion_rate_mean"
            ])
            for row in rows
        ]),
        "selected_landing_calibration": calibration_summary(rows),
    }


def top_transition_families(rows: list[dict], limit: int = 12) -> list[dict]:
    grouped: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        grouped.setdefault(
            (row["start_cell"], row["destination_cell"]), []
        ).append(row)
    result = []
    for (start, destination), members in sorted(
        grouped.items(), key=lambda item: (-len(item[1]), item[0])
    )[:limit]:
        result.append({
            "start_cell": start,
            "selected_destination_cell": destination,
            "commands": len(members),
            "arrival_fraction": fraction(sum(
                row["arrived_at_selected_destination"] for row in members
            ), len(members)),
            "revisit_fraction": fraction(sum(
                row["endpoint_revisit_at_landing_sigma"] for row in members
            ), len(members)),
            "negative_progress_fraction": fraction(sum(
                row["negative_geodesic_progress"] for row in members
            ), len(members)),
            "straight_destination_wall_crossing_fraction": fraction(sum(
                row["straight_destination_segment_crosses_wall"]
                for row in members
            ), len(members)),
            "mean_signed_geodesic_progress_m": finite_mean([
                row["signed_geodesic_progress_m"] for row in members
            ]),
        })
    return result


def evaluate(args: argparse.Namespace) -> dict:
    protocol = load_protocol(args.protocol)
    pins = protocol["pinned_inputs"]
    summary = json.loads(resolve(pins["R49_seed0_summary"]["path"]).read_text())
    consequence = json.loads(
        resolve(pins["R47_seed0_consequence_summary"]["path"]).read_text()
    )
    r49_protocol = json.loads(resolve(pins["R49_protocol"]["path"]).read_text())
    landing_sigma = float(consequence["landing_sigma_m"])
    success_radius = float(r49_protocol["environment"]["success_radius_m_evaluator_only"])
    task_rows = [
        json.loads(resolve(pins[f"R49_seed0_task_{task}"]["path"]).read_text())
        for task in range(1, 6)
    ]
    episodes = []
    env = RewardFreeLargeEnv()
    try:
        native_geometry = _NativeGeometryRecord(env.native)
        geodesic = r34.MazeVisibilityGeodesic(env.native)
        for task in task_rows:
            for source in task["episodes"]:
                episode = dict(source)
                episode["failure_partition"] = classify_failure(
                    episode, landing_sigma, success_radius
                )
                episode["annotated_commands"] = annotate_commands(
                    episode, geodesic, env.native, landing_sigma
                )
                episodes.append(episode)
    finally:
        env.close()

    successes = [row for row in episodes if row["success"]]
    failures = [row for row in episodes if not row["success"]]
    inversion_failures = [
        row for row in failures
        if row["failure_partition"] == "inversion_affected"
    ]
    noninversion_failures = [
        row for row in failures
        if row["failure_partition"] != "inversion_affected"
    ]
    success_commands = [
        command for row in successes for command in row["annotated_commands"]
    ]
    failure_commands = [
        command for row in failures for command in row["annotated_commands"]
    ]
    inversion_failure_commands = [
        command
        for row in inversion_failures
        for command in row["annotated_commands"]
    ]
    noninversion_failure_commands = [
        command
        for row in noninversion_failures
        for command in row["annotated_commands"]
    ]
    partitions = Counter(row["failure_partition"] for row in failures)

    per_task = []
    for task_id in range(1, 6):
        task_episodes = [
            row for row in episodes if int(row["native_task_id"]) == task_id
        ]
        task_failures = [row for row in task_episodes if not row["success"]]
        task_failure_commands = [
            command
            for row in task_failures
            for command in row["annotated_commands"]
        ]
        per_task.append({
            "native_task_id": task_id,
            "episodes": len(task_episodes),
            "successes": sum(bool(row["success"]) for row in task_episodes),
            "failures": len(task_failures),
            "failure_partitions": dict(sorted(Counter(
                row["failure_partition"] for row in task_failures
            ).items())),
            "failure_episode_metrics": summarize_episodes(task_failures),
            "failure_command_metrics": summarize_commands(
                task_failure_commands
            ),
        })

    failure_episode_rows = []
    for row in failures:
        failure_episode_rows.append({
            "native_task_id": int(row["native_task_id"]),
            "episode": int(row["episode"]),
            "reset_seed": int(row["reset_seed"]),
            "failure_partition": row["failure_partition"],
            "minimum_goal_distance_m": float(row["minimum_goal_distance_m"]),
            "starting_value": float(row["starting_value"]),
            "observed_inversion_rate": float(
                row["selected_command_landing_calibration"][
                    "observed_inversion_rate"
                ]
            ),
            "predicted_inversion_rate": float(
                row["selected_command_landing_calibration"][
                    "predicted_inversion_rate_mean"
                ]
            ),
            "command_metrics": summarize_commands(row["annotated_commands"]),
        })

    checks = {
        "R49_seed0_summary_passed": summary.get("passed") is True,
        "R49_seed0_is_214_of_250": (
            int(summary["success_count"]) == protocol["expected_successes"]
            and int(summary["episodes"]) == protocol["expected_episodes"]
        ),
        "all_five_pinned_task_logs_loaded": len(task_rows) == 5,
        "exactly_250_saved_episodes": len(episodes)
        == protocol["expected_episodes"],
        "exactly_36_saved_failures": len(failures)
        == protocol["expected_failures"],
        "every_failure_has_exactly_one_partition": sum(partitions.values())
        == len(failures),
        "all_geodesic_progress_is_finite": bool(np.isfinite([
            command["signed_geodesic_progress_m"]
            for row in episodes
            for command in row["annotated_commands"]
        ]).all()),
        "native_task_rows_not_reopened": True,
        "no_policy_execution": True,
        "sealed_hidden_goal_panel_not_loaded": True,
        "task_reward_unused": True,
    }
    payload = {
        "schema_version": 1,
        "audit_revision": AUDIT_REVISION,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256(args.protocol),
        "method_revision_under_diagnosis": protocol[
            "method_revision_under_diagnosis"
        ],
        "preparation_revision_under_diagnosis": protocol[
            "preparation_revision_under_diagnosis"
        ],
        "evaluation_revision_under_diagnosis": protocol[
            "evaluation_revision_under_diagnosis"
        ],
        "claim_level": protocol["claim_level"],
        "declared_deviations": protocol["declared_deviations"],
        "oracle_inputs": protocol["oracle_inputs"],
        "landing_sigma_m": landing_sigma,
        "success_radius_m_evaluator_only": success_radius,
        "episodes": len(episodes),
        "successful_episodes": len(successes),
        "failed_episodes": len(failures),
        "failure_partitions": dict(sorted(partitions.items())),
        "fraction_of_failures_inversion_affected": fraction(
            len(inversion_failures), len(failures)
        ),
        "successful_episodes_with_observed_inversion": sum(
            float(row["selected_command_landing_calibration"][
                "observed_inversion_rate"
            ]) > 0.0
            for row in successes
        ),
        "episode_metrics": {
            "successful": summarize_episodes(successes),
            "failed": summarize_episodes(failures),
            "inversion_affected_failures": summarize_episodes(
                inversion_failures
            ),
            "failures_without_observed_inversion": summarize_episodes(
                noninversion_failures
            ),
        },
        "command_metrics": {
            "successful_episodes": summarize_commands(success_commands),
            "failed_episodes": summarize_commands(failure_commands),
            "inversion_affected_failures": summarize_commands(
                inversion_failure_commands
            ),
            "failures_without_observed_inversion": summarize_commands(
                noninversion_failure_commands
            ),
        },
        "starting_value_diagnostic": {
            "successful_episode_mean": finite_mean([
                row["starting_value"] for row in successes
            ]),
            "failed_episode_mean": finite_mean([
                row["starting_value"] for row in failures
            ]),
            "success_rank_auc": score_auc(successes, failures),
            "overall_mean": finite_mean([
                row["starting_value"] for row in episodes
            ]),
            "observed_success_rate": fraction(len(successes), len(episodes)),
        },
        "per_task": per_task,
        "localization": {
            "failure_start_cells": r45.top_counts(Counter(
                command["start_cell"] for command in failure_commands
            ), native_geometry),
            "repeated_failure_destination_transition_families": (
                top_transition_families(failure_commands)
            ),
            "repeated_noninversion_failure_destination_transition_families": (
                top_transition_families(noninversion_failure_commands)
            ),
        },
        "failure_episodes": failure_episode_rows,
        "interpretation_limits": {
            "inversion_affected_is_not_a_causal_label": True,
            "per_command_inversion_onset_was_not_logged": True,
            "wall_crossing_labels_are_posthoc_and_not_planner_inputs": True,
            "straight_wall_intersection_does_not_prove_a_policy_cannot_route_around_the_wall": True,
            "no_new_evaluation": True,
        },
        "checks": checks,
        "passed": all(checks.values()),
        "native_task_rows_reopened": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, payload)
    concise = {
        "audit_revision": AUDIT_REVISION,
        "passed": payload["passed"],
        "episodes": payload["episodes"],
        "successful_episodes": payload["successful_episodes"],
        "failed_episodes": payload["failed_episodes"],
        "failure_partitions": payload["failure_partitions"],
        "fraction_of_failures_inversion_affected": payload[
            "fraction_of_failures_inversion_affected"
        ],
        "successful_episodes_with_observed_inversion": payload[
            "successful_episodes_with_observed_inversion"
        ],
        "starting_value_diagnostic": payload["starting_value_diagnostic"],
        "successful_command_metrics": payload["command_metrics"][
            "successful_episodes"
        ],
        "failed_command_metrics": payload["command_metrics"][
            "failed_episodes"
        ],
        "per_task": [{
            "native_task_id": row["native_task_id"],
            "failures": row["failures"],
            "failure_partitions": row["failure_partitions"],
        } for row in per_task],
        "report": str(args.output.resolve()),
    }
    print(json.dumps(concise, indent=2, sort_keys=True))
    if not payload["passed"]:
        raise RuntimeError(f"R50 audit failed: {checks}")
    return payload


class _NativeGeometryRecord:
    """Minimal geometry record retained after closing the diagnostic env."""

    def __init__(self, native):
        # Cell centers are only presentation metadata in r45.top_counts.
        # Retain the environment's declared geometry before it is closed.
        self._maze_unit = float(native._maze_unit)
        self._offset_x = float(native._offset_x)
        self._offset_y = float(native._offset_y)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "projects/tfsn_consequence_value_iteration/results/"
        "ogbench_antmaze_large_r18/native_r47_failure_audit_r50/report.json",
    )
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
