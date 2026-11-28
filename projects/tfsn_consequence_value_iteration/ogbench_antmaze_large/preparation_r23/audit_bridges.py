#!/usr/bin/env python3
"""Diagnostic-only wall-crossing calibration of final R23 bridges."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_bootstrap import (
    atomic_json,
    sha256,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.prepare_stage import (
    paths,
)


def wall_boxes() -> list[tuple[np.ndarray, np.ndarray]]:
    import ogbench

    env = ogbench.make_env_and_datasets(
        "antmaze-large-navigate-v0", env_only=True,
        terminate_at_goal=False, success_timing="post", max_episode_steps=1000,
    )
    native = env.unwrapped
    half = float(native._maze_unit) / 2.0
    epsilon = 1e-6
    boxes = []
    for row, column in np.argwhere(native.maze_map == 1):
        center = np.asarray(
            native.ij_to_xy((int(row), int(column))), np.float64
        )
        boxes.append((center - half + epsilon, center + half - epsilon))
    env.close()
    return boxes


def intersects_boxes(
    start: np.ndarray, stop: np.ndarray,
    boxes: list[tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    start = np.asarray(start, np.float64).reshape(-1, 2)
    stop = np.asarray(stop, np.float64).reshape(-1, 2)
    delta = stop - start
    crossing = np.zeros(len(start), bool)
    for low, high in boxes:
        enter = np.zeros(len(start), np.float64)
        leave = np.ones(len(start), np.float64)
        possible = np.ones(len(start), bool)
        for axis in range(2):
            stationary = np.abs(delta[:, axis]) < 1e-12
            possible &= ~stationary | (
                (start[:, axis] >= low[axis]) & (start[:, axis] <= high[axis])
            )
            moving = ~stationary
            first = np.zeros(len(start), np.float64)
            second = np.zeros(len(start), np.float64)
            first[moving] = (low[axis] - start[moving, axis]) / delta[moving, axis]
            second[moving] = (high[axis] - start[moving, axis]) / delta[moving, axis]
            enter[moving] = np.maximum(
                enter[moving], np.minimum(first[moving], second[moving])
            )
            leave[moving] = np.minimum(
                leave[moving], np.maximum(first[moving], second[moving])
            )
            possible &= enter <= leave
        crossing |= possible & (leave >= 0.0) & (enter <= 1.0)
    return crossing


def summary(weight: np.ndarray) -> dict:
    value = np.asarray(weight, np.float64)
    if not len(value):
        return {
            "count": 0, "weight_mean": None, "weight_median": None,
            "weight_p90": None, "fraction_at_least_0p5": None,
            "fraction_at_least_0p7": None, "fraction_at_least_0p9": None,
        }
    return {
        "count": int(len(value)),
        "weight_mean": float(value.mean()),
        "weight_median": float(np.median(value)),
        "weight_p90": float(np.quantile(value, 0.9)),
        "fraction_at_least_0p5": float(np.mean(value >= 0.5)),
        "fraction_at_least_0p7": float(np.mean(value >= 0.7)),
        "fraction_at_least_0p9": float(np.mean(value >= 0.9)),
    }


def audit(args: argparse.Namespace) -> dict:
    artifact = paths(args.preparation, "final")
    graph_path = artifact["graph"]
    bridge_path = artifact["runtime"] / "planner/bridges.npz"
    with np.load(graph_path, allow_pickle=False) as stored:
        nodes = np.asarray(stored["nodes"], np.float32)
    with np.load(bridge_path, allow_pickle=False) as stored:
        target = np.asarray(stored["target_index"], np.int32)
        weight = np.asarray(stored["weight"], np.float32)
    if target.shape != weight.shape or len(target) != len(nodes):
        raise RuntimeError("R23 bridge diagnostic shape changed")
    boxes = wall_boxes()
    masks = []
    for begin in range(0, len(nodes), int(args.node_chunk)):
        stop = min(begin + int(args.node_chunk), len(nodes))
        start = np.repeat(
            nodes[begin:stop, None, :2], target.shape[1], axis=1
        ).reshape(-1, 2)
        endpoint = nodes[target[begin:stop].reshape(-1), :2]
        masks.append(intersects_boxes(start, endpoint, boxes))
        print(f"R23 bridge wall audit nodes={stop}/{len(nodes)}", flush=True)
    crossing = np.concatenate(masks).reshape(target.shape)
    report = {
        "schema_version": 1,
        "scope": "diagnostic_only_post_hoc_bridge_geometry_audit",
        "preparation": str(args.preparation.resolve()),
        "recorded_graph": str(graph_path),
        "recorded_graph_sha256": sha256(graph_path),
        "bridges": str(bridge_path),
        "bridges_sha256": sha256(bridge_path),
        "total_bridges": int(weight.size),
        "straight_line_crosses_wall": summary(weight[crossing]),
        "straight_line_does_not_cross_wall": summary(weight[~crossing]),
        "wall_crossing_fraction": float(crossing.mean()),
        "geometry_visible_to_planner_or_training": False,
        "performance_threshold": None,
        "native_task_rows_accessed": False,
        "native_task_goals_accessed": False,
        "native_evaluation_panel_accessed": False,
        "task_reward_used": False,
    }
    atomic_json(args.output, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--node-chunk", type=int, default=512)
    audit(parser.parse_args())


if __name__ == "__main__":
    main()
