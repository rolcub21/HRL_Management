#!/usr/bin/env python3
"""Paired wall-aware progress diagnostic for frozen TF-SN and direct CRL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import shortest_path

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.audit_executor import sha256
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_bootstrap import atomic_json
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.executor import (
    OfficialCRLExecutor,
    RewardFreeLargeEnv,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def reset_seed(task_index: int, episode: int) -> int:
    return 31_000_000 + 100_003 * int(task_index) + int(episode)


class MazeVisibilityGeodesic:
    """Exact point-agent visibility paths around the simulator wall boxes.

    Wall-corner vertices are shifted one representable floating-point value
    into each adjacent quadrant.  This avoids a tunable geometric epsilon and
    prevents a route from slipping along an occupied boundary.
    """

    def __init__(self, unwrapped):
        maze = np.asarray(unwrapped.maze_map, np.int8)
        unit = float(unwrapped._maze_unit)
        offset = np.asarray([unwrapped._offset_x, unwrapped._offset_y], np.float64)
        occupied = np.argwhere(maze == 1)
        centers = np.column_stack((occupied[:, 1], occupied[:, 0])).astype(np.float64)
        centers = centers * unit - offset
        half = np.full_like(centers, unit / 2.0)
        self.lo = centers - half
        self.hi = centers + half
        self.bounds_lo = np.asarray(
            [-offset[0] - unit / 2.0, -offset[1] - unit / 2.0], np.float64
        )
        self.bounds_hi = self.bounds_lo + np.asarray(
            [maze.shape[1] * unit, maze.shape[0] * unit], np.float64
        )

        corners = np.concatenate(
            [
                np.column_stack((self.lo[:, 0], self.lo[:, 1])),
                np.column_stack((self.lo[:, 0], self.hi[:, 1])),
                np.column_stack((self.hi[:, 0], self.lo[:, 1])),
                np.column_stack((self.hi[:, 0], self.hi[:, 1])),
            ],
            axis=0,
        )
        candidates = []
        for direction in ((-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)):
            target = corners + np.asarray(direction, np.float64)
            candidates.append(np.nextafter(corners, target))
        nodes = np.unique(np.concatenate(candidates, axis=0), axis=0)
        self.nodes = nodes[self.free(nodes)]
        if not len(self.nodes):
            raise RuntimeError("maze visibility graph has no free corner vertices")

        graph = np.full((len(self.nodes), len(self.nodes)), np.inf, np.float64)
        for index, node in enumerate(self.nodes):
            visible = self.visible(self.nodes, node)
            graph[index, visible] = np.linalg.norm(
                self.nodes[visible] - node[None], axis=1
            )
        np.fill_diagonal(graph, 0.0)
        self.all_pairs = shortest_path(graph, directed=False)

    def free(self, points: np.ndarray) -> np.ndarray:
        points = np.atleast_2d(np.asarray(points, np.float64))
        in_bounds = np.all(points >= self.bounds_lo, axis=1) & np.all(
            points <= self.bounds_hi, axis=1
        )
        inside_wall = np.all(
            (points[:, None] >= self.lo[None])
            & (points[:, None] <= self.hi[None]),
            axis=2,
        ).any(axis=1)
        return in_bounds & ~inside_wall

    def visible(self, points: np.ndarray, endpoint: np.ndarray) -> np.ndarray:
        points = np.atleast_2d(np.asarray(points, np.float64))
        endpoint = np.asarray(endpoint, np.float64).reshape(2)
        direction = endpoint[None] - points
        near = np.full((len(points), len(self.lo)), -np.inf, np.float64)
        far = np.full_like(near, np.inf)
        for axis in range(2):
            moving = np.abs(direction[:, axis]) > np.finfo(np.float64).eps
            axis_near = np.full_like(near, -np.inf)
            axis_far = np.full_like(far, np.inf)
            if np.any(moving):
                first = (
                    self.lo[None, :, axis] - points[moving, None, axis]
                ) / direction[moving, None, axis]
                second = (
                    self.hi[None, :, axis] - points[moving, None, axis]
                ) / direction[moving, None, axis]
                axis_near[moving] = np.minimum(first, second)
                axis_far[moving] = np.maximum(first, second)
            if np.any(~moving):
                outside = (
                    points[~moving, None, axis] < self.lo[None, :, axis]
                ) | (
                    points[~moving, None, axis] > self.hi[None, :, axis]
                )
                axis_near[~moving] = np.where(outside, np.inf, -np.inf)
                axis_far[~moving] = np.where(outside, -np.inf, np.inf)
            near = np.maximum(near, axis_near)
            far = np.minimum(far, axis_far)
        blocked = (np.maximum(near, 0.0) <= np.minimum(far, 1.0)).any(axis=1)
        return ~blocked

    def distance(self, points: np.ndarray, goal: np.ndarray) -> np.ndarray:
        points = np.atleast_2d(np.asarray(points, np.float64))
        goal = np.asarray(goal, np.float64).reshape(2)
        if not bool(self.free(goal[None])[0]):
            raise RuntimeError("diagnostic goal lies inside maze geometry")
        visible_goal = self.visible(self.nodes, goal)
        if not np.any(visible_goal):
            raise RuntimeError("diagnostic goal has no visible graph vertex")
        goal_entry = np.linalg.norm(self.nodes[visible_goal] - goal[None], axis=1)
        cost_to_goal = np.min(
            self.all_pairs[:, visible_goal] + goal_entry[None], axis=1
        )
        result = np.full(len(points), np.inf, np.float64)
        direct = self.visible(points, goal)
        result[direct] = np.linalg.norm(points[direct] - goal[None], axis=1)
        for index in np.flatnonzero(~direct):
            visible = self.visible(self.nodes, points[index])
            if np.any(visible):
                result[index] = np.min(
                    np.linalg.norm(self.nodes[visible] - points[index][None], axis=1)
                    + cost_to_goal[visible]
                )
        if not np.isfinite(result).all():
            raise RuntimeError("a recorded endpoint has no finite geometry-only path")
        return result


def load_contract(args: argparse.Namespace) -> tuple[dict, dict, dict, dict, dict]:
    protocol = json.loads(args.protocol.read_text())
    direct_protocol = json.loads(args.direct_protocol.read_text())
    direct_reference = json.loads(args.direct_reference.read_text())
    sealed_reference = json.loads(args.sealed_reference.read_text())
    latent = json.loads(args.latent_resolution_audit.read_text())
    checks = {
        "protocol_id": protocol.get("protocol_id")
        == "paired_tfsn_direct_crl_geodesic_efficiency_r34",
        "router_protocol_hash": sha256(args.router_protocol)
        == protocol["router_replay_protocol_sha256"],
        "direct_protocol_hash": sha256(args.direct_protocol)
        == protocol["direct_replay_protocol_sha256"],
        "direct_reference_hash": sha256(args.direct_reference)
        == protocol["direct_reference_summary_sha256"],
        "sealed_reference_hash": sha256(args.sealed_reference)
        == protocol["sealed_reference_summary_sha256"],
        "latent_audit_hash": sha256(args.latent_resolution_audit)
        == protocol["latent_resolution_audit_sha256"],
        "tasks": protocol.get("task_ids") == [1, 2, 3, 4, 5],
        "episodes": int(protocol.get("episodes_per_task", -1)) == 50,
        "steps": int(protocol.get("primitive_steps_per_episode", -1)) == 1000,
        "command_steps": int(
            protocol.get("primitive_steps_per_command_equivalent", -1)
        ) == 100,
        "direct_tasks": direct_protocol.get("task_ids") == [1, 2, 3, 4, 5],
        "direct_reference_tasks": int(direct_reference.get("tasks", -1)) == 5,
        "sealed_reference_tasks": int(sealed_reference.get("tasks", -1)) == 5,
        "latent_audit_passed": latent.get("passed") is True,
        "no_updates": protocol.get("method_or_artifact_updates") is False,
        "no_reward": protocol.get("task_reward_used") is False,
    }
    if not all(checks.values()):
        raise RuntimeError(f"R34 diagnosis contract failed: {checks}")
    return protocol, direct_protocol, direct_reference, sealed_reference, latent


def annotate_commands(
    commands: list[dict], geodesic: MazeVisibilityGeodesic, goal: np.ndarray,
    landing_sigma: float,
) -> list[dict]:
    if not commands:
        return []
    starts = np.asarray([row["start_xy"] for row in commands], np.float64)
    endpoints = np.asarray([row["endpoint_xy"] for row in commands], np.float64)
    distances = geodesic.distance(np.concatenate((starts, endpoints), axis=0), goal)
    start_distance = distances[: len(commands)]
    endpoint_distance = distances[len(commands) :]
    seen = [starts[0]]
    result = []
    for index, source in enumerate(commands):
        steps = int(source["primitive_steps"])
        if not 1 <= steps <= 100:
            raise RuntimeError(f"invalid command chunk length {steps}")
        progress = float(start_distance[index] - endpoint_distance[index])
        endpoint = endpoints[index]
        revisit = bool(
            np.min(np.linalg.norm(np.asarray(seen) - endpoint[None], axis=1))
            <= landing_sigma
        )
        row = dict(source)
        row.update({
            "start_geodesic_m": float(start_distance[index]),
            "endpoint_geodesic_m": float(endpoint_distance[index]),
            "signed_geodesic_progress_m": progress,
            "signed_geodesic_progress_per_100_steps_m": float(
                progress * 100.0 / steps
            ),
            "negative_geodesic_progress": bool(progress < 0.0),
            "nonpositive_geodesic_progress": bool(progress <= 0.0),
            "endpoint_revisit_at_landing_sigma": revisit,
        })
        result.append(row)
        seen.append(endpoint)
    return result


def finite_mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def quantiles(values: list[float]) -> dict | None:
    if not values:
        return None
    array = np.asarray(values, np.float64)
    return {
        "q10": float(np.quantile(array, 0.10)),
        "q50": float(np.quantile(array, 0.50)),
        "q90": float(np.quantile(array, 0.90)),
    }


def summarize_commands(rows: list[dict], tfsn: bool) -> dict:
    steps = np.asarray([row["primitive_steps"] for row in rows], np.float64)
    progress = np.asarray(
        [row["signed_geodesic_progress_m"] for row in rows], np.float64
    )
    displacement = [float(row["endpoint_displacement_m"]) for row in rows]
    result = {
        "commands": int(len(rows)),
        "primitive_steps": int(steps.sum()),
        "aggregate_signed_geodesic_progress_per_100_steps_m": float(
            progress.sum() * 100.0 / steps.sum()
        ),
        "mean_command_signed_geodesic_progress_m": float(progress.mean()),
        "median_command_signed_geodesic_progress_m": float(np.median(progress)),
        "negative_geodesic_progress_fraction": float(np.mean(progress < 0.0)),
        "nonpositive_geodesic_progress_fraction": float(np.mean(progress <= 0.0)),
        "positive_progress_m_total": float(np.maximum(progress, 0.0).sum()),
        "backtracking_loss_m_total": float(np.maximum(-progress, 0.0).sum()),
        "endpoint_displacement_m": quantiles(displacement),
        "endpoint_revisit_at_landing_sigma_fraction": float(np.mean([
            row["endpoint_revisit_at_landing_sigma"] for row in rows
        ])),
    }
    if tfsn:
        links = [row for row in rows if row.get("link_arrived_at_sigma") is not None]
        arrived = [row for row in links if row["link_arrived_at_sigma"]]
        missed = [row for row in links if not row["link_arrived_at_sigma"]]
        result.update({
            "recorded_link_arrival_rate": float(np.mean([
                row["link_arrived_at_sigma"] for row in links
            ])) if links else None,
            "arrived_link_progress_per_100_steps_m": finite_mean([
                row["signed_geodesic_progress_per_100_steps_m"] for row in arrived
            ]),
            "missed_link_progress_per_100_steps_m": finite_mean([
                row["signed_geodesic_progress_per_100_steps_m"] for row in missed
            ]),
            "selected_command_distance_m": quantiles([
                float(row["selected_command_distance"])
                for row in rows if row.get("selected_command_distance") is not None
            ]),
        })
    return result


def summarize_episodes(rows: list[dict]) -> dict:
    return {
        "episodes": int(len(rows)),
        "success_rate": float(np.mean([row["success"] for row in rows])),
        "mean_initial_geodesic_m": float(np.mean([
            row["initial_geodesic_m"] for row in rows
        ])),
        "mean_final_geodesic_m": float(np.mean([
            row["final_geodesic_m"] for row in rows
        ])),
        "mean_episode_signed_geodesic_progress_m": float(np.mean([
            row["signed_geodesic_progress_m"] for row in rows
        ])),
        "mean_episode_progress_per_100_steps_m": float(np.mean([
            row["signed_geodesic_progress_per_100_steps_m"] for row in rows
        ])),
    }


def episode_summary(commands: list[dict], success: bool) -> dict:
    steps = int(sum(int(row["primitive_steps"]) for row in commands))
    initial = float(commands[0]["start_geodesic_m"])
    final = float(commands[-1]["endpoint_geodesic_m"])
    progress = initial - final
    return {
        "success": bool(success),
        "commands": int(len(commands)),
        "primitive_steps": steps,
        "initial_geodesic_m": initial,
        "final_geodesic_m": final,
        "signed_geodesic_progress_m": float(progress),
        "signed_geodesic_progress_per_100_steps_m": float(
            progress * 100.0 / steps
        ),
    }


def evaluate(args: argparse.Namespace) -> dict:
    (
        protocol, _direct_protocol, direct_reference, sealed_reference, latent,
    ) = load_contract(args)
    router_summary = json.loads((args.router_output / "summary.json").read_text())
    if router_summary.get("replay_matches_all_sealed_successes") is not True:
        raise RuntimeError("R33 router replay did not match the sealed result")
    if router_summary.get("protocol_sha256") != protocol["router_replay_protocol_sha256"]:
        raise RuntimeError("R33 router replay used another protocol")

    direct_by_task = {
        int(row["native_task_id"]): row for row in direct_reference["rows"]
    }
    sealed_by_task = {
        int(row["native_task_id"]): row
        for row in sealed_reference["rows"]
    }
    tfsn_by_task = {}
    for task_id in protocol["task_ids"]:
        task = json.loads((args.router_output / f"task_{task_id:03d}.json").read_text())
        tfsn_by_task[int(task_id)] = task

    freeze = json.loads(args.executor_freeze.read_text())
    record = resolve(freeze["executor_record"])
    executor = OfficialCRLExecutor(
        record,
        args.train_dataset,
        freeze["checkpoint_sha256"],
        seed=reset_seed(0, 0),
    )
    env = RewardFreeLargeEnv(max_episode_steps=10_000_000)
    geodesic = MazeVisibilityGeodesic(env.native)
    landing_sigma = float(latent["landing_sigma_m"])
    task_results = []
    all_tfsn_commands, all_direct_commands = [], []
    all_tfsn_episodes, all_direct_episodes = [], []
    direct_outcome_disagreements = []
    try:
        for task_index, task_id in enumerate(protocol["task_ids"]):
            expected_direct = direct_by_task[int(task_id)]["episodes"]
            expected_sealed = sealed_by_task[int(task_id)]["episodes"]
            tfsn_episodes = tfsn_by_task[int(task_id)]["episode_rows"]
            paired_rows = []
            task_tfsn_commands, task_direct_commands = [], []
            task_tfsn_episodes, task_direct_episodes = [], []
            for episode in range(int(protocol["episodes_per_task"])):
                seed = reset_seed(task_index, episode)
                np.random.seed(seed)
                observation, info = env.env.reset(
                    seed=seed, options={"task_id": int(task_id)}
                )
                state = np.asarray(observation, np.float32)
                goal_observation = np.asarray(info["goal"], np.float32)
                goal_xy = np.asarray(env.native.cur_goal_xy, np.float32).reshape(2)
                expected_start = np.asarray(
                    expected_sealed[episode]["start_xy"], np.float32
                )
                expected_goal = np.asarray(
                    expected_sealed[episode]["goal_xy"], np.float32
                )
                if not np.array_equal(state[:2], expected_start):
                    raise RuntimeError(
                        f"R34 changed task {task_id} episode {episode} start row"
                    )
                if not np.array_equal(goal_xy, expected_goal):
                    raise RuntimeError(
                        f"R34 changed task {task_id} episode {episode} goal row"
                    )
                executor.reset_seed(seed)
                executor.begin_native_goal(goal_observation)
                success = bool(np.linalg.norm(state[:2] - goal_xy) <= 0.5)
                direct_commands = []
                chunk_start = state.copy()
                chunk_steps = 0
                for _step in range(int(protocol["primitive_steps_per_episode"])):
                    if success:
                        break
                    action = executor.action(state, goal_xy)
                    observation, _reward, terminated, truncated, step_info = env.env.step(action)
                    state = np.asarray(observation, np.float32)
                    if not np.isfinite(state).all():
                        raise RuntimeError("direct CRL emitted a non-finite state")
                    chunk_steps += 1
                    success = bool(np.linalg.norm(state[:2] - goal_xy) <= 0.5)
                    if success and float(step_info.get("success", 0.0)) != 1.0:
                        raise RuntimeError("direct CRL success disagrees with OGBench")
                    if terminated or truncated:
                        if not success:
                            raise RuntimeError(
                                "direct CRL environment ended before its fixed horizon"
                            )
                    if chunk_steps == 100 or success:
                        direct_commands.append({
                            "command_index": int(len(direct_commands)),
                            "primitive_steps": int(chunk_steps),
                            "start_xy": chunk_start[:2].astype(float).tolist(),
                            "endpoint_xy": state[:2].astype(float).tolist(),
                            "endpoint_displacement_m": float(
                                np.linalg.norm(state[:2] - chunk_start[:2])
                            ),
                        })
                        chunk_start = state.copy()
                        chunk_steps = 0
                if chunk_steps:
                    raise RuntimeError("direct replay ended with an incomplete unrecorded chunk")
                direct_matches_R32 = (
                    bool(success) == bool(expected_direct[episode]["success"])
                )
                if not direct_matches_R32:
                    direct_outcome_disagreements.append({
                        "native_task_id": int(task_id),
                        "episode": int(episode),
                        "reset_seed": int(seed),
                        "R32_success": bool(expected_direct[episode]["success"]),
                        "R34_replay_success": bool(success),
                    })

                raw_tfsn = tfsn_episodes[episode]
                if int(raw_tfsn["reset_seed"]) != seed:
                    raise RuntimeError("R33 row no longer uses the paired reset seed")
                tfsn_commands = annotate_commands(
                    raw_tfsn["commands"], geodesic, goal_xy, landing_sigma
                )
                direct_commands = annotate_commands(
                    direct_commands, geodesic, goal_xy, landing_sigma
                )
                tfsn_episode = episode_summary(
                    tfsn_commands, bool(raw_tfsn["success"])
                )
                direct_episode = episode_summary(direct_commands, bool(success))
                tfsn_episode.update({"episode": int(episode), "reset_seed": int(seed)})
                direct_episode.update({"episode": int(episode), "reset_seed": int(seed)})
                paired_rows.append({
                    "episode": int(episode),
                    "reset_seed": int(seed),
                    "goal_xy": goal_xy.astype(float).tolist(),
                    "tfsn": tfsn_episode,
                    "direct_crl": direct_episode,
                    "direct_replay_matches_R32_success": bool(direct_matches_R32),
                    "progress_rate_delta_tfsn_minus_direct_m": float(
                        tfsn_episode["signed_geodesic_progress_per_100_steps_m"]
                        - direct_episode["signed_geodesic_progress_per_100_steps_m"]
                    ),
                })
                task_tfsn_commands.extend(tfsn_commands)
                task_direct_commands.extend(direct_commands)
                task_tfsn_episodes.append(tfsn_episode)
                task_direct_episodes.append(direct_episode)

            tfsn_command_summary = summarize_commands(task_tfsn_commands, tfsn=True)
            direct_command_summary = summarize_commands(task_direct_commands, tfsn=False)
            task = {
                "native_task_id": int(task_id),
                "tfsn": {
                    "episodes": summarize_episodes(task_tfsn_episodes),
                    "commands": tfsn_command_summary,
                },
                "direct_crl": {
                    "episodes": summarize_episodes(task_direct_episodes),
                    "commands": direct_command_summary,
                },
                "tfsn_to_direct_progress_rate_ratio": float(
                    tfsn_command_summary[
                        "aggregate_signed_geodesic_progress_per_100_steps_m"
                    ]
                    / direct_command_summary[
                        "aggregate_signed_geodesic_progress_per_100_steps_m"
                    ]
                ),
                "paired_episodes": paired_rows,
                "direct_outcome_disagreements_with_R32": int(sum(
                    not row["direct_replay_matches_R32_success"]
                    for row in paired_rows
                )),
            }
            atomic_json(args.output / f"task_{task_id:03d}.json", task)
            task_results.append(task)
            all_tfsn_commands.extend(task_tfsn_commands)
            all_direct_commands.extend(task_direct_commands)
            all_tfsn_episodes.extend(task_tfsn_episodes)
            all_direct_episodes.extend(task_direct_episodes)
            print(
                f"R34 task={task_id}/5 progress/100 "
                f"TF-SN={tfsn_command_summary['aggregate_signed_geodesic_progress_per_100_steps_m']:.3f} "
                f"direct={direct_command_summary['aggregate_signed_geodesic_progress_per_100_steps_m']:.3f}",
                flush=True,
            )
    finally:
        env.close()

    tfsn_summary = summarize_commands(all_tfsn_commands, tfsn=True)
    direct_summary = summarize_commands(all_direct_commands, tfsn=False)
    result = {
        "schema_version": 1,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256(args.protocol),
        "claim_level": protocol["claim_level"],
        "distance_metric": protocol["distance_metric"],
        "geometry_role": "post_hoc_diagnostic_only_not_a_planner_or_executor_input",
        "landing_sigma_m_for_revisit_diagnostic": landing_sigma,
        "paired_rows": int(len(all_tfsn_episodes)),
        "tfsn": {
            "episodes": summarize_episodes(all_tfsn_episodes),
            "commands": tfsn_summary,
        },
        "direct_crl": {
            "episodes": summarize_episodes(all_direct_episodes),
            "commands": direct_summary,
        },
        "tfsn_to_direct_progress_rate_ratio": float(
            tfsn_summary["aggregate_signed_geodesic_progress_per_100_steps_m"]
            / direct_summary["aggregate_signed_geodesic_progress_per_100_steps_m"]
        ),
        "mean_paired_episode_progress_rate_delta_tfsn_minus_direct_m": float(
            np.mean([
                tfsn["signed_geodesic_progress_per_100_steps_m"]
                - direct["signed_geodesic_progress_per_100_steps_m"]
                for tfsn, direct in zip(all_tfsn_episodes, all_direct_episodes)
            ])
        ),
        "tasks": [
            {key: value for key, value in task.items() if key != "paired_episodes"}
            for task in task_results
        ],
        "direct_replay_matches_every_R32_success": (
            len(direct_outcome_disagreements) == 0
        ),
        "direct_replay_outcome_disagreement_count": int(
            len(direct_outcome_disagreements)
        ),
        "direct_replay_outcome_disagreements": direct_outcome_disagreements,
        "direct_replay_task_start_xy_goal_xy_rows_match_R31_exactly": True,
        "frozen_R32_success_rate": float(direct_reference["success_rate"]),
        "fresh_R34_direct_replay_success_rate": float(
            summarize_episodes(all_direct_episodes)["success_rate"]
        ),
        "router_replay_matches_every_sealed_TF_SN_success": True,
        "method_or_artifact_updates": False,
        "task_reward_used": False,
        "task_gradient_updates": 0,
    }
    atomic_json(args.output / "summary.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--router-protocol", type=Path, required=True)
    parser.add_argument("--router-output", type=Path, required=True)
    parser.add_argument("--direct-protocol", type=Path, required=True)
    parser.add_argument("--direct-reference", type=Path, required=True)
    parser.add_argument("--sealed-reference", type=Path, required=True)
    parser.add_argument("--latent-resolution-audit", type=Path, required=True)
    parser.add_argument("--executor-freeze", type=Path, required=True)
    parser.add_argument("--train-dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
