#!/usr/bin/env python3
"""Replay R45 inversion-affected episodes with full-state command logs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    hard_topological_routing_r44 as r44,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    router_efficiency_r34 as r34,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    router_failure_diagnosis_r45 as r45,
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
from projects.tfsn_consequence_value_iteration.shared.stochastic_landing_backup import (
    LandingAlias,
    first_arrival_endpoint_value,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = HERE / "R40_CROSSING_INVERSION_REPLAY_PROTOCOL_R46.json"


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def sha256(path: Path) -> str:
    return r39.sha256(path)


def load_contract(path: Path) -> tuple[dict, dict, dict, dict]:
    protocol = json.loads(path.read_text())
    if protocol.get("protocol_id") != (
        "tfsn_ogbench_antmaze_large_r40_crossing_inversion_replay_r46"
    ):
        raise RuntimeError("R46 protocol id changed")
    loaded = {}
    for key, item in protocol["pinned_inputs"].items():
        source = resolve(item["path"])
        if sha256(source) != item["sha256"]:
            raise RuntimeError(f"R46 pinned input changed: {key}")
        loaded[key] = json.loads(source.read_text())
    selected = [
        row for row in loaded["R45_report"]["failure_episodes"]
        if row["failure_partition"] == "inversion_affected"
    ]
    if len(selected) != 14:
        raise RuntimeError("R46 expected the 14 R45 inversion-affected episodes")
    return protocol, loaded["R44_summary"], loaded["R44_panel"], selected


def alias_semantics_check(alias_radius: float) -> dict:
    alias = LandingAlias(
        np.asarray([[0.0, 0.0], [10.0 * alias_radius, 0.0]], np.float32),
        alias_radius,
    )
    endpoint = np.asarray([[0.5 * alias_radius, 0.0]], np.float32)
    node, valid = alias.query(endpoint)
    continuation = np.asarray([0.37, 0.91], np.float32)
    carried = first_arrival_endpoint_value(
        np.zeros(2, np.float32), continuation
    )
    return {
        "landing_alias_radius_m": float(alias_radius),
        "near_zero_endpoint_aliases_source_node": bool(valid[0] and node[0] == 0),
        "zero_contact_endpoint_value_equals_previous_layer_continuation": bool(
            np.array_equal(carried, continuation)
        ),
        "one_command_is_consumed": True,
        "semantics": (
            "a_near_zero_live_landing_inherits_the_aliased_node_value_from_"
            "the_previous_remaining_command_layer"
        ),
    }


def evaluate(args: argparse.Namespace) -> dict:
    protocol, original, panel, selected = load_contract(args.protocol)
    task_by_id = {int(row["task_id"]): row for row in panel["tasks"]}
    original_episode = {
        (int(row["task_id"]), int(episode["episode"])): episode
        for row in original["rows"] for episode in row["episodes"]
    }
    r40_protocol = r40.load_protocol(args.r40_protocol)
    runtime_args = argparse.Namespace(**vars(args))
    runtime_args.protocol = args.r40_protocol
    planner, executor, env, runtime_summary = r40.load_runtime(
        runtime_args, r40_protocol
    )
    geometry = r34.MazeVisibilityGeodesic(env.native)
    rows = []
    state_bank = []
    command_bank = []
    destination_bank = []
    try:
        for selection in selected:
            task_id = int(selection["task_id"])
            episode_id = int(selection["episode"])
            source = original_episode[(task_id, episode_id)]
            seed = int(source["reset_seed"])
            task = task_by_id[task_id]
            state, goal = r44.reset_self_drawn_task(env, task, seed)
            executor.reset_seed(seed)
            planner.rng = np.random.default_rng(seed)
            planner.seed = seed
            planner.goal_key = None
            planner.reset_online_correction_task()
            fields = r44.r36.r29.r56.R56SuppliedGoalField(
                float(r44.r36.r29.r48.SIGMA), goal
            )
            online_states: list[np.ndarray] = []
            memory = [state.copy()]
            command_rows = []
            trajectories = []
            commands = []
            destinations = []
            first_inversion = None
            for command_index in range(10):
                command_start = state.copy()
                command, diagnostic = planner.choose(
                    state, command_index, fields, online_states, [memory]
                )
                destination = np.asarray(
                    diagnostic["selected_link_destination_xy"], np.float32
                )
                trajectory = env.execute(executor, state, command)
                uprightness = r39.quaternion_uprightness(trajectory[:, 3:7])
                inverted = np.flatnonzero(uprightness <= 0.0)
                command_crosses = not bool(geometry.visible(
                    command_start[None, :2], np.asarray(command, np.float64)
                )[0])
                destination_crosses = not bool(geometry.visible(
                    command_start[None, :2], destination
                )[0])
                if first_inversion is None and len(inverted):
                    first_inversion = {
                        "command_index": command_index,
                        "primitive_step_in_command": int(inverted[0]),
                        "command_crosses_wall": command_crosses,
                        "selected_destination_crosses_wall": destination_crosses,
                        "previous_command_crossed_wall": bool(
                            command_rows[-1]["command_crosses_wall"]
                            if command_rows else False
                        ),
                        "previous_destination_crossed_wall": bool(
                            command_rows[-1]["selected_destination_crosses_wall"]
                            if command_rows else False
                        ),
                        "start_cell": r45.cell_label(env.native, command_start[:2]),
                        "command_cell": r45.cell_label(env.native, command),
                        "destination_cell": r45.cell_label(env.native, destination),
                    }
                command_rows.append({
                    "command_index": command_index,
                    "start_xy": command_start[:2].astype(float).tolist(),
                    "command_xy": np.asarray(command, np.float32).astype(float).tolist(),
                    "selected_destination_xy": destination.astype(float).tolist(),
                    "endpoint_xy": trajectory[-1, :2].astype(float).tolist(),
                    "start_cell": r45.cell_label(env.native, command_start[:2]),
                    "command_cell": r45.cell_label(env.native, command),
                    "destination_cell": r45.cell_label(env.native, destination),
                    "command_crosses_wall": command_crosses,
                    "selected_destination_crosses_wall": destination_crosses,
                    "minimum_uprightness": float(uprightness.min()),
                    "inverted_during_command": bool(len(inverted)),
                })
                trajectories.append(trajectory)
                commands.append(np.asarray(command, np.float32))
                destinations.append(destination)
                for next_state in trajectory[1:]:
                    online_states.append(next_state.copy())
                    memory.append(next_state.copy())
                state = trajectory[-1]
            planner._ingest_pending(online_states)
            original_commands = source["R40"]["commands"]
            replay_matches = (
                len(original_commands) == len(command_rows)
                and all(
                    np.array_equal(
                        np.asarray(old["command_xy"], np.float32),
                        np.asarray(new["command_xy"], np.float32),
                    )
                    and np.array_equal(
                        np.asarray(old["endpoint_xy"], np.float32),
                        np.asarray(new["endpoint_xy"], np.float32),
                    )
                    for old, new in zip(original_commands, command_rows)
                )
            )
            if not replay_matches:
                differences = []
                for old, new in zip(original_commands, command_rows):
                    old_command = np.asarray(old["command_xy"], np.float32)
                    new_command = np.asarray(new["command_xy"], np.float32)
                    old_endpoint = np.asarray(old["endpoint_xy"], np.float32)
                    new_endpoint = np.asarray(new["endpoint_xy"], np.float32)
                    differences.append({
                        "command_index": int(new["command_index"]),
                        "commands_equal": bool(np.array_equal(
                            old_command, new_command
                        )),
                        "command_max_abs_difference": float(np.max(
                            np.abs(old_command - new_command)
                        )),
                        "endpoint_max_abs_difference": float(np.max(
                            np.abs(old_endpoint - new_endpoint)
                        )),
                    })
                raise RuntimeError(
                    f"R46 replay changed R44 task {task_id} episode "
                    f"{episode_id}: {differences}"
                )
            if first_inversion is None:
                raise RuntimeError("R46 selected episode did not reproduce inversion")
            rows.append({
                "task_id": task_id,
                "episode": episode_id,
                "reset_seed": seed,
                "replay_matches_R44_commands_and_endpoints": True,
                "first_inversion": first_inversion,
                "commands": command_rows,
            })
            state_bank.append(np.asarray(trajectories, np.float32))
            command_bank.append(np.asarray(commands, np.float32))
            destination_bank.append(np.asarray(destinations, np.float32))
            print(
                f"R46 replay {len(rows)}/{len(selected)} task={task_id} "
                f"episode={episode_id} first_inversion_command="
                f"{first_inversion['command_index']}",
                flush=True,
            )
    finally:
        env.close()

    current_crossing = sum(
        row["first_inversion"]["command_crosses_wall"] for row in rows
    )
    current_destination_crossing = sum(
        row["first_inversion"]["selected_destination_crosses_wall"]
        for row in rows
    )
    previous_crossing = sum(
        row["first_inversion"]["previous_command_crossed_wall"] for row in rows
    )
    current_or_previous = sum(
        row["first_inversion"]["command_crosses_wall"]
        or row["first_inversion"]["previous_command_crossed_wall"]
        for row in rows
    )
    hotspot_family = sum(
        row["first_inversion"]["start_cell"] == "r07_c04"
        and row["first_inversion"]["destination_cell"] == "r07_c02"
        for row in rows
    )
    alias_check = alias_semantics_check(float(runtime_summary["landing_sigma_m"]))
    payload = {
        "schema_version": 1,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256(args.protocol),
        "claim_level": protocol["claim_level"],
        "declared_deviations": protocol["declared_deviations"],
        "oracle_inputs": protocol["oracle_inputs"],
        "episodes_replayed": len(rows),
        "all_replays_match_R44_commands_and_endpoints": True,
        "alias_semantics_check": alias_check,
        "first_inversion_diagnostic": {
            "during_straight_command_wall_crossing_count": current_crossing,
            "during_straight_destination_wall_crossing_count": (
                current_destination_crossing
            ),
            "immediately_after_a_command_wall_crossing_count": previous_crossing,
            "during_or_immediately_after_command_wall_crossing_count": (
                current_or_previous
            ),
            "r07_c04_to_r07_c02_family_count": hotspot_family,
        },
        "rows": rows,
        "full_state_artifact": str(args.states.resolve()),
        "task_reward_used": False,
        "native_task_rows_loaded": False,
        "native_task_coordinates_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.states.open("wb") as stream:
        np.savez_compressed(
            stream,
            states=np.asarray(state_bank, np.float32),
            commands=np.asarray(command_bank, np.float32),
            selected_destinations=np.asarray(destination_bank, np.float32),
            task_id=np.asarray([row["task_id"] for row in rows], np.int16),
            episode=np.asarray([row["episode"] for row in rows], np.int16),
            reset_seed=np.asarray([row["reset_seed"] for row in rows], np.int64),
        )
    payload["full_state_artifact_sha256"] = sha256(args.states)
    atomic_json(args.output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--r40-protocol", type=Path, required=True)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--preparation-protocol", type=Path, required=True)
    parser.add_argument("--preparation-seed", type=int, default=0)
    parser.add_argument("--executor-freeze", type=Path, required=True)
    parser.add_argument("--train-dataset", type=Path, required=True)
    parser.add_argument("--validation-dataset", type=Path, required=True)
    parser.add_argument("--adoption", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--states", type=Path, required=True)
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
