#!/usr/bin/env python3
"""Fresh supplied-goal development diagnostic on the final OGBench R23 map."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np

# The reused planner imports Gymnasium Robotics only to register the historical
# Gymnasium AntMaze.  This diagnostic constructs OGBench dynamics exclusively.
if "gymnasium_robotics" not in sys.modules:
    sys.modules["gymnasium_robotics"] = types.ModuleType("gymnasium_robotics")

from projects.tfsn_consequence_value_iteration.antmaze import (  # noqa: E402
    r48_rule_free_r39 as r48,
)
from projects.tfsn_consequence_value_iteration.antmaze import (  # noqa: E402
    r51_destination_arrival_correction as r51,
)
from projects.tfsn_consequence_value_iteration.antmaze import (  # noqa: E402
    r53_e549_r51_evaluation as r53,
)
from projects.tfsn_consequence_value_iteration.antmaze import (  # noqa: E402
    r56_e549_supplied_goal as r56,
)
from projects.tfsn_consequence_value_iteration.antmaze import (  # noqa: E402
    r71_sigma_generalized_correction as r71,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.audit_bridges import (  # noqa: E402
    intersects_boxes,
    wall_boxes,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_bootstrap import (  # noqa: E402
    atomic_json,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.executor import (  # noqa: E402
    OfficialCRLExecutor,
    RewardFreeLargeEnv,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.prepare_stage import (  # noqa: E402
    configure_runtime,
    paths,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PROTOCOL = HERE / "protocol.json"
METHOD_REVISION = "tfsn_r74_ogbench_antmaze_large_supplied_goal_development_r29"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_protocol(path: Path = PROTOCOL) -> dict:
    value = json.loads(Path(path).read_text())
    expected = {
        "protocol_id": METHOD_REVISION,
        "method_revision": METHOD_REVISION,
        "base_preparation_revision": (
            "tfsn_frozen_r74_ogbench_antmaze_large_preparation_r23"
        ),
        "oracle_inputs": [],
        "native_evaluation_panel_accessed": False,
        "confirmation_panel_accessed": False,
    }
    for key, item in expected.items():
        if value.get(key) != item:
            raise RuntimeError(f"R29 protocol has another {key}")
    execution = value["execution"]
    if int(execution["commands_per_episode"]) != (
        int(execution["primitive_steps_per_episode"])
        // int(execution["fixed_command_duration"])
    ):
        raise RuntimeError("R29 horizon is not T/tau")
    if bool(execution["success_radius_read_by_planner"]):
        raise RuntimeError("R29 success radius became a planner input")
    correction = value["online_correction"]
    if correction["hub_route_level"] != (
        "inactive_because_supplied_goal_evaluation_has_no_acquisition_hub_selection"
    ):
        raise RuntimeError("R29 misstates the scope of hub-route correction")
    reference = ROOT / value["method_reference"]
    if sha256(reference) != value["method_reference_sha256"]:
        raise RuntimeError("R29 method reference changed")
    return value


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def freeze_panel(args: argparse.Namespace) -> dict:
    protocol = load_protocol(args.protocol)
    contract = protocol["panel"]
    if sha256(args.validation_dataset) != contract["validation_dataset_sha256"]:
        raise RuntimeError("R29 validation dataset changed")
    with np.load(args.validation_dataset, allow_pickle=False) as stored:
        observations = np.asarray(stored["observations"], np.float32)
    count = int(contract["tasks"])
    rng = np.random.default_rng(int(contract["selection_seed"]))
    selected = rng.choice(len(observations), size=2 * count, replace=False)
    starts = observations[selected[:count], :2].copy()
    goals = observations[selected[count:], :2].copy()
    distances = np.linalg.norm(goals - starts, axis=1)
    rows = [
        {
            "task_id": int(task),
            "start_validation_index": int(selected[task]),
            "goal_validation_index": int(selected[count + task]),
            "start_xy": starts[task].tolist(),
            "goal_xy": goals[task].tolist(),
            "euclidean_distance_m": float(distances[task]),
        }
        for task in range(count)
    ]
    payload = {
        "schema_version": 1,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256(args.protocol),
        "method_revision": METHOD_REVISION,
        "claim_level": protocol["claim_level"],
        "selection_seed": int(contract["selection_seed"]),
        "selection_rule": contract["selection_rule"],
        "validation_dataset": str(args.validation_dataset.resolve()),
        "validation_dataset_sha256": sha256(args.validation_dataset),
        "native_ogbench_task_rows_loaded": False,
        "native_ogbench_evaluation_goals_loaded": False,
        "tasks": rows,
    }
    if args.panel.is_file():
        saved = json.loads(args.panel.read_text())
        if saved != payload:
            raise RuntimeError("frozen R29 panel differs from deterministic draw")
    else:
        atomic_json(args.panel, payload)
        _atomic_npz(
            args.panel.with_suffix(".npz"),
            selected_validation_index=selected,
            start_xy=starts,
            goal_xy=goals,
        )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def load_runtime(
    args: argparse.Namespace,
    protocol: dict,
    planner_class=None,
    method_revision: str = METHOD_REVISION,
    planner_name: str = "R74_supplied_goal_router_with_sigma_link_correction",
):
    summary = configure_runtime(
        args.preparation,
        "final",
        getattr(args, "preparation_protocol", None) or (
            ROOT / "projects/tfsn_consequence_value_iteration/"
            "ogbench_antmaze_large/PREPARATION_PROTOCOL.json"
        ),
        int(getattr(args, "preparation_seed", 0)),
    )
    artifact = paths(args.preparation, "final")
    runtime_args = SimpleNamespace(
        graph=artifact["graph"], device=args.device,
        seed=int(protocol["execution"]["evaluation_seed"]),
        root=args.preparation,
    )
    graph, planner_artifact, landmark, targets, weight = r48._load_bridges(
        runtime_args
    )
    consequence = r48.AntConsequenceAdapter(
        artifact["consequence"], args.device
    )
    mobility = r48.mobility.MobilityModel(
        planner_artifact["mobility"], args.device
    )
    planner_type = planner_class or r71.SigmaGeneralizedDestinationArrivalPlanner
    planner = planner_type(
        consequence, mobility, graph, landmark, targets, weight,
        np.random.default_rng(runtime_args.seed), runtime_args.seed,
    )
    geometry = r48.r31.r28.BoundedPassageGeometry(
        args.preparation, graph, targets, weight
    )
    r48.verify_passage_metadata(runtime_args, geometry.metadata)
    planner.configure_hidden_fields(float(summary["landing_sigma_m"]))
    planner.configure_empirical_passage(geometry)
    horizon = int(protocol["execution"]["commands_per_episode"])
    planner.horizon = horizon
    for cls in (
        r48.RuleFreeR39Planner,
        r51.DestinationArrivalOnlinePlanner,
        r53.E549DestinationArrivalPlanner,
        r71.SigmaGeneralizedDestinationArrivalPlanner,
    ):
        cls.horizon = horizon
    planner.method_revision = str(method_revision)
    planner.planner_name = str(planner_name)
    planner.artifact_hashes = {
        "recorded_graph_sha256": sha256(artifact["graph"]),
        "factorized_consequence_sha256": sha256(artifact["consequence"]),
        "mobility_sha256": sha256(planner_artifact["mobility"]),
        "bridges_sha256": sha256(planner_artifact["bridges"]),
        "reach_landmarks_sha256": sha256(planner_artifact["landmarks"]),
        "empirical_passage_geometry_sha256": sha256(
            r48.passage_paths()["metadata"]
        ),
    }
    freeze = json.loads(args.executor_freeze.read_text())
    record = Path(freeze["executor_record"])
    if not record.is_absolute():
        record = ROOT / record
    executor = OfficialCRLExecutor(
        record, args.train_dataset, freeze["checkpoint_sha256"],
        seed=runtime_args.seed,
    )
    env = RewardFreeLargeEnv()
    return planner, executor, env, summary


def _task_seed(base: int, task: int) -> int:
    return int(base) + 1_000_003 * int(task)


def evaluate_task(
    args: argparse.Namespace,
    protocol: dict,
    task: dict,
    planner,
    executor,
    env,
    boxes,
    method_revision: str = METHOD_REVISION,
) -> dict:
    task_id = int(task["task_id"])
    task_path = args.output / f"task_{task_id:03d}.json"
    log_path = args.output / f"task_{task_id:03d}.jsonl"
    if task_path.is_file():
        saved = json.loads(task_path.read_text())
        if saved.get("method_revision") != str(method_revision):
            raise RuntimeError("saved R29 task has another method revision")
        return saved
    start = np.asarray(task["start_xy"], np.float32)
    goal = np.asarray(task["goal_xy"], np.float32)
    sigma = float(r48.SIGMA)
    evaluator_radius = float(
        protocol["execution"]["success_radius_m_evaluator_only"]
    )
    horizon = int(protocol["execution"]["commands_per_episode"])
    episodes = int(protocol["panel"]["episodes_per_task"])
    seed = _task_seed(protocol["execution"]["evaluation_seed"], task_id)
    planner.rng = np.random.default_rng(seed)
    planner.seed = seed
    planner.goal_key = None
    planner.reset_online_correction_task()
    executor.reset_seed(seed)
    fields = r56.R56SuppliedGoalField(sigma, goal)
    online_states, completed, logs, episode_rows = [], [], [], []
    for episode in range(episodes):
        reset_seed = seed + episode
        state = env.reset_xy(start, reset_seed)
        memory = [state.copy()]
        initial = float(np.linalg.norm(state[:2] - goal))
        closest = initial
        success = initial <= evaluator_radius
        steps_to_goal = 0 if success else None
        for command_index in range(horizon):
            if success:
                break
            command, diagnostic = planner.choose(
                state, command_index, fields, online_states,
                completed + [memory],
            )
            trajectory = env.execute(executor, state, command)
            distances = np.linalg.norm(
                trajectory[1:, :2] - goal[None], axis=1
            )
            closest = min(closest, float(distances.min()))
            contact = np.flatnonzero(distances <= evaluator_radius)
            if len(contact):
                success = True
                steps_to_goal = command_index * 100 + int(contact[0]) + 1
            destination = np.asarray(
                diagnostic["selected_link_destination_xy"], np.float32
            )
            crossing = bool(intersects_boxes(
                state[None, :2], destination[None], boxes
            )[0])
            link_arrived = bool(
                np.linalg.norm(trajectory[-1, :2] - destination) <= sigma
            )
            diagnostic.update({
                "task_id": task_id,
                "episode": int(episode),
                "command_index": int(command_index),
                "phase": "supplied_goal",
                "start_xy": state[:2].tolist(),
                "command": np.asarray(command, np.float32).tolist(),
                "actual_endpoint": trajectory[-1, :2].tolist(),
                "minimum_goal_distance_in_command_m": float(distances.min()),
                "task_contact": bool(len(contact)),
                "selected_link_arrived_within_sigma": link_arrived,
                "selected_link_straight_line_crosses_wall_diagnostic": crossing,
                "wall_geometry_visible_to_planner": False,
            })
            logs.append(diagnostic)
            for next_state in trajectory[1:]:
                online_states.append(next_state.copy())
                memory.append(next_state.copy())
            state = trajectory[-1]
        planner._ingest_pending(online_states)
        completed.append(np.asarray(memory, np.float32))
        episode_rows.append({
            "episode": int(episode),
            "success": bool(success),
            "initial_distance_m": initial,
            "minimum_distance_m": closest,
            "steps_to_goal": steps_to_goal,
            "commands_executed": int(sum(
                row["task_id"] == task_id and row["episode"] == episode
                for row in logs
            )),
        })
    log_path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in logs) + "\n"
    )
    outcomes = np.asarray(planner.online_outcomes, np.float32)
    link_rows = [row["selected_link_arrived_within_sigma"] for row in logs]
    crossing_rows = [
        row["selected_link_straight_line_crosses_wall_diagnostic"]
        for row in logs
    ]
    result = {
        "schema_version": 1,
        "method_revision": str(method_revision),
        "claim_level": protocol["claim_level"],
        "declared_deviations": protocol["declared_deviations"],
        "oracle_inputs": [],
        **task,
        "episodes": episode_rows,
        "successes": [row["success"] for row in episode_rows],
        "success_by_episode_1": bool(episode_rows[0]["success"]),
        "success_by_episode_2": bool(any(row["success"] for row in episode_rows)),
        "minimum_distance_m": float(min(row["minimum_distance_m"] for row in episode_rows)),
        "landing_sigma_m": sigma,
        "success_radius_m_evaluator_only": evaluator_radius,
        "success_radius_read_by_planner": False,
        "online_link_observations": int(len(outcomes)),
        "online_destination_arrival_rate": (
            float(outcomes.mean()) if len(outcomes) else None
        ),
        "logged_selected_link_arrival_rate": (
            float(np.mean(link_rows)) if link_rows else None
        ),
        "selected_link_wall_crossing_fraction_diagnostic": (
            float(np.mean(crossing_rows)) if crossing_rows else None
        ),
        "link_level_correction": protocol["online_correction"]["link_level"],
        "hub_route_correction": protocol["online_correction"]["hub_route_level"],
        "wall_geometry_visible_to_planner": False,
        "goal_visible_to_planner_at_time_zero": True,
        "goal_visible_to_executor": False,
        "latent_radius_posterior_instantiated": False,
        "native_evaluation_panel_accessed": False,
        "task_reward_used": False,
        "environment_reward_consumed": False,
        **planner.artifact_hashes,
    }
    atomic_json(task_path, result)
    print(json.dumps(result, sort_keys=True), flush=True)
    return result


def evaluate(args: argparse.Namespace) -> dict:
    protocol = load_protocol(args.protocol)
    panel = freeze_panel(args)
    args.output.mkdir(parents=True, exist_ok=True)
    summary_path = args.output / "summary.json"
    if summary_path.is_file():
        saved = json.loads(summary_path.read_text())
        if saved.get("method_revision") != METHOD_REVISION:
            raise RuntimeError("saved R29 summary has another method revision")
        print(json.dumps(saved, indent=2, sort_keys=True))
        return saved
    planner, executor, env, consequence = load_runtime(args, protocol)
    boxes = wall_boxes()
    try:
        rows = [
            evaluate_task(
                args, protocol, task, planner, executor, env, boxes
            )
            for task in panel["tasks"]
        ]
    finally:
        env.close()
    link_observations = sum(row["online_link_observations"] for row in rows)
    link_arrivals = sum(
        row["online_link_observations"]
        * (row["online_destination_arrival_rate"] or 0.0)
        for row in rows
    )
    payload = {
        "schema_version": 1,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256(args.protocol),
        "panel": str(args.panel.resolve()),
        "panel_sha256": sha256(args.panel),
        "method_revision": METHOD_REVISION,
        "base_preparation_revision": protocol["base_preparation_revision"],
        "claim_level": protocol["claim_level"],
        "declared_deviations": protocol["declared_deviations"],
        "oracle_inputs": [],
        "tasks": len(rows),
        "episodes_per_task": int(protocol["panel"]["episodes_per_task"]),
        "commands_per_episode": int(protocol["execution"]["commands_per_episode"]),
        "success_by_episode_1": float(np.mean([
            row["success_by_episode_1"] for row in rows
        ])),
        "success_by_episode_2": float(np.mean([
            row["success_by_episode_2"] for row in rows
        ])),
        "mean_minimum_distance_m": float(np.mean([
            row["minimum_distance_m"] for row in rows
        ])),
        "online_link_observations": int(link_observations),
        "online_destination_arrival_rate": (
            float(link_arrivals / link_observations)
            if link_observations else None
        ),
        "landing_sigma_m": float(consequence["landing_sigma_m"]),
        "success_radius_m_evaluator_only": float(
            protocol["execution"]["success_radius_m_evaluator_only"]
        ),
        "latent_radius_posterior_instantiated": False,
        "hub_route_correction": protocol["online_correction"]["hub_route_level"],
        "wall_geometry_visible_to_planner": False,
        "native_ogbench_evaluation_goals_loaded": False,
        "native_evaluation_panel_accessed": False,
        "task_reward_used": False,
        "environment_reward_consumed": False,
        "rows": rows,
    }
    atomic_json(summary_path, payload)
    print(json.dumps({
        key: payload[key] for key in (
            "tasks", "episodes_per_task", "commands_per_episode",
            "success_by_episode_1", "success_by_episode_2",
            "mean_minimum_distance_m", "online_destination_arrival_rate",
            "landing_sigma_m", "success_radius_m_evaluator_only",
            "latent_radius_posterior_instantiated", "hub_route_correction",
        )
    }, indent=2, sort_keys=True))
    return payload


def audit(args: argparse.Namespace) -> dict:
    protocol = load_protocol(args.protocol)
    artifact = paths(args.preparation, "final")
    required = {
        "consequence": artifact["consequence"],
        "consequence_summary": artifact["consequence_summary"],
        "recorded_graph": artifact["graph"],
        "mobility": artifact["runtime"] / "planner/mobility.pt",
        "bridges": artifact["runtime"] / "planner/bridges.npz",
        "passages": artifact["runtime"] / "empirical_passage/metadata.json",
        "executor_freeze": args.executor_freeze,
        "validation_dataset": args.validation_dataset,
    }
    report = {
        "schema_version": 1,
        "method_revision": METHOD_REVISION,
        "claim_level": protocol["claim_level"],
        "declared_deviations": protocol["declared_deviations"],
        "oracle_inputs": [],
        "checks": {
            "all_final_R23_artifacts_exist": all(
                path.is_file() for path in required.values()
            ),
            "validation_dataset_hash_matches": (
                sha256(args.validation_dataset)
                == protocol["panel"]["validation_dataset_sha256"]
            ),
            "horizon_is_T_over_tau": (
                protocol["execution"]["commands_per_episode"]
                == protocol["execution"]["primitive_steps_per_episode"]
                // protocol["execution"]["fixed_command_duration"]
            ),
            "latent_radius_posterior_is_out_of_scope": any(
                row["name"] == "latent_radius_revision_pending"
                for row in protocol["declared_deviations"]
            ),
            "hub_route_correction_is_not_misrepresented": (
                protocol["online_correction"]["hub_route_level"]
                == "inactive_because_supplied_goal_evaluation_has_no_acquisition_hub_selection"
            ),
            "success_radius_is_evaluator_only": not protocol["execution"][
                "success_radius_read_by_planner"
            ],
            "native_panel_is_sealed": not protocol[
                "native_evaluation_panel_accessed"
            ],
        },
        "required_artifacts": {
            name: {"path": str(path), "exists": path.is_file()}
            for name, path in required.items()
        },
    }
    report["passed"] = all(report["checks"].values())
    atomic_json(args.output / "preflight.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        raise RuntimeError(f"R29 preflight failed: {report['checks']}")
    return report


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser()
    value.add_argument("command", choices=("audit", "freeze-panel", "evaluate"))
    value.add_argument("--protocol", type=Path, default=PROTOCOL)
    value.add_argument("--preparation", type=Path, required=True)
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
    elif args.command == "freeze-panel":
        freeze_panel(args)
    else:
        audit(args)
        evaluate(args)


if __name__ == "__main__":
    main()
