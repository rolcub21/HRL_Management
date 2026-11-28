#!/usr/bin/env python3
"""R40: R39 stochastic routing with explicit unsupported zero-value state."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    direct_xy_command_r38 as r38,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    long_route_paired_r37 as r37,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    stochastic_landing_router_r39 as r39,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23 import (
    audit_bridges,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_bootstrap import (
    atomic_json,
)
from projects.tfsn_consequence_value_iteration.shared.stochastic_landing_backup import (
    LandingAlias,
    TorchStochasticFirstArrival,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = HERE / "STOCHASTIC_LANDING_ROUTER_PROTOCOL_R40.json"
REFERENCE = HERE / "STOCHASTIC_LANDING_ROUTER_REFERENCE_R40.md"
METHOD_REVISION = "tfsn_ogbench_antmaze_large_explicit_unsupported_landing_r40"


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_protocol(path: Path = PROTOCOL) -> dict:
    value = json.loads(Path(path).read_text())
    expected = {
        "protocol_id": METHOD_REVISION,
        "method_revision": METHOD_REVISION,
        "base_method_revision": r39.METHOD_REVISION,
        "unsupported_endpoint_semantics": (
            "explicit_absorbing_zero_value_state_conservative_not_true"
        ),
        "inverted_landing_semantics": (
            "separate_absorbing_dead_state_value_zero"
        ),
        "renormalize_represented_mass": False,
        "model_prior_weight": 1.0,
        "native_task_rows_loaded_by_r40": False,
        "sealed_hidden_goal_panel_loaded_by_r40": False,
    }
    for key, item in expected.items():
        if value.get(key) != item:
            raise RuntimeError(f"R40 protocol has another {key}")
    reference = resolve(value["method_reference"])
    if reference.resolve() != REFERENCE.resolve():
        raise RuntimeError("R40 method reference changed")
    if r39.sha256(reference) != value["method_reference_sha256"]:
        raise RuntimeError("R40 method reference hash changed")
    for item in value["pinned_inputs"].values():
        pinned = resolve(item["path"])
        if r39.sha256(pinned) != item["sha256"]:
            raise RuntimeError(f"R40 pinned input changed: {pinned}")
    execution = value["execution"]
    if int(execution["commands_per_episode"]) != (
        int(execution["primitive_steps_per_episode"])
        // int(execution["fixed_command_duration"])
    ):
        raise RuntimeError("R40 horizon is not T/tau")
    return value


def _r39_report(protocol: dict) -> tuple[Path, dict]:
    path = resolve(protocol["pinned_inputs"]["R39_transition_metadata"]["path"])
    return path, json.loads(path.read_text())


def _validate_r39_failure(report: dict) -> dict:
    checks = dict(report.get("checks", {}))
    expected_false = "computationally_truncated_mass_is_negligible"
    absence_flags = {
        "native_task_rows_loaded",
        "sealed_hidden_goal_panel_loaded",
    }
    return {
        "R39_artifact_failed": report.get("passed") is False,
        "R39_failed_the_predeclared_negligibility_check": (
            checks.get(expected_false) is False
        ),
        "all_other_R39_transition_checks_passed": all(
            bool(value) for key, value in checks.items()
            if key != expected_false and key not in absence_flags
        ),
        "all_probability_mass_was_accounted": bool(
            checks.get("all_probability_mass_accounted")
        ),
        "R39_native_task_rows_were_absent": checks.get(
            "native_task_rows_loaded"
        ) is False,
        "R39_sealed_hidden_panel_was_absent": checks.get(
            "sealed_hidden_goal_panel_loaded"
        ) is False,
    }


def _worst_bridge_rows(args, report: dict, count: int) -> list[dict]:
    artifact = r39.paths(args.preparation, "final")
    with np.load(artifact["graph"], allow_pickle=False) as stored:
        nodes = np.asarray(stored["nodes"], np.float32)
    bridge_path = artifact["runtime"] / "planner/bridges.npz"
    with np.load(bridge_path, allow_pickle=False) as stored:
        target = np.asarray(stored["target_index"], np.int32)
        weight = np.asarray(stored["weight"], np.float32)
    candidates: list[tuple[float, int, int, np.ndarray]] = []
    transition_root = Path(report["recorded_transitions"]).parent
    for shard in report["bridge_shards"]:
        path = transition_root / "bridge_shards" / shard["file"]
        if r39.sha256(path) != shard["sha256"]:
            raise RuntimeError(f"R40 found changed R39 shard: {path}")
        with np.load(path, allow_pickle=False) as stored:
            unsupported = np.asarray(stored["truncated_mass"], np.float32)
        mean = unsupported.mean(axis=0)
        local_count = min(int(count), mean.size)
        flat = np.argpartition(mean.reshape(-1), -local_count)[-local_count:]
        for index in flat:
            local_node, slot = np.unravel_index(int(index), mean.shape)
            node = int(shard["begin"]) + int(local_node)
            candidates.append((
                float(mean[local_node, slot]),
                node,
                int(slot),
                unsupported[:, local_node, slot].copy(),
            ))
    candidates.sort(key=lambda row: row[0], reverse=True)
    selected = candidates[:int(count)]
    boxes = audit_bridges.wall_boxes()
    start = np.asarray([nodes[node, :2] for _, node, _, _ in selected])
    stop = np.asarray([
        nodes[target[node, slot], :2] for _, node, slot, _ in selected
    ])
    crossing = audit_bridges.intersects_boxes(start, stop, boxes)
    rows = []
    for rank, ((mean, node, slot, members), crosses) in enumerate(
        zip(selected, crossing), start=1
    ):
        target_node = int(target[node, slot])
        rows.append({
            "rank": rank,
            "source_node": node,
            "bridge_slot": slot,
            "target_node": target_node,
            "source_xy": nodes[node, :2].astype(float).tolist(),
            "command_target_xy": nodes[target_node, :2].astype(float).tolist(),
            "unsupported_mass_by_member": members.astype(float).tolist(),
            "unsupported_mass_mean": mean,
            "unsupported_mass_max": float(members.max()),
            "offline_bridge_weight": float(weight[node, slot]),
            "command_segment_crosses_wall": bool(crosses),
        })
    return rows


def adopt(args) -> dict:
    protocol = load_protocol(args.protocol)
    metadata_path, source = _r39_report(protocol)
    checks = _validate_r39_failure(source)
    worst = _worst_bridge_rows(
        args, source, int(protocol["worst_bridge_diagnostic"]["count"])
    )
    checks.update({
        "worst_bridge_diagnostic_complete": len(worst)
        == int(protocol["worst_bridge_diagnostic"]["count"]),
        "unsupported_mass_is_not_renormalized": not protocol[
            "renormalize_represented_mass"
        ],
        "geometry_is_diagnostic_only": protocol["worst_bridge_diagnostic"][
            "geometry_role"
        ] == "diagnostic_only_not_planner_or_training_input",
        "R40_native_task_rows_absent": not protocol[
            "native_task_rows_loaded_by_r40"
        ],
        "R40_sealed_hidden_panel_absent": not protocol[
            "sealed_hidden_goal_panel_loaded_by_r40"
        ],
    })
    payload = {
        "schema_version": 1,
        "method_revision": METHOD_REVISION,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": r39.sha256(args.protocol),
        "source_R39_metadata": str(metadata_path),
        "source_R39_metadata_sha256": r39.sha256(metadata_path),
        "transition_arrays_reused_byte_for_byte": True,
        "represented_mass_semantics": "roadmap_node_continuation",
        "inverted_mass_semantics": "absorbing_dead_state_value_zero",
        "unsupported_mass_semantics": (
            "absorbing_zero_value_state_conservative_not_true"
        ),
        "renormalized": False,
        "bridge_unsupported_mass_mean": source[
            "bridge_computational_truncated_mass_mean"
        ],
        "bridge_unsupported_mass_max": source[
            "bridge_computational_truncated_mass_max"
        ],
        "recorded_unsupported_mass_mean": source[
            "recorded_computational_truncated_mass_mean"
        ],
        "combined_unsupported_mass_mean": source[
            "combined_computational_truncated_mass_mean"
        ],
        "worst_bridge_rows": worst,
        "worst_bridge_wall_crossing_fraction": float(np.mean([
            row["command_segment_crosses_wall"] for row in worst
        ])),
        "wall_geometry_role": "diagnostic_only_not_planner_or_training_input",
        "checks": checks,
        "passed": all(checks.values()),
        "task_reward_used": False,
        "native_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
    }
    args.adoption.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.adoption, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["passed"]:
        raise RuntimeError(f"R40 transition adoption failed: {checks}")
    return payload


def load_transitions(args, graph):
    adoption = json.loads(args.adoption.read_text())
    if adoption.get("method_revision") != METHOD_REVISION or not adoption.get(
        "passed"
    ):
        raise RuntimeError("R40 adoption record has another contract")
    protocol = load_protocol(args.protocol)
    _path, report = _r39_report(protocol)
    root = Path(report["recorded_transitions"]).parent
    bridge_index, bridge_mass = [], []
    for shard in report["bridge_shards"]:
        path = root / "bridge_shards" / shard["file"]
        if r39.sha256(path) != shard["sha256"]:
            raise RuntimeError(f"R40 found changed R39 shard: {path}")
        with np.load(path, allow_pickle=False) as stored:
            bridge_index.append(np.asarray(stored["node_index"], np.int32))
            bridge_mass.append(np.asarray(stored["live_mass"], np.float32))
    recorded_path = Path(report["recorded_transitions"])
    if r39.sha256(recorded_path) != report["recorded_transitions_sha256"]:
        raise RuntimeError("R40 found changed R39 recorded transitions")
    with np.load(recorded_path, allow_pickle=False) as stored:
        recorded_index = np.asarray(stored["node_index"], np.int32)
        recorded_mass = np.asarray(stored["live_mass"], np.float32)
    recorded_alive = (
        r39.quaternion_uprightness(graph.nodes[graph.endpoint_index, 3:7]) > 0.0
    ).astype(np.float32)
    return (
        np.concatenate(bridge_index, axis=1),
        np.concatenate(bridge_mass, axis=1),
        recorded_index,
        recorded_mass,
        recorded_alive,
        report,
    )


class ExplicitUnsupportedPlanner(r39.StochasticLandingPlanner):
    method_revision = METHOD_REVISION
    planner_name = "R40_stochastic_first_arrival_explicit_unsupported_zero"

    def reset_online_correction_task(self):
        super().reset_online_correction_task()
        self.selected_unsupported_rows = []

    def choose(self, *args, **kwargs):
        command, diagnostic = super().choose(*args, **kwargs)
        if not self.acquisition_active:
            batches = [
                row for row in self._online_candidate_batches
                if "corrected_unsupported_mass_by_member" in row
            ]
            commands = np.concatenate([row["commands"] for row in batches])
            corrected = np.concatenate([
                row["corrected_connection"] for row in batches
            ])
            unsupported = np.concatenate([
                row["corrected_unsupported_mass_by_member"] for row in batches
            ])
            exact = np.flatnonzero(np.all(
                commands == np.asarray(command, np.float32)[None], axis=1
            ))
            if not len(exact):
                raise RuntimeError("R40 selected command has no outcome batch")
            selected_connection = float(diagnostic["selected_connection_weight"])
            index = int(exact[np.argmin(np.abs(
                corrected[exact] - selected_connection
            ))])
            member = unsupported[index].astype(np.float32)
            row = {
                "unsupported_mass_by_member": member.astype(float).tolist(),
                "unsupported_mass_mean": float(member.mean()),
                "unsupported_mass_max": float(member.max()),
            }
            self.selected_unsupported_rows.append(row)
            diagnostic.update({
                "unsupported_endpoint_semantics": (
                    "explicit_absorbing_zero_value_state_conservative_not_true"
                ),
                "selected_unsupported_mass_by_member": row[
                    "unsupported_mass_by_member"
                ],
                "selected_unsupported_mass_mean": row[
                    "unsupported_mass_mean"
                ],
                "selected_unsupported_mass_max": row[
                    "unsupported_mass_max"
                ],
                "represented_mass_renormalized": False,
            })
        return command, diagnostic


def load_runtime(args, protocol):
    planner, executor, env, summary = r37.r36.r29.load_runtime(
        args,
        protocol,
        planner_class=ExplicitUnsupportedPlanner,
        method_revision=METHOD_REVISION,
        planner_name=ExplicitUnsupportedPlanner.planner_name,
    )
    arrays = load_transitions(args, planner.graph)
    bridge_index, bridge_mass, recorded_index, recorded_mass, alive, report = arrays
    solver = TorchStochasticFirstArrival(
        bridge_index,
        bridge_mass,
        recorded_index,
        recorded_mass,
        planner.graph.source_index,
        planner.graph.endpoint_index,
        alive,
        planner.graph.edge_reliability,
        args.device,
    )
    planner.configure_stochastic_solver(
        solver,
        LandingAlias(
            planner.graph.nodes[:, :2], float(report["landing_alias_radius_m"])
        ),
        report,
    )
    return planner, executor, env, summary


def audit(args) -> dict:
    protocol = load_protocol(args.protocol)
    adoption = json.loads(args.adoption.read_text()) if args.adoption.is_file() else {}
    panel = json.loads(resolve(
        protocol["pinned_inputs"]["R37_panel"]["path"]
    ).read_text())
    direct = json.loads(resolve(
        protocol["pinned_inputs"]["R38_direct_XY_summary"]["path"]
    ).read_text())
    checks = {
        "R40_adoption_passed": adoption.get("passed") is True,
        "R40_adoption_revision_matches": adoption.get("method_revision")
        == METHOD_REVISION,
        "five_gate_tasks": len(panel["tasks"]) == 5,
        "direct_XY_gate_is_22_of_25": direct["direct_XY_success_rate"] == 0.88
        and direct["episodes"] == 25,
        "unsupported_is_explicit_zero_not_renormalized": (
            protocol["unsupported_endpoint_semantics"]
            == "explicit_absorbing_zero_value_state_conservative_not_true"
            and protocol["renormalize_represented_mass"] is False
        ),
        "native_task_rows_not_loaded": not protocol[
            "native_task_rows_loaded_by_r40"
        ],
        "hidden_panel_not_loaded": not protocol[
            "sealed_hidden_goal_panel_loaded_by_r40"
        ],
        "same_backup_declared_everywhere": protocol["same_backup_scope"]
        == ["supplied_goal", "return", "hub_reachability"],
    }
    payload = {
        "schema_version": 1,
        "method_revision": METHOD_REVISION,
        "claim_level": protocol["claim_level"],
        "declared_deviations": protocol["declared_deviations"],
        "oracle_inputs": protocol["oracle_inputs"],
        "checks": checks,
        "passed": all(checks.values()),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / "preflight.json", payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["passed"]:
        raise RuntimeError(f"R40 preflight failed: {checks}")
    return payload


def _aggregate_landing(rows: list[dict]) -> dict:
    observed = [
        episode["R40"]["selected_command_landing_calibration"]
        for task in rows for episode in task["episodes"]
        if episode["R40"]["selected_command_landing_calibration"]["observations"]
        > 0
    ]
    total = int(sum(row["observations"] for row in observed))

    def mean(key):
        if not total:
            return None
        return float(sum(
            row["observations"] * float(row[key]) for row in observed
        ) / total)

    return {
        "observations": total,
        "episodes_with_observations": len(observed),
        "last_success_commands_censored": True,
        "role": "post_selection_diagnostic_only_not_a_gate_or_planner_input",
        "observed_destination_arrival_rate": mean(
            "observed_destination_arrival_rate"
        ),
        "pessimistic_predicted_destination_arrival_mean": mean(
            "pessimistic_predicted_destination_arrival_mean"
        ),
        "pessimistic_destination_arrival_brier": mean(
            "pessimistic_destination_arrival_brier"
        ),
        "observed_inversion_rate": mean("observed_inversion_rate"),
        "predicted_inversion_rate_mean": mean(
            "predicted_inversion_rate_mean"
        ),
        "inversion_brier": mean("inversion_brier"),
    }


def evaluate(args) -> dict:
    protocol = load_protocol(args.protocol)
    audit(args)
    summary_path = args.output / "summary.json"
    if summary_path.is_file():
        saved = json.loads(summary_path.read_text())
        if saved.get("method_revision") != METHOD_REVISION:
            raise RuntimeError("saved R40 result has another revision")
        print(json.dumps(saved, indent=2, sort_keys=True))
        return saved
    panel = json.loads(resolve(
        protocol["pinned_inputs"]["R37_panel"]["path"]
    ).read_text())
    direct = json.loads(resolve(
        protocol["pinned_inputs"]["R38_direct_XY_summary"]["path"]
    ).read_text())
    direct_by_task = {int(row["task_id"]): row for row in direct["rows"]}
    planner, executor, env, _summary = load_runtime(args, protocol)
    geodesic = r37.r34.MazeVisibilityGeodesic(env.native)
    rows = []
    try:
        for task in panel["tasks"]:
            task_id = int(task["task_id"])
            task_path = args.output / f"task_{task_id:03d}.json"
            if task_path.is_file():
                saved = json.loads(task_path.read_text())
                if saved.get("method_revision") != METHOD_REVISION:
                    raise RuntimeError("saved R40 task has another revision")
                rows.append(saved)
                continue
            start = np.asarray(task["start_xy"], np.float32)
            goal = np.asarray(task["goal_xy"], np.float32)
            direct_episodes = direct_by_task[task_id]["episodes"]
            episodes = []
            for direct_episode in direct_episodes:
                seed = int(direct_episode["reset_seed"])
                routed, _initial = r37.evaluate_r36_episode(
                    protocol, planner, executor, env, geodesic,
                    start, goal, seed,
                )
                routed["controller"] = ExplicitUnsupportedPlanner.planner_name
                routed["selected_command_landing_calibration"] = (
                    r39.selected_command_landing_calibration(planner)
                )
                routed["selected_command_unsupported_mass"] = list(
                    planner.selected_unsupported_rows
                )
                episodes.append({
                    "episode": int(direct_episode["episode"]),
                    "reset_seed": seed,
                    "R40": routed,
                    "direct_XY": direct_episode["direct_xy"],
                })
            row = {
                "schema_version": 1,
                "method_revision": METHOD_REVISION,
                **task,
                "episodes": episodes,
                "R40_success_rate": float(np.mean([
                    episode["R40"]["success"] for episode in episodes
                ])),
                "direct_XY_success_rate": float(np.mean([
                    episode["direct_XY"]["success"] for episode in episodes
                ])),
            }
            atomic_json(task_path, row)
            rows.append(row)
            print(
                f"R40 task={task_id + 1}/5 "
                f"R40={row['R40_success_rate']:.3f} "
                f"direct_XY={row['direct_XY_success_rate']:.3f}",
                flush=True,
            )
    finally:
        env.close()
    episodes = [episode for task in rows for episode in task["episodes"]]
    success = np.asarray([episode["R40"]["success"] for episode in episodes], bool)
    direct_success = np.asarray([
        episode["direct_XY"]["success"] for episode in episodes
    ], bool)
    progress = np.asarray([
        episode["R40"]["geodesic_progress_per_100_steps_m"]
        for episode in episodes
    ], np.float64)
    direct_progress = np.asarray([
        episode["direct_XY"]["geodesic_progress_per_100_steps_m"]
        for episode in episodes
    ], np.float64)
    start_scores = np.asarray([
        episode["R40"]["commands"][0]["selected_score"]
        for episode in episodes if episode["R40"]["commands"]
    ], np.float64)
    start_outcomes = np.asarray([
        episode["R40"]["success"]
        for episode in episodes if episode["R40"]["commands"]
    ], np.float64)
    unsupported_rows = [
        row
        for episode in episodes
        for row in episode["R40"]["selected_command_unsupported_mass"]
    ]
    unsupported_mean = np.asarray([
        row["unsupported_mass_mean"] for row in unsupported_rows
    ], np.float64)
    unsupported_max = np.asarray([
        row["unsupported_mass_max"] for row in unsupported_rows
    ], np.float64)
    calibration_rows = [
        {
            "task_id": int(task["task_id"]),
            "episode": int(episode["episode"]),
            "predicted_first_arrival_probability": float(
                episode["R40"]["commands"][0]["selected_score"]
            ),
            "observed_success": bool(episode["R40"]["success"]),
        }
        for task in rows for episode in task["episodes"]
        if episode["R40"]["commands"]
    ]
    landing = _aggregate_landing(rows)
    checks = {
        "R40_success_count_at_least_22_of_25": int(success.sum())
        >= int(protocol["gate"]["direct_XY_success_count"]),
        "R40_success_not_below_paired_direct_XY": float(success.mean())
        >= float(direct_success.mean()),
        "R40_progress_not_below_direct_XY": float(progress.mean())
        >= float(protocol["gate"]["direct_XY_progress_per_100_steps_m"]),
        "values_are_bounded": bool(np.all(
            (start_scores >= 0.0) & (start_scores <= 1.0 + 1e-6)
        )),
        "starting_value_calibration_reported": len(calibration_rows) == 25,
        "selected_command_unsupported_mass_reported": len(unsupported_rows) > 0,
        "selected_command_landing_calibration_reported": landing[
            "observations"
        ] > 0,
    }
    payload = {
        "schema_version": 1,
        "method_revision": METHOD_REVISION,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": r39.sha256(args.protocol),
        "tasks": len(rows),
        "episodes": len(episodes),
        "R40_success_count": int(success.sum()),
        "R40_success_rate": float(success.mean()),
        "direct_XY_success_count": int(direct_success.sum()),
        "direct_XY_success_rate": float(direct_success.mean()),
        "R40_progress_per_100_steps_m": float(progress.mean()),
        "direct_XY_progress_per_100_steps_m": float(direct_progress.mean()),
        "start_value_mean": float(start_scores.mean()),
        "start_value_observed_success_rate": float(start_outcomes.mean()),
        "start_value_brier_score": float(np.mean(np.square(
            start_scores - start_outcomes
        ))),
        "start_value_calibration_rows": calibration_rows,
        "selected_command_unsupported_mass": {
            "commands": len(unsupported_rows),
            "mean": float(unsupported_mean.mean()),
            "median": float(np.median(unsupported_mean)),
            "p90": float(np.quantile(unsupported_mean, 0.9)),
            "maximum_member_mass_mean": float(unsupported_max.mean()),
            "maximum_member_mass_max": float(unsupported_max.max()),
            "fraction_mean_at_least_0p01": float(np.mean(
                unsupported_mean >= 0.01
            )),
        },
        "selected_command_landing_distribution_calibration": landing,
        "paired_outcomes": {
            "both_success": int(np.sum(success & direct_success)),
            "R40_only": int(np.sum(success & ~direct_success)),
            "direct_XY_only": int(np.sum(~success & direct_success)),
            "both_fail": int(np.sum(~success & ~direct_success)),
        },
        "checks": checks,
        "passed": all(checks.values()),
        "task_reward_used": False,
        "native_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "rows": rows,
    }
    atomic_json(summary_path, payload)
    print(json.dumps({
        key: payload[key] for key in (
            "R40_success_count",
            "R40_success_rate",
            "direct_XY_success_count",
            "direct_XY_success_rate",
            "R40_progress_per_100_steps_m",
            "direct_XY_progress_per_100_steps_m",
            "start_value_brier_score",
            "selected_command_unsupported_mass",
            "paired_outcomes",
            "checks",
            "passed",
        )
    }, indent=2, sort_keys=True))
    return payload


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser()
    value.add_argument("command", choices=("adopt", "audit", "evaluate"))
    value.add_argument("--protocol", type=Path, default=PROTOCOL)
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
    if args.command == "adopt":
        adopt(args)
    elif args.command == "audit":
        audit(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
