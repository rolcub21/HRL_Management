#!/usr/bin/env python3
"""R36: bounded first-arrival routing on the unchanged OGBench R23 runtime."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.supplied_goal_development_r29 import (
    evaluate as r29,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = HERE / "FIRST_ARRIVAL_ROUTER_PROTOCOL_R36.json"
REFERENCE = HERE / "FIRST_ARRIVAL_ROUTER_REFERENCE_R36.md"
METHOD_REVISION = "tfsn_ogbench_antmaze_large_first_arrival_router_r36"


def first_arrival_backup(contact, continuation) -> np.ndarray:
    """Probability of contact now or later, conditional on no contact now."""
    contact = np.asarray(contact, np.float32)
    continuation = np.asarray(continuation, np.float32)
    if contact.shape != continuation.shape:
        raise ValueError("first-arrival terms must have identical shapes")
    if not np.isfinite(contact).all() or np.any(contact < 0.0) or np.any(contact > 1.0):
        raise ValueError("contact must be finite and lie in [0, 1]")
    if (
        not np.isfinite(continuation).all()
        or np.any(continuation < 0.0)
        or np.any(continuation > 1.0 + 1e-6)
    ):
        raise ValueError("continuation must be finite and lie in [0, 1]")
    return np.clip(
        contact + (1.0 - contact) * continuation, 0.0, 1.0
    ).astype(np.float32)


def first_arrival_graph_values(
    graph,
    targets: np.ndarray,
    weight: np.ndarray,
    node_field: np.ndarray,
    horizon: int,
) -> tuple[np.ndarray, list[dict]]:
    """Finite-horizon first-arrival probability on recorded/model links."""
    node_field = np.asarray(node_field, np.float32).reshape(-1)
    targets = np.asarray(targets, np.int32)
    weight = np.asarray(weight, np.float32)
    if node_field.shape != (int(graph.node_count),):
        raise ValueError("node field has the wrong shape")
    if targets.shape != weight.shape or targets.shape[0] != int(graph.node_count):
        raise ValueError("bridge targets and weights must align by source node")
    if not np.isfinite(weight).all() or np.any(weight < 0.0) or np.any(weight > 1.0):
        raise ValueError("bridge weights must be probabilities")

    source = np.asarray(graph.source_index, np.int32)
    endpoint = np.asarray(graph.endpoint_index, np.int32)
    edge_weight = np.asarray(graph.edge_reliability, np.float32)
    values = np.zeros((int(horizon) + 1, int(graph.node_count)), np.float32)
    coverage = []
    for remaining in range(1, int(horizon) + 1):
        previous = values[remaining - 1]
        recorded_success = first_arrival_backup(
            node_field[endpoint], previous[endpoint]
        )
        recorded_q = (
            edge_weight * recorded_success
            + (1.0 - edge_weight) * previous[source]
        )
        row = np.zeros(int(graph.node_count), np.float32)
        np.maximum.at(row, source, recorded_q)

        bridge_success = first_arrival_backup(
            node_field[targets], previous[targets]
        )
        bridge_q = (
            weight * bridge_success
            + (1.0 - weight) * previous[:, None]
        )
        row = np.maximum(row, bridge_q.max(axis=1))
        values[remaining] = np.clip(row, 0.0, 1.0)
        coverage.append({
            "remaining": int(remaining),
            "positive_nodes": int(np.sum(row > 0.0)),
            "positive_fraction": float(np.mean(row > 0.0)),
            "meaningful_nodes": int(np.sum(row > 1e-6)),
            "meaningful_fraction": float(np.mean(row > 1e-6)),
            "minimum": float(row.min(initial=0.0)),
            "maximum": float(row.max(initial=0.0)),
        })
    return values, coverage


class FirstArrivalDestinationPlanner(
    r29.r71.SigmaGeneralizedDestinationArrivalPlanner
):
    """R71 correction with the routing objective changed, and nothing else."""

    method_revision = METHOD_REVISION
    planner_name = "R36_bounded_first_arrival_router_with_R71_link_correction"

    def _set_goal(self, fields):
        if not fields.contacted:
            return super()._set_goal(fields)
        self.acquisition_active = False
        if hasattr(fields, "goal"):
            key = ("first_arrival_supplied", *np.asarray(fields.goal, np.float32))
        else:
            rewards = np.asarray(getattr(fields, "rewards", ()), np.float32)
            key = (
                "first_arrival_return",
                len(getattr(fields, "coords", ())),
                int(np.sum(rewards > 0.0)),
            )
        if key == self.goal_key:
            return
        self.node_field = np.clip(
            fields.field(self.graph.nodes[:, :2]), 0.0, 1.0
        ).astype(np.float32)
        self.values, self.coverage = first_arrival_graph_values(
            self.graph,
            self.targets,
            self.weight,
            self.node_field,
            horizon=int(self.horizon),
        )
        self.goal_key = key

    def _candidate_value(
        self,
        state,
        commands,
        target_index,
        remaining,
        reliability,
        seed,
        return_members=False,
    ):
        if self.acquisition_active:
            return super()._candidate_value(
                state,
                commands,
                target_index,
                remaining,
                reliability,
                seed,
                return_members=return_members,
            )
        del seed
        commands = np.asarray(commands, np.float32).reshape(-1, 2)
        target = np.asarray(target_index, np.int32).reshape(-1)
        reliability = np.asarray(reliability, np.float32).reshape(-1)
        member_connection = self._exact_connections(state, commands, target)
        connection = member_connection.min(axis=1)
        destinations = self.graph.nodes[target, :2].astype(np.float32, copy=True)
        support, outcome = self._online_link_mass(state, commands, destinations)
        corrected_connection = r29.r48.bayesian_local_connection(
            member_connection, support, outcome
        )

        arrival = first_arrival_backup(
            self.node_field[target], self.values[int(remaining) - 1, target]
        )
        source_index = int(self.graph.project(
            np.asarray(state, np.float32)[None]
        )[0][0])
        failure = float(self.values[int(remaining) - 1, source_index])
        member_probability = corrected_connection * reliability[:, None]
        corrected_q = (
            member_probability * arrival[:, None]
            + (1.0 - member_probability) * failure
        ).astype(np.float32)
        empirical = np.divide(
            outcome,
            support,
            out=np.zeros_like(outcome),
            where=support > 0.0,
        )
        self._online_candidate_batches.append({
            "commands": commands.copy(),
            "destinations": destinations,
            "offline_connection": connection.astype(np.float32, copy=True),
            "corrected_connection": corrected_connection.min(axis=1),
            "support": support,
            "empirical": empirical,
        })
        if return_members:
            return (
                corrected_q.min(axis=1),
                corrected_connection.min(axis=1),
                corrected_q,
                corrected_connection,
            )
        return corrected_q.min(axis=1), corrected_connection.min(axis=1)

    def _positive_evidence_value(self, state, commands, fields, remaining, seed):
        del seed
        commands = np.asarray(commands, np.float32).reshape(-1, 2)
        nearest = self.node_xy_tree.query(commands, k=1, workers=-1)[1]
        arrival = first_arrival_backup(
            np.clip(fields.reward_rate(commands), 0.0, 1.0),
            self.values[int(remaining) - 1, nearest],
        )
        source_index = int(self.graph.project(
            np.asarray(state, np.float32)[None]
        )[0][0])
        failure = float(self.values[int(remaining) - 1, source_index])
        source = np.repeat(
            np.asarray(state, np.float32)[None], len(commands), axis=0
        )
        member = r29.r48.exact_member_connection(
            self.consequence, self.mobility, source, commands, commands
        )
        q = member * arrival[:, None] + (1.0 - member) * failure
        return q.min(axis=1), member.min(axis=1)

    def choose(self, *args, **kwargs):
        command, diagnostic = super().choose(*args, **kwargs)
        if not self.acquisition_active:
            minimum = float(self.values.min())
            maximum = float(self.values.max())
            selected = float(diagnostic["selected_score"])
            if minimum < -1e-7 or maximum > 1.0 + 1e-6:
                raise RuntimeError("R36 routing value escaped [0, 1]")
            if selected < -1e-7 or selected > 1.0 + 1e-6:
                raise RuntimeError("R36 selected score escaped [0, 1]")
            diagnostic.update({
                "routing_value_semantics": (
                    "bounded_probability_of_first_arrival_within_remaining_commands"
                ),
                "routing_backup": "F_plus_one_minus_F_times_V",
                "routing_failure_continuation": "source_node_previous_layer",
                "routing_value_minimum": minimum,
                "routing_value_maximum": maximum,
            })
        return command, diagnostic


def load_protocol(path: Path = PROTOCOL) -> dict:
    value = json.loads(Path(path).read_text())
    expected = {
        "protocol_id": METHOD_REVISION,
        "method_revision": METHOD_REVISION,
        "base_preparation_revision": (
            "tfsn_frozen_r74_ogbench_antmaze_large_preparation_r23"
        ),
        "changed_component": "routing_Bellman_backup_only",
        "native_evaluation_panel_accessed_before_revision": True,
        "native_task_rows_loaded_by_r36": False,
    }
    for key, item in expected.items():
        if value.get(key) != item:
            raise RuntimeError(f"R36 protocol has another {key}")
    reference = ROOT / value["method_reference"]
    if r29.sha256(reference) != value["method_reference_sha256"]:
        raise RuntimeError("R36 method reference changed")
    execution = value["execution"]
    if int(execution["commands_per_episode"]) != (
        int(execution["primitive_steps_per_episode"])
        // int(execution["fixed_command_duration"])
    ):
        raise RuntimeError("R36 horizon is not T/tau")
    return value


def _panel(args, protocol) -> dict:
    if r29.sha256(args.panel) != protocol["development_panel"]["sha256"]:
        raise RuntimeError("R36 development panel changed")
    panel = json.loads(args.panel.read_text())
    if panel.get("native_ogbench_evaluation_goals_loaded"):
        raise RuntimeError("R36 may not load native task goals")
    return panel


def audit(args: argparse.Namespace) -> dict:
    protocol = load_protocol(args.protocol)
    panel = _panel(args, protocol)
    artifact = r29.paths(args.preparation, "final")
    required = {
        "reference": ROOT / protocol["method_reference"],
        "development_panel": args.panel,
        "parent_development_summary": args.parent_summary,
        "recorded_graph": artifact["graph"],
        "consequence": artifact["consequence"],
        "mobility": artifact["runtime"] / "planner/mobility.pt",
        "bridges": artifact["runtime"] / "planner/bridges.npz",
        "executor_freeze": args.executor_freeze,
    }
    checks = {
        "required_files_exist": all(path.is_file() for path in required.values()),
        "parent_summary_hash_matches": (
            r29.sha256(args.parent_summary)
            == protocol["parent_development_result"]["sha256"]
        ),
        "reuses_exact_consumed_R29_panel": (
            len(panel["tasks"]) == int(protocol["development_panel"]["tasks"])
        ),
        "native_task_rows_not_loaded": not protocol["native_task_rows_loaded_by_r36"],
        "success_radius_is_evaluator_only": not protocol["execution"][
            "success_radius_read_by_planner"
        ],
        "candidate_set_is_unchanged": protocol["unchanged_components"][
            "candidate_commands"
        ] == "R29_exact_recorded_and_model_bridge_candidates",
        "online_correction_is_unchanged": protocol["unchanged_components"][
            "online_link_correction"
        ] == "R71_sigma_generalized_destination_arrival",
    }
    report = {
        "schema_version": 1,
        "method_revision": METHOD_REVISION,
        "claim_level": protocol["claim_level"],
        "declared_deviations": protocol["declared_deviations"],
        "oracle_inputs": protocol["oracle_inputs"],
        "changed_component": protocol["changed_component"],
        "checks": checks,
        "required_files": {
            name: {"path": str(path), "exists": path.is_file()}
            for name, path in required.items()
        },
    }
    report["passed"] = all(checks.values())
    args.output.mkdir(parents=True, exist_ok=True)
    r29.atomic_json(args.output / "preflight.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        raise RuntimeError(f"R36 preflight failed: {checks}")
    return report


def evaluate(args: argparse.Namespace) -> dict:
    protocol = load_protocol(args.protocol)
    audit(args)
    panel = _panel(args, protocol)
    summary_path = args.output / "summary.json"
    if summary_path.is_file():
        saved = json.loads(summary_path.read_text())
        if saved.get("method_revision") != METHOD_REVISION:
            raise RuntimeError("saved R36 summary has another method revision")
        print(json.dumps(saved, indent=2, sort_keys=True))
        return saved
    planner, executor, env, consequence = r29.load_runtime(
        args,
        protocol,
        planner_class=FirstArrivalDestinationPlanner,
        method_revision=METHOD_REVISION,
        planner_name=FirstArrivalDestinationPlanner.planner_name,
    )
    boxes = r29.wall_boxes()
    rows = []
    try:
        for task in panel["tasks"]:
            row = r29.evaluate_task(
                args,
                protocol,
                task,
                planner,
                executor,
                env,
                boxes,
                method_revision=METHOD_REVISION,
            )
            log_path = args.output / f"task_{int(task['task_id']):03d}.jsonl"
            logs = [
                json.loads(line) for line in log_path.read_text().splitlines()
                if line.strip()
            ]
            selected = np.asarray(
                [item["selected_score"] for item in logs], np.float64
            )
            row.update({
                "routing_value_semantics": (
                    "bounded_probability_of_first_arrival_within_remaining_commands"
                ),
                "selected_score_minimum": (
                    float(selected.min()) if len(selected) else 0.0
                ),
                "selected_score_maximum": float(selected.max(initial=0.0)),
                "value_table_minimum": float(planner.values.min()),
                "value_table_maximum": float(planner.values.max()),
            })
            r29.atomic_json(
                args.output / f"task_{int(task['task_id']):03d}.json", row
            )
            rows.append(row)
    finally:
        env.close()

    score_max = max(row["selected_score_maximum"] for row in rows)
    score_min = min(row["selected_score_minimum"] for row in rows)
    value_max = max(row["value_table_maximum"] for row in rows)
    value_min = min(row["value_table_minimum"] for row in rows)
    success_at_1 = float(np.mean([row["success_by_episode_1"] for row in rows]))
    checks = {
        "all_five_R29_tasks_succeed_in_episode_1": success_at_1 == 1.0,
        "selected_scores_are_bounded": (
            score_min >= -1e-7 and score_max <= 1.0 + 1e-6
        ),
        "graph_values_are_bounded": (
            value_min >= -1e-7 and value_max <= 1.0 + 1e-6
        ),
    }
    payload = {
        "schema_version": 1,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": r29.sha256(args.protocol),
        "panel": str(args.panel.resolve()),
        "panel_sha256": r29.sha256(args.panel),
        "method_revision": METHOD_REVISION,
        "claim_level": protocol["claim_level"],
        "declared_deviations": protocol["declared_deviations"],
        "oracle_inputs": protocol["oracle_inputs"],
        "changed_component": protocol["changed_component"],
        "tasks": len(rows),
        "episodes_per_task": int(protocol["panel"]["episodes_per_task"]),
        "commands_per_episode": int(protocol["execution"]["commands_per_episode"]),
        "success_by_episode_1": success_at_1,
        "success_by_episode_2": float(np.mean([
            row["success_by_episode_2"] for row in rows
        ])),
        "mean_minimum_distance_m": float(np.mean([
            row["minimum_distance_m"] for row in rows
        ])),
        "selected_score_minimum": float(score_min),
        "selected_score_maximum": float(score_max),
        "value_table_minimum": float(value_min),
        "value_table_maximum": float(value_max),
        "routing_value_semantics": (
            "bounded_probability_of_first_arrival_within_remaining_commands"
        ),
        "landing_sigma_m": float(consequence["landing_sigma_m"]),
        "success_radius_m_evaluator_only": float(
            protocol["execution"]["success_radius_m_evaluator_only"]
        ),
        "native_task_rows_loaded": False,
        "native_evaluation_panel_accessed_before_revision": True,
        "task_reward_used": False,
        "environment_reward_consumed": False,
        "checks": checks,
        "passed": all(checks.values()),
        "rows": rows,
    }
    r29.atomic_json(summary_path, payload)
    print(json.dumps({
        key: payload[key] for key in (
            "tasks",
            "success_by_episode_1",
            "success_by_episode_2",
            "mean_minimum_distance_m",
            "selected_score_maximum",
            "value_table_maximum",
            "passed",
        )
    }, indent=2, sort_keys=True))
    return payload


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser()
    value.add_argument("command", choices=("audit", "evaluate"))
    value.add_argument("--protocol", type=Path, default=PROTOCOL)
    value.add_argument("--preparation", type=Path, required=True)
    value.add_argument("--executor-freeze", type=Path, required=True)
    value.add_argument("--train-dataset", type=Path, required=True)
    value.add_argument("--validation-dataset", type=Path, required=True)
    value.add_argument("--panel", type=Path, required=True)
    value.add_argument("--parent-summary", type=Path, required=True)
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
