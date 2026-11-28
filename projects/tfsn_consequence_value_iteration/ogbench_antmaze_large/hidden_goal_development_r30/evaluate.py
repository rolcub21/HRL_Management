#!/usr/bin/env python3
"""Fresh hidden-goal OGBench Large development for the R30 revision."""

from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np

if "gymnasium_robotics" not in sys.modules:
    sys.modules["gymnasium_robotics"] = types.ModuleType("gymnasium_robotics")

from projects.tfsn_consequence_value_iteration.antmaze import r48_rule_free_r39 as r48
from projects.tfsn_consequence_value_iteration.antmaze import r56_e549_supplied_goal as r56
from projects.tfsn_consequence_value_iteration.antmaze import r65_r52_area_weighted_hubs as r65
from projects.tfsn_consequence_value_iteration.antmaze import r67_e549_hub_routed_exploration as r67
from projects.tfsn_consequence_value_iteration.antmaze import r72_hub_route_correction as r72
from projects.tfsn_consequence_value_iteration.antmaze import r74_reach_scale_route_correction as r74
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_alignment import (
    OnDemandReachability,
    reach_covariance,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.prepare_stage import paths
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.supplied_goal_development_r29.evaluate import (
    load_runtime as load_supplied_runtime,
    sha256,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_bootstrap import (
    atomic_json,
    atomic_npz,
)
from projects.tfsn_consequence_value_iteration.shared.frozen_hub_method import (
    alias_hub_candidates,
    isotropic_landing_cubature,
    latent_hub_coverage_torch,
)
from projects.tfsn_consequence_value_iteration.shared.latent_detection import LatentRadiusPosterior


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PROTOCOL = HERE / "protocol.json"
SHARED_PROTOCOL = ROOT / "projects/tfsn_consequence_value_iteration/shared/latent_resolution_r30_protocol.json"
SCALES = ROOT / "projects/tfsn_consequence_value_iteration/results/latent_resolution_r30/scales.json"
METHOD_REVISION = "tfsn_r30_ogbench_antmaze_large_hidden_goal_development"


def contract():
    value = json.loads(PROTOCOL.read_text())
    expected = {
        "protocol_id": METHOD_REVISION,
        "method_revision": METHOD_REVISION,
        "oracle_inputs": [],
        "native_evaluation_panel_accessed": False,
        "confirmation_panel_accessed": False,
    }
    for key, item in expected.items():
        if value.get(key) != item:
            raise RuntimeError(f"R30 OGBench protocol has another {key}")
    reference = ROOT / value["method_reference"]
    if sha256(reference) != value["method_reference_sha256"]:
        raise RuntimeError("R30 method reference changed")
    scales = json.loads(SCALES.read_text())
    if scales.get("protocol_sha256") != sha256(SHARED_PROTOCOL):
        raise RuntimeError("R30 scale report has another protocol")
    return value, scales["domains"]["ogbench_antmaze_large"]


def freeze_panel(args):
    protocol, _domain = contract()
    panel = protocol["panel"]
    if sha256(args.validation_dataset) != panel["validation_dataset_sha256"]:
        raise RuntimeError("R30 validation dataset changed")
    with np.load(args.validation_dataset, allow_pickle=False) as stored:
        observation = np.asarray(stored["observations"], np.float32)
    rng = np.random.default_rng(int(panel["selection_seed"]))
    candidates = int(panel["selection_candidates"])
    selected = rng.choice(len(observation), size=2 * candidates, replace=False)
    source_index = selected[:candidates]
    goal_index = selected[candidates:]
    start = observation[source_index, :2]
    goal = observation[goal_index, :2]
    distance = np.linalg.norm(goal - start, axis=1)
    quantiles = (np.arange(int(panel["tasks"])) + 0.5) / int(panel["tasks"])
    target_distance = np.quantile(distance, quantiles)
    available = np.ones(candidates, bool)
    chosen = []
    for target in target_distance:
        score = np.where(available, np.abs(distance - target), np.inf)
        index = int(np.argmin(score))
        available[index] = False
        chosen.append(index)
    rows = [
        {
            "task_id": task,
            "start_validation_index": int(source_index[index]),
            "goal_validation_index": int(goal_index[index]),
            "start_xy": start[index].astype(float).tolist(),
            "goal_xy": goal[index].astype(float).tolist(),
            "euclidean_distance_m": float(distance[index]),
            "distance_quantile_target": float(quantiles[task]),
            "reset_seed": int(protocol["execution"]["evaluation_seed"] + task),
        }
        for task, index in enumerate(chosen)
    ]
    payload = {
        "schema_version": 1,
        "protocol": str(PROTOCOL.resolve()),
        "protocol_sha256": sha256(PROTOCOL),
        "method_revision": METHOD_REVISION,
        "selection_rule": panel["selection_rule"],
        "selection_seed": int(panel["selection_seed"]),
        "validation_dataset": str(args.validation_dataset.resolve()),
        "validation_dataset_sha256": sha256(args.validation_dataset),
        "native_ogbench_task_rows_loaded": False,
        "native_ogbench_evaluation_goals_loaded": False,
        "tasks": rows,
    }
    if args.panel.is_file():
        if json.loads(args.panel.read_text()) != payload:
            raise RuntimeError("frozen R30 hidden panel changed")
    else:
        atomic_json(args.panel, payload)
        atomic_npz(
            args.panel.with_suffix(".npz"),
            start_validation_index=source_index[np.asarray(chosen)],
            goal_validation_index=goal_index[np.asarray(chosen)],
            start_xy=start[np.asarray(chosen)],
            goal_xy=goal[np.asarray(chosen)],
        )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def _area_posterior(nodes, sigma):
    _protocol, domain = contract()
    support = np.unique(np.asarray(nodes)[:, :2].astype(np.float64), axis=0)
    prior, _occupied, _origin = r65.area_weights(support, float(sigma))
    posterior = LatentRadiusPosterior(
        support, rho_min=float(domain["rho_min_m"])
    )
    posterior._prior_per_goal = prior.copy()
    posterior._refresh()
    return posterior


def _coverage(posterior, hub_xy, device, chunk_size):
    offsets, weights = isotropic_landing_cubature(
        posterior.goal_dim, float(r48.SIGMA)
    )
    return latent_hub_coverage_torch(
        posterior,
        hub_xy,
        device,
        chunk_size,
        landing_offsets=offsets,
        landing_weights=weights,
    )


def runtime(args, protocol):
    planner, executor, raw_env, summary = load_supplied_runtime(args, protocol)
    artifact = paths(args.preparation, "final")
    runtime_args = SimpleNamespace(
        graph=artifact["graph"], device=args.device,
        seed=int(protocol["execution"]["evaluation_seed"]),
        root=args.preparation,
    )
    graph, _planner_artifact, _landmark, targets, weight = r48._load_bridges(
        runtime_args
    )
    representative, _inverse, _origin = alias_hub_candidates(
        graph.nodes[:, :2], float(summary["landing_sigma_m"])
    )
    hub_nodes = np.asarray(representative, np.int32)
    hub_xy = graph.nodes[hub_nodes, :2].astype(np.float64)
    arrays = (
        artifact, summary, graph.nodes, graph.source_index,
        graph.endpoint_index, graph.edge_reliability, targets, weight,
    )
    r74.configure_implementation()
    r74.implementation._bind_r72_contract()
    r67._area_posterior = _area_posterior
    r72.latent_hub_coverage_torch = _coverage
    scorer = r74.ReachScaleHubRouteCorrectedScorer(
        planner,
        arrays,
        hub_nodes,
        reach_covariance(graph, float(summary["landing_sigma_m"])),
        args.device,
    )
    planner.hub_score_override = scorer
    planner.hub_attempt_observer = scorer
    planner.method_revision = METHOD_REVISION
    planner.planner_name = "R74_with_R30_latent_resolution_OGBench"
    return (
        planner, executor, raw_env, graph, hub_nodes, hub_xy,
        OnDemandReachability(scorer, hub_nodes), summary,
    )


def _observation(state):
    return {
        "achieved_goal": np.asarray(state[:2], np.float32),
        "observation": np.asarray(state[2:], np.float32),
    }


class EnvironmentAdapter:
    def __init__(self, raw):
        self.raw = raw
        self.start_xy = None
        self.episode = -1

    def reset(self, seed):
        self.episode += 1
        state = self.raw.reset_xy(self.start_xy, int(seed))
        return _observation(state), {}

    def step(self, action):
        observation, reward, terminated, truncated, info = self.raw.env.step(action)
        return _observation(np.asarray(observation, np.float32)), reward, terminated, truncated, info

    def close(self):
        self.raw.close()


class ExecutorAdapter:
    def __init__(self, raw, env):
        self.raw = raw
        self.env = env
        self.step_in_command = 0

    def reset_seed(self, seed):
        self.raw.reset_seed(seed)
        self.step_in_command = 0

    def action(self, state, command):
        if self.step_in_command == 0:
            self.raw.begin_command(state, command)
            self.env.raw.native.set_goal(goal_xy=np.asarray(command, np.float32))
        action = self.raw.action(state, command)
        self.step_in_command = (self.step_in_command + 1) % 100
        return action


def _episode_diagnostics(log_path, episodes, posterior_trace, distance_trace):
    logs = []
    if log_path.is_file():
        logs = [
            json.loads(line) for line in log_path.read_text().splitlines()
            if line.strip()
        ]
    result = []
    feasible = evidence = None
    for episode in range(int(episodes)):
        commands = [row for row in logs if int(row["episode"]) == episode]
        acquisition = [row for row in commands if row["phase"] == "acquisition"]
        belief = [
            row for row in posterior_trace
            if int(row["episode"]) == episode
        ]
        if belief:
            feasible = int(belief[-1]["feasible_candidates"])
            evidence = float(belief[-1]["marginal_evidence"])
        distances = [
            float(row["minimum_goal_distance_m"])
            for row in distance_trace if int(row["episode"]) == episode
        ]
        new_cells = int(sum(int(row["new_1m_cells"]) for row in acquisition))
        result.append({
            "episode": int(episode),
            "acquisition_commands": int(len(acquisition)),
            "new_1m_cells": new_cells,
            "new_1m_cells_per_command": (
                new_cells / len(acquisition) if acquisition else None
            ),
            "zero_new_1m_cell_fraction": (
                float(np.mean([
                    int(row["new_1m_cells"]) == 0 for row in acquisition
                ])) if acquisition else None
            ),
            "selected_hubs": int(sum(
                bool(row.get("hub_selected_this_command"))
                for row in acquisition
            )),
            "posterior_updates": int(len(belief)),
            "posterior_feasible_candidates": feasible,
            "posterior_marginal_evidence": evidence,
            "posterior_collapsed": bool(feasible == 0) if feasible is not None else False,
            "minimum_goal_distance_m": min(distances) if distances else None,
        })
    return result


def _aggregate(rows, episodes):
    contacts = [row["first_contact_episode"] for row in rows]
    acquisition_curve = [
        float(np.mean([
            value is not None and int(value) < episode
            for value in contacts
        ]))
        for episode in range(1, int(episodes) + 1)
    ]
    coverage = []
    for episode in range(int(episodes)):
        episode_rows = [
            row["episode_acquisition_diagnostics"][episode] for row in rows
        ]
        commands = sum(int(row["acquisition_commands"]) for row in episode_rows)
        new_cells = sum(int(row["new_1m_cells"]) for row in episode_rows)
        zero_commands = sum(
            float(row["zero_new_1m_cell_fraction"])
            * int(row["acquisition_commands"])
            for row in episode_rows
            if row["zero_new_1m_cell_fraction"] is not None
        )
        coverage.append({
            "episode": int(episode),
            "active_acquisition_commands": int(commands),
            "new_1m_cells": int(new_cells),
            "new_1m_cells_per_command": (
                new_cells / commands if commands else None
            ),
            "zero_new_1m_cell_fraction": (
                zero_commands / commands if commands else None
            ),
        })
    return acquisition_curve, coverage


def evaluate(args):
    protocol, domain = contract()
    panel = freeze_panel(args)
    args.output.mkdir(parents=True, exist_ok=True)
    planner, raw_executor, raw_env, graph, hub_nodes, hub_xy, reachability, summary = runtime(args, protocol)
    env = EnvironmentAdapter(raw_env)
    executor = ExecutorAdapter(raw_executor, env)
    tasks = {int(row["task_id"]): row for row in panel["tasks"]}
    original_task = r48.r31.r22._task
    r48.r31.r22._task = lambda _root, task_id: {
        "goal": tasks[int(task_id)]["goal_xy"],
        "reset_seed": tasks[int(task_id)]["reset_seed"],
    }
    r48.HORIZON = int(protocol["execution"]["commands_per_episode"])
    r67.METHOD_REVISION = METHOD_REVISION
    r67.REFERENCE = ROOT / protocol["method_reference"]
    r67.PROTOCOL = PROTOCOL
    rows = []
    try:
        for task_id, task in tasks.items():
            env.start_xy = np.asarray(task["start_xy"], np.float32)
            env.episode = -1
            executor.reset_seed(
                int(protocol["execution"]["evaluation_seed"] + task_id)
            )
            posterior_trace, distance_trace = [], []
            original_update = r67._negative_path_update
            original_execute = r48._execute_evaluator_command

            def traced_update(posterior, passage_xy):
                elapsed = original_update(posterior, passage_xy)
                posterior_trace.append({
                    "episode": int(env.episode),
                    "negative_observations": int(
                        posterior.negative_observations
                    ),
                    "feasible_candidates": int(posterior.feasible.sum()),
                    "marginal_evidence": float(posterior.marginal_evidence),
                })
                return elapsed

            def traced_execute(*execute_args, **execute_kwargs):
                trajectory, rewards = original_execute(
                    *execute_args, **execute_kwargs
                )
                goal = np.asarray(execute_args[4], np.float32)
                distance_trace.append({
                    "episode": int(env.episode),
                    "minimum_goal_distance_m": float(np.linalg.norm(
                        trajectory[:, :2] - goal[None], axis=1
                    ).min()),
                })
                return trajectory, rewards

            r67._negative_path_update = traced_update
            r48._execute_evaluator_command = traced_execute
            try:
                row = r67._evaluate_task(
                    SimpleNamespace(
                        root=args.preparation,
                        seed=int(protocol["execution"]["evaluation_seed"]),
                        episodes=int(protocol["panel"]["episodes_per_task"]),
                    ),
                    planner, executor, env, task_id, args.output,
                    hub_nodes, hub_xy, reachability, graph.nodes,
                    float(summary["landing_sigma_m"]),
                )
            finally:
                r67._negative_path_update = original_update
                r48._execute_evaluator_command = original_execute
            episode_diagnostics = _episode_diagnostics(
                args.output / f"task_{task_id:03d}.jsonl",
                int(protocol["panel"]["episodes_per_task"]),
                posterior_trace,
                distance_trace,
            )
            row.update({
                "start_xy": task["start_xy"],
                "goal_validation_index": task["goal_validation_index"],
                "episode_acquisition_diagnostics": episode_diagnostics,
                "posterior_update_trace": posterior_trace,
                "posterior_collapsed": bool(
                    int(row["posterior_feasible_candidates"]) == 0
                ),
                "minimum_goal_distance_m": min(
                    (
                        float(value["minimum_goal_distance_m"])
                        for value in episode_diagnostics
                        if value["minimum_goal_distance_m"] is not None
                    ),
                    default=None,
                ),
                "native_evaluation_panel_accessed": False,
            })
            atomic_json(args.output / f"task_{task_id:03d}.json", row)
            rows.append(row)
    finally:
        r48.r31.r22._task = original_task
        env.close()
    contacts = [row["first_contact_episode"] for row in rows]
    acquisition_curve, coverage_by_episode = _aggregate(
        rows, int(protocol["panel"]["episodes_per_task"])
    )
    return_success = [
        success
        for row in rows if row["first_contact_episode"] is not None
        for success in row["successes"][row["first_contact_episode"] + 1:]
    ]
    result = {
        "schema_version": 1,
        "protocol": str(PROTOCOL.resolve()),
        "protocol_sha256": sha256(PROTOCOL),
        "panel": str(args.panel.resolve()),
        "panel_sha256": sha256(args.panel),
        "method_revision": METHOD_REVISION,
        "claim_level": protocol["claim_level"],
        "declared_deviations": protocol["declared_deviations"],
        "oracle_inputs": [],
        "tasks": len(rows),
        "episodes_per_task": int(protocol["panel"]["episodes_per_task"]),
        "commands_per_episode": int(protocol["execution"]["commands_per_episode"]),
        "acquired_tasks": int(sum(value is not None for value in contacts)),
        "acquisition_at_1": float(np.mean([value == 0 for value in contacts])),
        "acquisition_at_5": float(np.mean([value is not None and value < 5 for value in contacts])),
        "acquisition_at_10": float(np.mean([value is not None and value < 10 for value in contacts])),
        "acquisition_at_20": float(np.mean([value is not None and value < 20 for value in contacts])),
        "acquisition_by_episode": acquisition_curve,
        "coverage_by_episode": coverage_by_episode,
        "mean_e2e": float(np.mean([
            float(row["mean_e2e"]) for row in rows
        ])),
        "pooled_conditional_return": (
            float(np.mean(return_success)) if return_success else None
        ),
        "minimum_posterior_feasible_candidates": int(min(
            int(row["posterior_feasible_candidates"]) for row in rows
        )),
        "posterior_collapse_count": int(sum(
            bool(row["posterior_collapsed"]) for row in rows
        )),
        "mean_acquisition_new_1m_cells_per_command": float(np.mean([
            float(row["acquisition_new_1m_cells_per_command"])
            for row in rows
        ])),
        "rho_min_m": float(domain["rho_min_m"]),
        "landing_sigma_m": float(domain["landing_sigma_m"]),
        "performance_gate": protocol["performance_gate"],
        "performance_gate_reason": protocol["performance_gate_reason"],
        "native_ogbench_evaluation_goals_loaded": False,
        "native_evaluation_panel_accessed": False,
        "task_reward_used": False,
        "environment_reward_consumed": False,
        "rows": rows,
    }
    atomic_json(args.output / "summary.json", result)
    print(json.dumps({key: result[key] for key in (
        "tasks", "episodes_per_task", "commands_per_episode",
        "acquired_tasks", "acquisition_at_1", "acquisition_at_5",
        "acquisition_at_10", "acquisition_at_20", "rho_min_m",
        "mean_e2e", "pooled_conditional_return",
        "minimum_posterior_feasible_candidates",
        "posterior_collapse_count",
        "mean_acquisition_new_1m_cells_per_command",
        "landing_sigma_m", "native_evaluation_panel_accessed",
    )}, indent=2, sort_keys=True))
    return result


def audit(args):
    protocol, domain = contract()
    required = [
        args.executor_freeze, args.train_dataset, args.validation_dataset,
        paths(args.preparation, "final")["graph"],
        paths(args.preparation, "final")["consequence"],
        SCALES,
    ]
    checks = {
        "required_artifacts_exist": all(path.is_file() for path in required),
        "validation_hash_matches": sha256(args.validation_dataset) == protocol["panel"]["validation_dataset_sha256"],
        "horizon_is_T_over_tau": protocol["execution"]["commands_per_episode"] == protocol["execution"]["primitive_steps_per_episode"] // protocol["execution"]["fixed_command_duration"],
        "success_radius_is_evaluator_only": not protocol["execution"]["success_radius_read_by_planner"],
        "native_panel_is_sealed": not protocol["native_evaluation_panel_accessed"],
        "rho_min_is_below_landing_sigma": float(domain["rho_min_m"]) < float(domain["landing_sigma_m"]),
        "behavioral_diagnostics_were_frozen_before_execution": set(
            protocol.get("reporting", {})
        ) == {
            "acquisition", "coverage", "posterior_health",
            "miss_diagnostic", "return",
        },
    }
    report = {
        "schema_version": 1,
        "method_revision": METHOD_REVISION,
        "claim_level": protocol["claim_level"],
        "declared_deviations": protocol["declared_deviations"],
        "oracle_inputs": [],
        "checks": checks,
        "rho_min_m": float(domain["rho_min_m"]),
        "landing_sigma_m": float(domain["landing_sigma_m"]),
        "passed": all(checks.values()),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / "preflight.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        raise RuntimeError(f"R30 hidden preflight failed: {checks}")
    return report


def parser():
    value = argparse.ArgumentParser()
    value.add_argument("command", choices=("audit", "freeze-panel", "evaluate"))
    value.add_argument("--preparation", type=Path, required=True)
    value.add_argument("--executor-freeze", type=Path, required=True)
    value.add_argument("--train-dataset", type=Path, required=True)
    value.add_argument("--validation-dataset", type=Path, required=True)
    value.add_argument("--panel", type=Path, required=True)
    value.add_argument("--output", type=Path, required=True)
    value.add_argument("--device", default="cuda")
    return value


def main():
    args = parser().parse_args()
    if args.command == "freeze-panel":
        freeze_panel(args)
    elif args.command == "audit":
        audit(args)
    else:
        audit(args)
        evaluate(args)


if __name__ == "__main__":
    main()
