#!/usr/bin/env python3
"""Short hidden-goal regression of the frozen R40 transition semantics."""

from __future__ import annotations

import argparse
import json
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np

if "gymnasium_robotics" not in sys.modules:
    sys.modules["gymnasium_robotics"] = types.ModuleType("gymnasium_robotics")

from projects.tfsn_consequence_value_iteration.antmaze import r67_e549_hub_routed_exploration as r67
from projects.tfsn_consequence_value_iteration.antmaze import r72_hub_route_correction as r72
from projects.tfsn_consequence_value_iteration.antmaze import r74_reach_scale_route_correction as r74
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import stochastic_landing_router_r39 as r39
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import stochastic_landing_router_r40 as r40
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.hidden_goal_development_r30 import evaluate as r30
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_alignment import reach_covariance
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_bootstrap import atomic_json
from projects.tfsn_consequence_value_iteration.shared.frozen_hub_method import alias_hub_candidates


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = HERE / "HIDDEN_R40_DEVELOPMENT_PROTOCOL_R43.json"
METHOD_REVISION = "tfsn_ogbench_antmaze_large_r40_hidden_goal_regression_r43"


def sha256(path: Path) -> str:
    return r40.r39.sha256(Path(path))


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def contract() -> dict:
    value = json.loads(PROTOCOL.read_text())
    expected = {
        "protocol_id": METHOD_REVISION,
        "method_revision": METHOD_REVISION,
        "oracle_inputs": [],
        "native_evaluation_panel_accessed_by_r43": False,
        "sealed_hidden_goal_panel_accessed_by_r43": False,
        "confirmation_panel_accessed": False,
    }
    for key, item in expected.items():
        if value.get(key) != item:
            raise RuntimeError(f"R43 protocol has another {key}")
    if sha256(resolve(value["method_reference"])) != value["method_reference_sha256"]:
        raise RuntimeError("R43 method reference changed")
    if sha256(resolve(value["latent_method_reference"])) != value["latent_method_reference_sha256"]:
        raise RuntimeError("R43 latent method reference changed")
    for name, pinned in value["pinned_inputs"].items():
        if sha256(resolve(pinned["path"])) != pinned["sha256"]:
            raise RuntimeError(f"R43 pinned input changed: {name}")
    execution = value["execution"]
    if int(execution["commands_per_episode"]) != (
        int(execution["primitive_steps_per_episode"])
        // int(execution["fixed_command_duration"])
    ):
        raise RuntimeError("R43 horizon is not T/tau")
    return value


class R40ReachScaleHubScorer(r72.HubRouteAttemptObserver):
    """R40 stochastic hub reach plus the frozen R74 route posterior."""

    def __init__(self, planner, hub_nodes, covariance, sigma, device):
        super().__init__()
        self.planner = planner
        self.hub_nodes = np.asarray(hub_nodes, np.int32)
        self.inverse_covariance = np.linalg.inv(
            np.asarray(covariance, np.float64).reshape(2, 2)
        )
        self.reachability = r39.StochasticHubReachability(
            planner.stochastic_solver,
            planner.graph.nodes[:, :2],
            float(sigma),
        )
        self.coverage_chunk = int(
            r72.r68.PROTOCOL_VALUE["hub_scoring_chunk_computational_only"]
        )
        self.device = str(device)

    def __call__(
        self, posterior, hub_xy, _offline_reachability, graph, state,
        remaining, _online_states,
    ):
        started = time.perf_counter()
        hubs = np.asarray(hub_xy, np.float64).reshape(-1, 2)
        if len(hubs) != len(self.hub_nodes):
            raise ValueError("R43 hub bank changed")
        coverage = r30._coverage(
            posterior, hubs, self.device, self.coverage_chunk
        )
        current_node = int(graph.project(np.asarray(state)[None])[0][0])
        route_support, route_arrivals = r74.route_mass_from_records(
            self.route_records,
            np.asarray(state, np.float64)[:2],
            hubs,
            int(remaining),
            self.inverse_covariance,
        )

        base_reach = np.zeros(len(hubs), np.float64)
        corrected_reach = np.zeros(len(hubs), np.float64)
        score = np.zeros(len(hubs), np.float64)
        order = np.argsort(-coverage, kind="stable")
        selected = int(order[0])
        best_score = -1.0
        evaluated = []
        solve_started = time.perf_counter()
        for index in order:
            if best_score >= float(coverage[index]):
                break
            base = float(self.reachability.solve(
                self.hub_nodes[index:index + 1],
                int(remaining),
                current_node,
            )[0])
            corrected = float(r72.correct_hub_route_probability(
                np.asarray([base]),
                np.asarray([route_support[index]]),
                np.asarray([route_arrivals[index]]),
            )[0])
            candidate_score = float(coverage[index]) * corrected
            base_reach[index] = base
            corrected_reach[index] = corrected
            score[index] = candidate_score
            evaluated.append(int(index))
            if candidate_score > best_score:
                best_score = candidate_score
                selected = int(index)
        solve_seconds = time.perf_counter() - solve_started
        empirical = (
            float(route_arrivals[selected] / route_support[selected])
            if route_support[selected] > 0.0 else None
        )
        self.planner.hub_selection_extra = {
            "hub_base_reachability_same_hub": float(base_reach[selected]),
            "hub_route_corrected_reachability_same_hub": float(corrected_reach[selected]),
            "hub_route_evidence_support_same_hub": float(route_support[selected]),
            "hub_route_evidence_arrival_mass_same_hub": float(route_arrivals[selected]),
            "hub_route_empirical_arrival_same_hub": empirical,
            "hub_route_prior_weight": 1.0,
            "hub_route_observations_used": int(len(self.route_outcomes)),
            "route_source_scale": "R23_empirical_reach_covariance",
            "route_hub_scale": "R23_empirical_reach_covariance",
            "route_similarity_cutoff": None,
            "hub_reachability_backup": "R40_probability_of_first_arrival_under_full_landing_distribution",
            "inverted_and_unsupported_landing_value": 0.0,
            "corrected_hubs_evaluated": int(len(evaluated)),
            "corrected_hub_candidates_total": int(len(hubs)),
            "branch_and_bound_rule": "stop_only_when_next_coverage_upper_bound_le_best_exact_score",
            "hub_evaluation_cutoff": None,
            "hub_shortlist": None,
            "score_vector_semantics": "evaluated_exact_R40_stochastic_and_R74_route_corrected_scores_else_zero_lower_bound_global_argmax_exact",
            "corrected_reachability_solve_seconds": float(solve_seconds),
            "reachability_computational_backend": "exact_R40_sequential_target_fields_with_coverage_upper_bound",
            "coverage_computational_chunk": int(self.coverage_chunk),
            "computational_device": self.device,
        }
        return (
            selected, coverage, corrected_reach, score, current_node,
            time.perf_counter() - started,
        )


class R40ReachabilityView:
    """Compatibility view; R43's scorer computes selected columns itself."""

    def __init__(self, scorer):
        self.scorer = scorer

    def __getitem__(self, key):
        hub, remaining, current = key
        return self.scorer.reachability.solve(
            self.scorer.hub_nodes[int(hub):int(hub) + 1],
            int(remaining),
            int(current),
        )[0]


def load_panel(args) -> dict:
    protocol = contract()
    pinned = resolve(protocol["pinned_inputs"]["R30_development_panel"]["path"])
    if Path(args.panel).resolve() != pinned.resolve():
        raise RuntimeError("R43 must reuse the pinned R30 development panel")
    panel = json.loads(pinned.read_text())
    if len(panel.get("tasks", [])) != int(protocol["panel"]["tasks"]):
        raise RuntimeError("R43 panel task count changed")
    return panel


def _install_r30_contract(protocol: dict) -> None:
    r30.PROTOCOL = PROTOCOL
    r30.METHOD_REVISION = METHOD_REVISION
    r30.freeze_panel = load_panel
    r30.runtime = runtime
    r67.METHOD_REVISION = METHOD_REVISION
    r67.REFERENCE = resolve(protocol["method_reference"])
    r67.PROTOCOL = PROTOCOL
    r67.PROTOCOL_VALUE = protocol


def runtime(args, _protocol):
    protocol = contract()
    r40_protocol = r40.load_protocol(args.r40_protocol)
    runtime_args = SimpleNamespace(**vars(args))
    runtime_args.protocol = Path(args.r40_protocol)
    planner, executor, raw_env, summary = r40.load_runtime(runtime_args, r40_protocol)
    graph = planner.graph
    representative, _inverse, _origin = alias_hub_candidates(
        graph.nodes[:, :2], float(summary["landing_sigma_m"])
    )
    hub_nodes = np.asarray(representative, np.int32)
    hub_xy = graph.nodes[hub_nodes, :2].astype(np.float64)
    covariance = reach_covariance(graph, float(summary["landing_sigma_m"]))
    scorer = R40ReachScaleHubScorer(
        planner, hub_nodes, covariance, float(summary["landing_sigma_m"]), args.device
    )
    planner.hub_score_override = scorer
    planner.hub_attempt_observer = scorer
    planner.method_revision = METHOD_REVISION
    planner.planner_name = "R40_stochastic_hidden_goal_with_R74_route_correction"
    _install_r30_contract(protocol)
    return (
        planner, executor, raw_env, graph, hub_nodes, hub_xy,
        R40ReachabilityView(scorer), summary,
    )


def audit(args) -> dict:
    protocol = contract()
    r40_protocol = r40.load_protocol(args.r40_protocol)
    adoption = json.loads(Path(args.adoption).read_text())
    panel = load_panel(args)
    checks = {
        "R40_protocol_is_frozen": r40_protocol["method_revision"] == r40.METHOD_REVISION,
        "R40_adoption_passed": adoption.get("passed") is True,
        "R40_adoption_revision_matches": adoption.get("method_revision") == r40.METHOD_REVISION,
        "five_self_drawn_development_tasks": len(panel["tasks"]) == 5,
        "short_regression_is_five_episodes": int(protocol["panel"]["episodes_per_task"]) == 5,
        "same_stochastic_backup_declared_for_all_routes": set(r40_protocol["same_backup_scope"]) == {"supplied_goal", "return", "hub_reachability"},
        "exact_hub_argmax_has_no_shortlist": protocol["method_semantics"]["hub_shortlist"] is None,
        "exact_hub_argmax_has_no_score_cutoff": protocol["method_semantics"]["hub_score_cutoff"] is None,
        "native_task_rows_not_loaded": not protocol["panel"]["native_ogbench_task_rows_loaded"],
        "sealed_hidden_panel_not_loaded": not protocol["panel"]["sealed_hidden_goal_panel_loaded"],
        "success_radius_is_evaluator_only": not protocol["execution"]["success_radius_read_by_planner"],
        "task_reward_absent": not protocol["execution"]["task_reward_used"],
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
    Path(args.output).mkdir(parents=True, exist_ok=True)
    atomic_json(Path(args.output) / "preflight.json", payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["passed"]:
        raise RuntimeError(f"R43 preflight failed: {checks}")
    return payload


def evaluate(args):
    protocol = contract()
    audit(args)
    _install_r30_contract(protocol)
    result = r30.evaluate(args)
    result.update({
        "base_router_revision": r40.METHOD_REVISION,
        "hub_reachability_backup": protocol["method_semantics"]["hub_reachability_backup"],
        "hub_route_correction": protocol["method_semantics"]["hub_route_correction"],
        "sealed_hidden_goal_panel_loaded": False,
        "native_task_rows_loaded": False,
    })
    atomic_json(Path(args.output) / "summary.json", result)
    return result


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser()
    value.add_argument("command", choices=("audit", "evaluate"))
    value.add_argument("--r40-protocol", type=Path, required=True)
    value.add_argument("--preparation", type=Path, required=True)
    value.add_argument("--preparation-protocol", type=Path, required=True)
    value.add_argument("--preparation-seed", type=int, default=0)
    value.add_argument("--executor-freeze", type=Path, required=True)
    value.add_argument("--train-dataset", type=Path, required=True)
    value.add_argument("--validation-dataset", type=Path, required=True)
    value.add_argument("--adoption", type=Path, required=True)
    value.add_argument("--panel", type=Path, required=True)
    value.add_argument("--output", type=Path, required=True)
    value.add_argument("--device", default="cuda")
    return value


def main():
    args = parser().parse_args()
    audit(args) if args.command == "audit" else evaluate(args)


if __name__ == "__main__":
    main()
