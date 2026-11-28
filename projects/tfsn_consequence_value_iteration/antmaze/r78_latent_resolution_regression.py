#!/usr/bin/env python3
"""Nine-goal Gymnasium AntMaze regression for cross-domain R30."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np

from projects.tfsn_consequence_value_iteration.antmaze import (
    r48_rule_free_r39 as r48,
)
from projects.tfsn_consequence_value_iteration.antmaze import (
    r65_r52_area_weighted_hubs as r65,
)
from projects.tfsn_consequence_value_iteration.antmaze import (
    r67_e549_hub_routed_exploration as r67,
)
from projects.tfsn_consequence_value_iteration.antmaze import (
    r72_hub_route_correction as r72,
)
from projects.tfsn_consequence_value_iteration.antmaze import (
    r74_reach_scale_route_correction as r74,
)
from projects.tfsn_consequence_value_iteration.antmaze import (
    r75_r74_twenty_episode as r75,
)
from projects.tfsn_consequence_value_iteration.shared.frozen_hub_method import (
    isotropic_landing_cubature,
    latent_hub_coverage_torch,
)
from projects.tfsn_consequence_value_iteration.shared.latent_detection import (
    LatentRadiusPosterior,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REFERENCE = (
    ROOT / "projects/tfsn_consequence_value_iteration"
    / "R30_LATENT_RESOLUTION_METHOD_SPECIFICATION.md"
)
PROTOCOL = (
    ROOT / "projects/tfsn_consequence_value_iteration/shared"
    / "latent_resolution_r30_protocol.json"
)
SCALES = (
    ROOT / "projects/tfsn_consequence_value_iteration/results"
    / "latent_resolution_r30/scales.json"
)
METHOD_REVISION = "antmaze_e549_5m_latent_resolution_regression_r78"
EPISODES = 20
HORIZON = r75.HORIZON
DEFAULT_OUTPUT = (
    ROOT / "projects/tfsn_consequence_value_iteration/results/antmaze"
    / "e549_5m_latent_resolution_regression_r78/original9"
)


def _contract():
    protocol = json.loads(PROTOCOL.read_text())
    scales = json.loads(SCALES.read_text())
    if scales.get("protocol_sha256") != r48.sha256(PROTOCOL):
        raise RuntimeError("R78 scale report has another R30 protocol")
    domain = scales["domains"]["gymnasium_antmaze"]
    if domain["preparation_revision"] != r74.r52.METHOD_REVISION:
        raise RuntimeError("R78 scale has another AntMaze preparation")
    return protocol, scales, domain


def _area_posterior(nodes, sigma):
    protocol, scales, domain = _contract()
    support = np.unique(np.asarray(nodes)[:, :2].astype(np.float64), axis=0)
    weights, _occupied, _origin = r65.area_weights(support, float(sigma))
    posterior = LatentRadiusPosterior(
        support, rho_min=float(domain["rho_min_m"])
    )
    posterior._prior_per_goal = weights.copy()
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


def _configure():
    r75.configure_implementation()
    r67._area_posterior = _area_posterior
    r72.latent_hub_coverage_torch = _coverage
    r67.REFERENCE = REFERENCE
    r67.PROTOCOL = PROTOCOL
    r67.METHOD_REVISION = METHOD_REVISION


def audit(args):
    protocol, scales, domain = _contract()
    with contextlib.redirect_stdout(io.StringIO()):
        base = r74.command_audit(args)
    _configure()
    report = {
        "schema_version": 1,
        "method_reference": str(REFERENCE.resolve()),
        "method_reference_sha256": r48.sha256(REFERENCE),
        "method_revision": METHOD_REVISION,
        "base_method_revision": r74.METHOD_REVISION,
        "claim_level": protocol["claim_level"],
        "declared_deviations": protocol["declared_deviations"],
        "oracle_inputs": protocol["oracle_inputs"],
        "protocol": str(PROTOCOL.resolve()),
        "protocol_sha256": r48.sha256(PROTOCOL),
        "scale_report": str(SCALES.resolve()),
        "scale_report_sha256": r48.sha256(SCALES),
        "rho_min_m": float(domain["rho_min_m"]),
        "landing_sigma_m": float(domain["landing_sigma_m"]),
        "hub_grid_scale": "landing_sigma",
        "hub_coverage": protocol["hub_coverage"],
        "episodes": EPISODES,
        "commands_per_episode": HORIZON,
        "base_R74_artifacts_ready": bool(base["ready_for_evaluation"]),
        "hidden_goal_visible_to_planner_executor_or_models": False,
        "success_radius_read_by_planner": False,
        "task_gradient_updates": 0,
        "confirmation_panel_accessed": False,
        "passed": bool(base["ready_for_evaluation"]),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    r48.dump(args.output / "audit.json", report)
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise RuntimeError("R78 preflight failed")
    return report


def evaluate(args):
    audit(args)
    _configure()
    planner, executor, env, hub_nodes, hub_xy, nodes, reachability = (
        r75._load_runtime(args)
    )
    planner.method_revision = METHOD_REVISION
    planner.planner_name = "R74_with_R30_latent_resolution"
    r67.METHOD_REVISION = METHOD_REVISION
    rows = []
    try:
        for task_id in range(9):
            row = r67._evaluate_task(
                args,
                planner,
                executor,
                env,
                task_id,
                args.output,
                hub_nodes,
                hub_xy,
                reachability,
                nodes,
                float(r48.SIGMA),
            )
            log_path = args.output / f"task_{task_id:03d}.jsonl"
            row = r72.r68._normalize_task_record(row, log_path, hub_nodes)
            row["closest_goal_distance_m"] = r72.r69._closest_goal_distance(
                log_path, row["goal"]
            )
            r48.dump(log_path.with_suffix(".json"), row)
            rows.append(row)
    finally:
        env.close()
    contacts = [row["first_contact_episode"] for row in rows]
    returns = [
        success
        for row in rows
        if row["first_contact_episode"] is not None
        for success in row["successes"][row["first_contact_episode"] + 1 :]
    ]
    figures = r72._plot(args.output, rows)
    attempts = sum(row["hub_route_attempts"] for row in rows)
    arrivals = sum(row["hub_route_arrivals"] for row in rows)
    result = {
        "schema_version": 1,
        "method_reference": str(REFERENCE.resolve()),
        "method_reference_sha256": r48.sha256(REFERENCE),
        "method_revision": METHOD_REVISION,
        "claim_level": _contract()[0]["claim_level"],
        "declared_deviations": [],
        "oracle_inputs": [],
        "tasks": 9,
        "task_ids": list(range(9)),
        "episodes_per_task": EPISODES,
        "commands_per_episode": HORIZON,
        "acquired_tasks": int(sum(x is not None for x in contacts)),
        "acquisition_at_1": float(np.mean([x == 0 for x in contacts])),
        "acquisition_at_5": float(np.mean([
            x is not None and x < 5 for x in contacts
        ])),
        "acquisition_at_10": float(np.mean([
            x is not None and x < 10 for x in contacts
        ])),
        "acquisition_at_20": float(np.mean([
            x is not None and x < 20 for x in contacts
        ])),
        "pooled_conditional_return": (
            float(np.mean(returns)) if returns else None
        ),
        "mean_e2e": float(np.mean([
            success for row in rows for success in row["successes"]
        ])),
        "rho_min_m": float(_contract()[2]["rho_min_m"]),
        "landing_sigma_m": float(_contract()[2]["landing_sigma_m"]),
        "hub_route_attempts": int(attempts),
        "hub_route_arrivals": int(arrivals),
        "hub_route_failures": int(attempts - arrivals),
        "hub_route_arrival_rate": (
            float(arrivals / attempts) if attempts else None
        ),
        "figures": figures,
        "rows": rows,
        "hidden_goal_visible_to_planner_executor_or_models": False,
        "success_radius_read_by_planner": False,
        "task_gradient_updates": 0,
        "confirmation_panel_accessed": False,
    }
    r48.dump(args.output / "summary.json", result)
    print(json.dumps({
        key: result[key] for key in (
            "tasks", "episodes_per_task", "commands_per_episode",
            "acquired_tasks", "acquisition_at_1", "acquisition_at_5",
            "acquisition_at_10", "acquisition_at_20",
            "pooled_conditional_return", "mean_e2e", "rho_min_m",
            "landing_sigma_m", "hub_route_arrival_rate", "figures",
        )
    }, indent=2))
    return result


def parser():
    value = r75.parser()
    value.set_defaults(output=DEFAULT_OUTPUT, episodes=EPISODES)
    return value


def main():
    args = parser().parse_args()
    if args.command == "audit":
        audit(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
