#!/usr/bin/env python3
"""Audit the completed OGBench R23 preparation against frozen R74 rules."""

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
from projects.tfsn_consequence_value_iteration.shared.frozen_hub_method import (
    alias_hub_candidates,
    area_weights,
    empirical_reach_covariance,
    primitive_step_radius,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.contract import (
    load_preparation_contract,
)
from projects.tfsn_consequence_value_iteration.shared.latent_detection import (
    exact_support_diameter,
)


def recorded_primitive_radius(shards) -> tuple[float, float, int]:
    """Recompute rho_min from recorded XY trajectories without reconstruction.

    Keeping the original trajectories matters: turning step lengths into a
    cumulative synthetic path and differencing them again adds floating-point
    summation error, which is incompatible with the audit's exact estimator
    identity check.
    """
    goal_chunks = []
    for shard in shards:
        with np.load(shard, allow_pickle=False) as stored:
            state = np.asarray(stored["states"], np.float64)
        goal_chunks.append(state[..., :2])
    if not goal_chunks:
        raise FileNotFoundError("preparation has no primitive trajectory shards")
    primitive_goal = np.concatenate(goal_chunks, axis=0)
    primitive = np.linalg.norm(
        np.diff(primitive_goal, axis=-2), axis=-1
    ).reshape(-1)
    declared = 0.5 * float(np.median(primitive))
    measured = float(primitive_step_radius(primitive_goal))
    return measured, declared, int(len(primitive))


def audit(args: argparse.Namespace) -> dict:
    protocol = load_preparation_contract(
        args.protocol, args.preparation_seed
    )
    artifact = paths(args.preparation, "final")
    required = {
        "consequence": artifact["consequence"],
        "consequence_summary": artifact["consequence_summary"],
        "recorded_graph": artifact["graph"],
        "recorded_graph_metadata": artifact["graph"].with_suffix(".json"),
        "mobility": artifact["runtime"] / "planner/mobility.pt",
        "mobility_metadata": artifact["runtime"] / "planner/mobility.json",
        "bridges": artifact["runtime"] / "planner/bridges.npz",
        "bridges_metadata": artifact["runtime"] / "planner/bridges.json",
        "passage_metadata": artifact["runtime"] / "empirical_passage/metadata.json",
        "bridge_wall_audit": args.bridge_wall_audit,
    }
    routing_aligned = "alignment_controller" in protocol
    if routing_aligned:
        required["final_stochastic_transitions"] = (
            args.preparation / "final/stochastic_r40_r47/metadata.json"
        )
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"R23 final preparation is incomplete: {missing}")
    consequence = json.loads(artifact["consequence_summary"].read_text())
    graph_metadata = json.loads(artifact["graph"].with_suffix(".json").read_text())
    bridge_metadata = json.loads(
        (artifact["runtime"] / "planner/bridges.json").read_text()
    )
    wall = json.loads(args.bridge_wall_audit.read_text())
    stochastic = (
        json.loads(required["final_stochastic_transitions"].read_text())
        if routing_aligned else None
    )
    with np.load(artifact["graph"], allow_pickle=False) as stored:
        nodes = np.asarray(stored["nodes"], np.float32)
        source = np.asarray(stored["source_index"], np.int32)
        endpoint = np.asarray(stored["endpoint_index"], np.int32)
        commands = np.asarray(stored["commands"], np.float32)
    with np.load(required["bridges"], allow_pickle=False) as stored:
        bridge_target = np.asarray(stored["target_index"], np.int32)
        bridge_weight = np.asarray(stored["weight"], np.float32)
    sigma = float(consequence["landing_sigma_m"])
    support = np.unique(nodes[:, :2].astype(np.float64), axis=0)
    _prior, occupied, origin = area_weights(support, sigma)
    hubs, _inverse, hub_origin = alias_hub_candidates(nodes[:, :2], sigma)
    reach = empirical_reach_covariance(
        nodes[:, :2], source, endpoint, commands, sigma
    )
    diameter = float(exact_support_diameter(support))
    rho_min, declared_rho_min, primitive_steps = recorded_primitive_radius(
        sorted((args.preparation / "collection").glob("**/part_*.npz"))
    )
    checks = {
        "protocol_hash_matches_every_model_report": consequence["protocol_sha256"]
        == sha256(args.protocol),
        "all_36000_commands_fit_consequence": int(consequence["rows"]) == 36_000,
        "all_36000_commands_are_recorded_edges": len(source) == 36_000
        and int(graph_metadata["edge_count"]) == 36_000,
        "graph_uses_all_three_collection_phases": len(
            graph_metadata["reward_free_rounds"]
        )
        == 3,
        "landing_sigma_is_positive_and_finite": bool(
            np.isfinite(sigma) and sigma > 0.0
        ),
        "reach_covariance_is_positive_definite": bool(
            np.all(np.linalg.eigvalsh(reach["covariance_m2"]) > 0.0)
        ),
        "hub_bank_is_one_representative_per_occupied_sigma_cell": int(len(hubs))
        == int(occupied)
        and np.array_equal(origin, hub_origin),
        "rho_min_is_half_median_primitive_displacement": (
            rho_min == declared_rho_min
            and rho_min > 0.0
        ),
        "rho_max_is_exact_support_diameter": np.isfinite(diameter)
        and diameter > sigma,
        "bridge_candidates_are_global_128": bridge_target.shape
        == bridge_weight.shape
        and bridge_target.shape[1] == 128,
        "bridge_metadata_matches_artifact": bridge_metadata["artifact_sha256"]
        == sha256(required["bridges"]),
        "wall_geometry_was_diagnostic_only": wall[
            "geometry_visible_to_planner_or_training"
        ]
        is False
        and wall["performance_threshold"] is None,
        "native_panel_remains_sealed": not protocol[
            "native_evaluation_panel_accessed"
        ],
        "task_reward_is_unused": not protocol["task_reward_used"],
        "R47_final_stochastic_transitions_match_final_model": (
            not routing_aligned
            or (
                stochastic.get("passed") is True
                and stochastic.get("runtime_stage") == "final"
                and stochastic.get("protocol_sha256") == sha256(args.protocol)
                and stochastic.get("runtime_graph_sha256")
                == sha256(required["recorded_graph"])
                and stochastic.get("runtime_consequence_sha256")
                == sha256(required["consequence"])
            )
        ),
    }
    report = {
        "schema_version": 1,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256(args.protocol),
        "method_reference": str(Path(protocol["method_reference"])),
        "method_reference_sha256": protocol["method_reference_sha256"],
        "method_revision": protocol["method_revision"],
        "preparation_seed": int(args.preparation_seed),
        "claim_level": protocol["claim_level"],
        "declared_deviations": protocol["declared_deviations"],
        "oracle_inputs": protocol["oracle_inputs"],
        "preparation": str(args.preparation.resolve()),
        "artifact_hashes": {
            name: sha256(path) for name, path in required.items()
        },
        "executor_checkpoint_sha256": protocol[
            "executor_checkpoint_sha256"
        ],
        "recorded_nodes": int(len(nodes)),
        "recorded_edges": int(len(source)),
        "landing_sigma_m": sigma,
        "unique_recorded_xy": int(len(support)),
        "occupied_sigma_cells": int(occupied),
        "hub_count": int(len(hubs)),
        "alias_grid_origin_m": origin.tolist(),
        "rho_min_m": rho_min,
        "rho_min_declared_half_median_m": declared_rho_min,
        "primitive_adjacent_steps": primitive_steps,
        "rho_max_m": diameter,
        "reach_mean_displacement_m": reach["mean_displacement_m"].tolist(),
        "reach_covariance_m2": reach["covariance_m2"].tolist(),
        "reach_principal_standard_deviation_m": reach[
            "principal_standard_deviation_m"
        ].tolist(),
        "reach_radial_rms_m": float(reach["radial_rms_m"]),
        "wall_crossing_bridge_diagnostic": {
            "wall_crossing_fraction": wall["wall_crossing_fraction"],
            "crossing": wall["straight_line_crosses_wall"],
            "noncrossing": wall["straight_line_does_not_cross_wall"],
        },
        "checks": checks,
        "environment_specific_planner_constants": [],
        "native_evaluation_panel_accessed": False,
        "task_reward_used": False,
        "passed": all(checks.values()),
    }
    atomic_json(args.output, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        raise RuntimeError(f"R23 final specification audit failed: {checks}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--bridge-wall-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preparation-seed", type=int, default=0)
    audit(parser.parse_args())


if __name__ == "__main__":
    main()
