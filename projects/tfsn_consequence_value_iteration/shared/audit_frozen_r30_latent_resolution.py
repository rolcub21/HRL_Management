#!/usr/bin/env python3
"""Audit the frozen R30 revision against the completed OGBench seed-0 artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from projects.tfsn_consequence_value_iteration.shared.frozen_hub_method import (
    alias_hub_candidates,
    isotropic_landing_cubature,
    primitive_step_radius,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FREEZE = ROOT / "projects/tfsn_consequence_value_iteration/FROZEN_R30_LATENT_RESOLUTION_FREEZE.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def primitive_rho(preparation: Path) -> tuple[float, int]:
    shards = sorted((preparation / "collection").glob("**/part_*.npz"))
    if not shards:
        raise FileNotFoundError("OGBench preparation has no collection shards")
    displacement = []
    for path in shards:
        with np.load(path, allow_pickle=False) as stored:
            states = np.asarray(stored["states"], np.float64)
        displacement.append(np.linalg.norm(
            np.diff(states[..., :2], axis=-2), axis=-1
        ).reshape(-1))
    values = np.concatenate(displacement)
    trajectory = np.zeros((1, len(values) + 1, 1), np.float64)
    trajectory[0, 1:, 0] = np.cumsum(values)
    return float(primitive_step_radius(trajectory)), int(len(values))


def audit(args: argparse.Namespace) -> dict:
    freeze = json.loads(args.freeze.read_text())
    reference = resolve(freeze["method_reference"])
    base = resolve(freeze["base_method_reference"])
    addendum = resolve(freeze["development_addendum"])
    evidence = freeze["ogbench_seed0_development_evidence"]
    preparation = resolve(evidence["preparation"])
    scale_path = resolve(evidence["scale_report"])
    summary_path = resolve(evidence["hidden_goal_summary"])
    scales = json.loads(scale_path.read_text())
    summary = json.loads(summary_path.read_text())
    domain = scales["domains"]["ogbench_antmaze_large"]
    consequence_path = preparation / "final/consequence/summary.json"
    graph_path = preparation / "final/runtime/recorded_transition_graph.npz"
    consequence = json.loads(consequence_path.read_text())
    with np.load(graph_path, allow_pickle=False) as stored:
        nodes = np.asarray(stored["nodes"], np.float64)
    sigma = float(consequence["landing_sigma_m"])
    hubs, _inverse, _origin = alias_hub_candidates(nodes[:, :2], sigma)
    offsets, weights = isotropic_landing_cubature(2, sigma)
    measured_rho, primitive_rows = primitive_rho(preparation)
    checks = {
        "frozen_method_reference_hash_matches": (
            sha256(reference) == freeze["method_reference_sha256"]
        ),
        "base_reference_hash_matches": (
            sha256(base) == freeze["base_method_reference_sha256"]
        ),
        "development_addendum_hash_matches": (
            sha256(addendum) == freeze["development_addendum_sha256"]
        ),
        "scale_report_hash_matches": (
            sha256(scale_path) == evidence["scale_report_sha256"]
        ),
        "development_summary_hash_matches": (
            sha256(summary_path) == evidence["hidden_goal_summary_sha256"]
        ),
        "rho_min_recomputes_from_all_primitive_steps": (
            primitive_rows == int(domain["primitive_adjacent_steps"])
            and measured_rho == float(domain["rho_min_m"])
        ),
        "rho_min_is_distinct_from_landing_sigma": measured_rho < sigma,
        "hub_bank_remains_one_per_occupied_sigma_cell": (
            len(hubs) > 0 and len(np.unique(hubs)) == len(hubs)
        ),
        "landing_cubature_is_dimension_derived": (
            offsets.shape == (4, 2)
            and np.isclose(weights.sum(), 1.0)
            and np.allclose((weights[:, None] * offsets).sum(axis=0), 0.0)
            and np.allclose(
                np.einsum("n,ni,nj->ij", weights, offsets, offsets),
                sigma**2 * np.eye(2),
            )
        ),
        "ogbench_development_matches_freeze": (
            int(summary["tasks"]) == int(evidence["tasks"])
            and int(summary["acquired_tasks"]) == int(evidence["acquired_tasks"])
            and float(summary["acquisition_at_5"])
            == float(evidence["acquisition_at_5"])
            and int(summary["posterior_collapse_count"])
            == int(evidence["posterior_collapse_count"])
        ),
        "development_is_not_mislabeled_as_confirmation": (
            evidence["evidence_status"]
            == "consumed_development_not_confirmation"
        ),
        "native_panel_was_unopened_at_freeze": not freeze[
            "prospective_work"
        ]["native_panel_accessed_at_freeze"],
        "no_environment_specific_policy_rules": not freeze[
            "environment_specific_policy_rules"
        ],
        "success_radius_is_not_a_planner_input": not freeze[
            "benchmark_success_radius_read_by_planner"
        ],
    }
    report = {
        "schema_version": 1,
        "freeze": str(args.freeze.resolve()),
        "freeze_sha256": sha256(args.freeze),
        "method_reference": str(reference.resolve()),
        "method_reference_sha256": sha256(reference),
        "method_revision": freeze["method_revision"],
        "claim_level": freeze["claim_level"],
        "declared_deviations": freeze["declared_deviations"],
        "oracle_inputs": freeze["oracle_inputs"],
        "preparation": str(preparation.resolve()),
        "preparation_artifacts": {
            "consequence_summary": str(consequence_path.resolve()),
            "consequence_summary_sha256": sha256(consequence_path),
            "recorded_graph": str(graph_path.resolve()),
            "recorded_graph_sha256": sha256(graph_path),
        },
        "landing_sigma_m": sigma,
        "rho_min_m": measured_rho,
        "primitive_adjacent_steps": primitive_rows,
        "hubs": int(len(hubs)),
        "landing_cubature_points": int(len(offsets)),
        "checks": checks,
        "native_evaluation_panel_accessed": False,
        "task_reward_used": False,
        "passed": all(checks.values()),
    }
    atomic_json(args.output, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        raise RuntimeError(f"frozen R30 OGBench audit failed: {checks}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", type=Path, default=FREEZE)
    parser.add_argument("--output", type=Path, required=True)
    audit(parser.parse_args())


if __name__ == "__main__":
    main()
