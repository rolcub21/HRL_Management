#!/usr/bin/env python3
"""Freeze R30 observation scales from existing reward-free preparations."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from projects.tfsn_consequence_value_iteration.pointmaze.dataset import (
    load_current_aligned_dataset,
)
from projects.tfsn_consequence_value_iteration.shared.frozen_hub_method import (
    primitive_step_radius,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = HERE / "latent_resolution_r30_protocol.json"
DEFAULT_OUTPUT = (
    ROOT
    / "projects/tfsn_consequence_value_iteration/results"
    / "latent_resolution_r30/scales.json"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _step_values(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, np.float64)
    return np.linalg.norm(np.diff(value, axis=-2), axis=-1).reshape(-1)


def _summary(values: np.ndarray, sigma: float, sources: list[Path]) -> dict:
    values = np.asarray(values, np.float64).reshape(-1)
    primitive = np.zeros((1, len(values) + 1, 1), np.float64)
    primitive[0, 1:, 0] = np.cumsum(values)
    rho_min = primitive_step_radius(primitive)
    return {
        "primitive_adjacent_steps": int(len(values)),
        "primitive_step_displacement_median_m": float(np.median(values)),
        "primitive_step_displacement_q10_m": float(np.quantile(values, 0.1)),
        "primitive_step_displacement_q90_m": float(np.quantile(values, 0.9)),
        "primitive_step_zero_fraction": float(np.mean(values == 0.0)),
        "rho_min_m": float(rho_min),
        "landing_sigma_m": float(sigma),
        "rho_min_to_landing_sigma_ratio": float(rho_min / float(sigma)),
        "source_records": [
            {"path": str(path.resolve()), "sha256": sha256(path)}
            for path in sources
        ],
    }


def _shard_steps(paths: list[Path], key: str) -> np.ndarray:
    chunks = []
    for path in paths:
        with np.load(path, allow_pickle=False) as stored:
            chunks.append(_step_values(stored[key][..., :2]))
    if not chunks:
        raise FileNotFoundError("no primitive trajectory shards were found")
    return np.concatenate(chunks)


def pointmaze() -> dict:
    alignment = (
        ROOT / "projects/tfsn_consequence_value_iteration/results/pointmaze"
        / "current_planner_alignment_r2"
    )
    data = load_current_aligned_dataset(alignment)
    values = _step_values(data.primitives[..., :2])
    roadmap = (
        ROOT / "projects/tfsn_consequence_value_iteration/results/pointmaze"
        / "continuous_reference_roadmap_r11/roadmap.json"
    )
    meta = json.loads(roadmap.read_text())
    sources = [
        ROOT / "projects/tfsn_consequence_value_iteration/pointmaze/protocol.json",
        alignment / "summary_acquisition_full.json",
        alignment / "summary_return_full.json",
        roadmap,
    ]
    return {
        "preparation_revision": meta["method_revision"],
        "command_rows": int(data.rows),
        **_summary(values, float(meta["landing_sigma_m"]), sources),
    }


def gymnasium_antmaze() -> dict:
    root = (
        ROOT / "projects/tfsn_consequence_value_iteration/results/antmaze"
        / "e549_5m_preparation_r52"
    )
    shards = sorted((root / "collection").glob("*/*.npz"))
    values = _shard_steps(shards, "states")
    consequence = root / "consequence/summary.json"
    meta = json.loads(consequence.read_text())
    sources = [
        root / "collection/base_graph/manifest.json",
        root / "collection/alignment/manifest.json",
        consequence,
    ]
    return {
        "preparation_revision": meta["method_revision"],
        "command_rows": int(sum(
            np.load(path, allow_pickle=False)["states"].shape[0]
            for path in shards
        )),
        **_summary(values, float(meta["landing_sigma_m"]), sources),
    }


def ogbench_antmaze_large() -> dict:
    root = (
        ROOT / "projects/tfsn_consequence_value_iteration/results"
        / "ogbench_antmaze_large_r18/preparation_seed0_r23"
    )
    shards = sorted((root / "collection").glob("**/part_*.npz"))
    values = _shard_steps(shards, "states")
    consequence = root / "final/consequence/summary.json"
    meta = json.loads(consequence.read_text())
    sources = [
        root / "collection/bootstrap/manifest.json",
        root / "collection/alignment/acquisition/manifest.json",
        root / "collection/alignment/return/manifest.json",
        consequence,
    ]
    return {
        "preparation_revision": meta["method_revision"],
        "command_rows": int(sum(
            np.load(path, allow_pickle=False)["states"].shape[0]
            for path in shards
        )),
        **_summary(values, float(meta["landing_sigma_m"]), sources),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_text())
    reference = ROOT / protocol["method_reference"]
    checks = {
        "method_reference_hash_matches": (
            sha256(reference) == protocol["method_reference_sha256"]
        ),
        "rho_min_has_no_movement_filter": (
            protocol["rho_min"]["movement_filter"] is None
        ),
        "zero_estimate_has_no_fallback": (
            protocol["rho_min"]["zero_estimate_policy"]
            == "fail_without_fallback"
        ),
        "integration_count_is_dimension_derived": (
            protocol["hub_coverage"]["integration_point_count"]
            == "twice_executor_goal_dimension"
        ),
        "success_radius_is_not_a_planner_input": not protocol[
            "success_radius_read_by_planner"
        ],
        "native_ogbench_panel_is_sealed": not protocol[
            "native_ogbench_evaluation_panel_accessed"
        ],
    }
    if not all(checks.values()):
        raise RuntimeError(f"R30 protocol preflight failed: {checks}")
    report = {
        "schema_version": 1,
        "protocol": str(PROTOCOL.resolve()),
        "protocol_sha256": sha256(PROTOCOL),
        "method_reference": str(reference.resolve()),
        "method_reference_sha256": sha256(reference),
        "method_revision": protocol["method_revision"],
        "claim_level": protocol["claim_level"],
        "declared_deviations": protocol["declared_deviations"],
        "oracle_inputs": protocol["oracle_inputs"],
        "checks": checks,
        "domains": {
            "pointmaze": pointmaze(),
            "gymnasium_antmaze": gymnasium_antmaze(),
            "ogbench_antmaze_large": ogbench_antmaze_large(),
        },
        "task_reward_used": False,
        "benchmark_success_radius_used": False,
        "native_ogbench_evaluation_panel_accessed": False,
        "passed": True,
    }
    if args.output.is_file():
        saved = json.loads(args.output.read_text())
        if saved != report:
            raise RuntimeError("frozen R30 scale report changed")
    else:
        atomic_json(args.output, report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
