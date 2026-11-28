"""Descriptive 24-goal PointMaze regression for the R30 revision."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .core import atomic_json, sha256
from .latent_resolution_r30 import (
    METHOD_REVISION,
    SCALE_REPORT,
    SHARED_PROTOCOL,
    contract,
)


def _acquisition(summary: dict, name: str) -> int:
    return int(sum(
        float(row[name]) > 0.0 for row in summary.get("task_metrics", [])
    ))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--original9", type=Path, required=True)
    parser.add_argument("--disjoint15", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol, _scales, domain = contract()
    panels = []
    for name, path, count in (
        ("original9", args.original9, 9),
        ("disjoint15", args.disjoint15, 15),
    ):
        value = json.loads(path.read_text())
        if value.get("method_revision") != METHOD_REVISION:
            raise RuntimeError(f"{name} has another method revision")
        if int(value.get("tasks", -1)) != count:
            raise RuntimeError(f"{name} has another task count")
        if value.get("confirmation_panel_accessed") is not False:
            raise RuntimeError(f"{name} accessed confirmation evidence")
        panels.append({
            "panel": name,
            "tasks": count,
            "episodes_per_task": int(value["episodes_per_task"]),
            "acquired_by_episode_1": _acquisition(value, "acquisition_at_1"),
            "acquired_by_episode_2": _acquisition(value, "acquisition_at_2"),
            "acquired_by_episode_5": _acquisition(value, "acquisition_at_5"),
            "acquired_by_final_episode": _acquisition(
                value, "acquisition_at_horizon"
            ),
            "mean_e2e": value["metrics"]["mean_e2e"],
            "conditional_return": value["metrics"]["conditional_return"],
            "summary": str(path.resolve()),
            "summary_sha256": sha256(path),
        })
    report = {
        "schema_version": 1,
        "method_reference": protocol["method_reference"],
        "method_reference_sha256": protocol["method_reference_sha256"],
        "method_revision": METHOD_REVISION,
        "claim_level": protocol["claim_level"],
        "declared_deviations": protocol["declared_deviations"],
        "oracle_inputs": protocol["oracle_inputs"],
        "protocol": str(SHARED_PROTOCOL.resolve()),
        "protocol_sha256": sha256(SHARED_PROTOCOL),
        "scale_report": str(SCALE_REPORT.resolve()),
        "scale_report_sha256": sha256(SCALE_REPORT),
        "rho_min_m": float(domain["rho_min_m"]),
        "landing_sigma_m": float(domain["landing_sigma_m"]),
        "panels": panels,
        "tasks": 24,
        "acquired_by_episode_1": int(sum(
            row["acquired_by_episode_1"] for row in panels
        )),
        "acquired_by_episode_2": int(sum(
            row["acquired_by_episode_2"] for row in panels
        )),
        "acquired_by_episode_5": int(sum(
            row["acquired_by_episode_5"] for row in panels
        )),
        "acquired_by_final_episode": int(sum(
            row["acquired_by_final_episode"] for row in panels
        )),
        "performance_gate": None,
        "performance_gate_reason": (
            "R30 protocol predeclared a descriptive exposed-panel regression "
            "and no numeric acceptance tolerance"
        ),
        "confirmation_panel_accessed": False,
        "passed": True,
    }
    atomic_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
