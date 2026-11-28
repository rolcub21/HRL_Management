#!/usr/bin/env python3
"""Freeze the prospective hidden-goal comparison panel without evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = HERE / "SEALED_EVALUATION_PROTOCOL_R31.json"
DEVELOPMENT_PANEL = (
    ROOT / "projects/tfsn_consequence_value_iteration/results/"
    "ogbench_antmaze_large_r18/hidden_goal_development_r30/panel.json"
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


def freeze(args: argparse.Namespace) -> dict:
    protocol = json.loads(args.protocol.read_text())
    contract = protocol["hidden_goal_panel"]
    if sha256(args.validation_dataset) != contract[
        "validation_dataset_sha256"
    ]:
        raise RuntimeError("sealed hidden panel validation dataset changed")
    development = json.loads(args.development_panel.read_text())
    excluded = {
        int(row[key])
        for row in development["tasks"]
        for key in ("start_validation_index", "goal_validation_index")
    }
    with np.load(args.validation_dataset, allow_pickle=False) as stored:
        observation = np.asarray(stored["observations"], np.float32)
    eligible = np.asarray([
        index for index in range(len(observation)) if index not in excluded
    ], np.int64)
    rng = np.random.default_rng(int(contract["selection_seed"]))
    candidates = int(contract["selection_candidates"])
    selected = rng.choice(eligible, size=2 * candidates, replace=False)
    source_index = selected[:candidates]
    goal_index = selected[candidates:]
    start = observation[source_index, :2]
    goal = observation[goal_index, :2]
    distance = np.linalg.norm(goal - start, axis=1)
    task_count = int(contract["tasks"])
    quantiles = (np.arange(task_count) + 0.5) / task_count
    targets = np.quantile(distance, quantiles)
    available = np.ones(candidates, bool)
    chosen = []
    for target in targets:
        index = int(np.argmin(np.where(
            available, np.abs(distance - target), np.inf
        )))
        available[index] = False
        chosen.append(index)
    rows = [
        {
            "task_index": int(task),
            "start_validation_index": int(source_index[index]),
            "goal_validation_index": int(goal_index[index]),
            "start_xy": start[index].astype(float).tolist(),
            "goal_xy": goal[index].astype(float).tolist(),
            "euclidean_distance_m": float(distance[index]),
            "distance_quantile_target": float(quantiles[task]),
        }
        for task, index in enumerate(chosen)
    ]
    payload = {
        "schema_version": 1,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256(args.protocol),
        "method_revision": protocol["method_revision"],
        "claim_level": protocol["claim_level"],
        "selection_seed": int(contract["selection_seed"]),
        "selection_rule": contract["selection_rule"],
        "validation_dataset": str(args.validation_dataset.resolve()),
        "validation_dataset_sha256": sha256(args.validation_dataset),
        "excluded_consumed_development_rows": sorted(excluded),
        "native_ogbench_task_rows_loaded": False,
        "native_ogbench_evaluation_goals_loaded": False,
        "outcomes_accessed": False,
        "tasks": rows,
    }
    if args.output.is_file():
        if json.loads(args.output.read_text()) != payload:
            raise RuntimeError("sealed hidden panel differs from frozen draw")
    else:
        atomic_json(args.output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--validation-dataset", type=Path, required=True)
    parser.add_argument("--development-panel", type=Path, default=DEVELOPMENT_PANEL)
    parser.add_argument("--output", type=Path, required=True)
    freeze(parser.parse_args())


if __name__ == "__main__":
    main()
