#!/usr/bin/env python3
"""Freeze every exact 100-step transition from reward-free OGBench data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .. import audit_executor as common
from ..outcome_executor_r24.core import atomic_json, atomic_npz


def derive(observations: np.ndarray, terminals: np.ndarray, command_steps: int) -> dict:
    observations = np.asarray(observations, np.float32)
    sources, targets, resets = [], [], []
    for start, end in common.trajectory_ranges(terminals):
        if end - start < command_steps:
            raise RuntimeError("R27 training trajectory is shorter than one command")
        resets.append(observations[start, :2])
        sources.append(observations[start : end - command_steps + 1])
        targets.append(observations[start + command_steps : end + 1, :2])
    source = np.concatenate(sources).astype(np.float32)
    target = np.concatenate(targets).astype(np.float32)
    if len(source) != len(target) or not np.isfinite(source).all() or not np.isfinite(target).all():
        raise RuntimeError("R27 recorded-transition bank is invalid")
    return {
        "source_observation": source,
        "target_xy": target,
        "reset_xy": np.asarray(resets, np.float32),
        "source_mean": observations.mean(axis=0, dtype=np.float64).astype(np.float32),
        "source_scale": observations.std(axis=0, dtype=np.float64).astype(np.float32),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--dataset-audit", type=Path, required=True)
    parser.add_argument("--training-dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    datasets = common.audited_datasets(args.dataset_audit)
    common.verify_audited_dataset(args.training_dataset, datasets["train"], "training")
    with np.load(args.training_dataset, allow_pickle=False) as raw:
        values = derive(
            raw["observations"], raw["terminals"],
            int(protocol["objective"]["command_duration_primitive_steps"]),
        )
    if args.output.is_file():
        with np.load(args.output, allow_pickle=False) as stored:
            for key, expected in values.items():
                if key not in stored or not np.array_equal(stored[key], expected):
                    raise RuntimeError("R27 frozen recorded-transition bank changed")
    else:
        atomic_npz(args.output, **values)
    payload = {
        "schema_version": 1,
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": common.sha256(args.protocol),
        "artifact": str(args.output.resolve()),
        "artifact_sha256": common.sha256(args.output),
        "training_dataset": str(args.training_dataset.resolve()),
        "training_dataset_sha256": common.sha256(args.training_dataset),
        "command_duration_primitive_steps": int(protocol["objective"]["command_duration_primitive_steps"]),
        "recorded_transition_rows": len(values["source_observation"]),
        "reset_rows": len(values["reset_xy"]),
        "selection_rule": "exact_nearest_source_in_frozen_standardized_native_state_metric_without_cutoff_or_shortlist",
        "task_reward_used": False,
        "native_evaluation_panel_accessed": False,
        "passed": True,
    }
    atomic_json(args.metadata, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
