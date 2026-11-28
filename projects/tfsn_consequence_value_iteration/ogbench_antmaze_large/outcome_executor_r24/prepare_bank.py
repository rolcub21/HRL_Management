#!/usr/bin/env python3
"""Freeze reset support and state normalization, not command targets, for R24."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .. import audit_executor as common
from .core import atomic_json, atomic_npz, sha256


def derive_bank(observations: np.ndarray, terminals: np.ndarray) -> dict[str, np.ndarray]:
    observations = np.asarray(observations, np.float32)
    if observations.ndim != 2 or observations.shape[1] != 29:
        raise ValueError("R24 requires OGBench's native 29D Ant observation")
    reset_xy: list[np.ndarray] = []
    for start, end in common.trajectory_ranges(terminals):
        reset_xy.append(observations[start, :2])
    reset = np.asarray(reset_xy, np.float32)
    scale = observations.std(axis=0).astype(np.float32)
    if not np.isfinite(observations).all():
        raise RuntimeError("R24 reward-free state support is non-finite")
    if not np.any(scale > np.finfo(np.float32).eps):
        raise RuntimeError("R24 empirical source state has no variation")
    return {
        "source_observation": np.empty((0, 29), np.float32),
        "target_xy": np.empty((0, 2), np.float32),
        "reset_xy": reset,
        "source_mean": observations.mean(axis=0).astype(np.float32),
        "source_scale": scale,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--sigma-freeze", type=Path, required=True)
    parser.add_argument("--dataset-audit", type=Path, required=True)
    parser.add_argument("--training-dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    sigma = json.loads(args.sigma_freeze.read_text())
    if sigma["protocol_id"] != protocol["protocol_id"] or not sigma["passed"]:
        raise RuntimeError("R24 sigma freeze belongs to another protocol")
    datasets = common.audited_datasets(args.dataset_audit)
    common.verify_audited_dataset(args.training_dataset, datasets["train"], "training")
    with np.load(args.training_dataset, allow_pickle=False) as data:
        observations = np.asarray(data["observations"], np.float32)
        bank = derive_bank(observations, data["terminals"])
    if args.output.is_file():
        with np.load(args.output, allow_pickle=False) as stored:
            if set(stored.files) != set(bank):
                raise RuntimeError("stored R24 reach-bank fields changed")
            for key, expected in bank.items():
                if not np.array_equal(stored[key], expected):
                    raise RuntimeError(f"stored R24 reach-bank field changed: {key}")
    else:
        atomic_npz(args.output, **bank)
    report = {
        "schema_version": 1,
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": sha256(args.protocol),
        "sigma_freeze": str(args.sigma_freeze.resolve()),
        "sigma_freeze_sha256": sha256(args.sigma_freeze),
        "artifact": str(args.output.resolve()),
        "artifact_sha256": sha256(args.output),
        "training_dataset": str(args.training_dataset.resolve()),
        "training_dataset_sha256": sha256(args.training_dataset),
        "command_duration_primitive_steps": int(
            protocol["training"]["command_duration_primitive_steps"]
        ),
        "source_target_pairs": 0,
        "source_target_pair_initialization": protocol["target_bank"]["initialization"],
        "reset_rows": int(len(bank["reset_xy"])),
        "state_support_rows_used_only_for_metric_normalization": int(
            len(observations)
        ),
        "native_task_rows_accessed": False,
        "native_evaluation_panel_accessed": False,
        "task_reward_used": False,
        "passed": True,
    }
    atomic_json(args.output.with_suffix(".json"), report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
