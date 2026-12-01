from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .audit_bridges import intersects_boxes
from .audit_final import recorded_primitive_radius
from .collect_bootstrap import (
    COMMANDS,
    COMMAND_STEPS,
    STATE_DIM,
    validate_shard,
    write_or_resume_manifest,
)


HERE = Path(__file__).resolve().parent


class R23ContractTest(unittest.TestCase):
    def test_budget_and_two_stage_dependency(self):
        protocol = json.loads((HERE.parent / "PREPARATION_PROTOCOL.json").read_text())
        budget = protocol["preparation_budget"]
        self.assertEqual(
            budget["bootstrap"]["commands"]
            + budget["aligned_acquisition"]["commands"]
            + budget["aligned_return"]["commands"],
            36_000,
        )
        dependency = protocol["new_domain_bootstrap_dependency"]
        self.assertFalse(dependency["cross_domain_runtime_reuse"])
        self.assertFalse(dependency["provisional_runtime_counts_as_final_evidence"])

    def test_wall_intersection_is_diagnostic_geometry(self):
        boxes = [(np.asarray([0.0, 0.0]), np.asarray([1.0, 1.0]))]
        start = np.asarray([[-1.0, 0.5], [-1.0, 2.0], [0.5, 0.5]])
        stop = np.asarray([[2.0, 0.5], [2.0, 2.0], [0.7, 0.7]])
        self.assertEqual(
            intersects_boxes(start, stop, boxes).tolist(),
            [True, False, True],
        )

    def test_bootstrap_shard_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "part_00000.npz"
            states = np.zeros((COMMANDS, COMMAND_STEPS + 1, STATE_DIM), np.float32)
            for row in range(1, COMMANDS):
                if row % 10:
                    states[row, 0] = states[row - 1, -1]
            np.savez_compressed(
                path,
                states=states,
                commands=np.zeros((COMMANDS, 2), np.float32),
                task_id=np.zeros(COMMANDS, np.int16),
                episode_id=np.arange(COMMANDS, dtype=np.int16) // 10,
                command_index=np.arange(COMMANDS, dtype=np.int16) % 10,
                reset_seed=np.arange(COMMANDS, dtype=np.int64),
            )
            value = validate_shard(path, 0)
            self.assertEqual(value["states"].shape, (75, 101, 29))

    def test_primitive_radius_uses_recorded_trajectories_without_cumsum(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = []
            for index, increments in enumerate(
                ([0.0, 0.1, 0.4, 0.8], [0.0, 0.2, 0.7, 0.9])
            ):
                states = np.zeros((1, 4, STATE_DIM), np.float64)
                states[0, :, 0] = 1.0e6 + np.asarray(increments)
                path = root / f"part_{index:05d}.npz"
                np.savez_compressed(path, states=states)
                paths.append(path)
            measured, declared, steps = recorded_primitive_radius(paths)
            self.assertEqual(measured, declared)
            self.assertEqual(steps, 6)
            self.assertGreater(measured, 0.0)

    def test_completed_bootstrap_manifest_is_immutable_on_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            first = {"commands": 24_000, "wall_clock_seconds_this_invocation": 9.0}
            resumed = {
                "commands": 24_000,
                "wall_clock_seconds_this_invocation": 0.1,
            }
            self.assertEqual(write_or_resume_manifest(path, first), first)
            self.assertEqual(write_or_resume_manifest(path, resumed), first)
            self.assertEqual(json.loads(path.read_text()), first)

            with self.assertRaises(RuntimeError):
                write_or_resume_manifest(path, {"commands": 23_999})

    def test_compact_runtime_manifest_is_accepted_on_collection_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            compact = {
                "schema_version": 1,
                "method_revision": "revision",
                "preparation_seed": 2,
                "phase": "bootstrap",
                "tasks": 1,
                "commands_per_task": 75,
                "commands": 75,
                "parts": [
                    {"file": "part_00000.npz", "commands": 75, "sha256": "abc"}
                ],
                "executor_checkpoint_sha256": "checkpoint",
                "task_reward_used": False,
                "hidden_goals_used": False,
            }
            path.write_text(json.dumps(compact))
            detailed = {
                **compact,
                "protocol": "/frozen/protocol.json",
                "claim_level": "preparation",
                "oracle_inputs": [],
                "wall_clock_seconds_this_invocation": 0.1,
            }

            self.assertEqual(write_or_resume_manifest(path, detailed), compact)
            self.assertEqual(json.loads(path.read_text()), compact)

    def test_compact_runtime_manifest_rejects_changed_immutable_core(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            compact = {
                "schema_version": 1,
                "method_revision": "revision",
                "preparation_seed": 2,
                "phase": "bootstrap",
                "tasks": 1,
                "commands_per_task": 75,
                "commands": 75,
                "parts": [
                    {"file": "part_00000.npz", "commands": 75, "sha256": "abc"}
                ],
                "executor_checkpoint_sha256": "checkpoint",
                "task_reward_used": False,
                "hidden_goals_used": False,
            }
            path.write_text(json.dumps(compact))
            changed = {
                **compact,
                "parts": [
                    {"file": "part_00000.npz", "commands": 75, "sha256": "changed"}
                ],
                "protocol": "/frozen/protocol.json",
            }

            with self.assertRaises(RuntimeError):
                write_or_resume_manifest(path, changed)


if __name__ == "__main__":
    unittest.main()
