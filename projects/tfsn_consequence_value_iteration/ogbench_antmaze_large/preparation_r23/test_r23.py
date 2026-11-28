from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .audit_bridges import intersects_boxes
from .collect_bootstrap import COMMANDS, COMMAND_STEPS, STATE_DIM, validate_shard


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


if __name__ == "__main__":
    unittest.main()
