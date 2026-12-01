from __future__ import annotations

import unittest

import numpy as np

from . import point1_transfer as transfer
from . import rl_zoo_tqc_transfer_r33_parallel as parallel


class R33ParallelExecutionTests(unittest.TestCase):
    def test_source_indices_are_the_exact_serial_rng_calls(self):
        tasks, commands, initial = 5, 7, 19
        actual = parallel.bootstrap_source_indices(tasks, commands, initial)
        expected = []
        pool_length = initial
        for task in range(tasks):
            rng = np.random.default_rng(
                transfer._task_seed("bootstrap", task, 0)
            )
            for _row in range(commands):
                expected.append(int(rng.integers(pool_length)))
                pool_length += 1
        np.testing.assert_array_equal(actual, np.asarray(expected, np.int64))

    def test_every_bootstrap_dependency_points_backward(self):
        tasks, commands, initial = 8, 9, 31
        episodes = parallel.bootstrap_episodes(tasks, commands, initial)
        self.assertEqual(sum(len(item.global_rows) for item in episodes), tasks * commands)
        for item in episodes:
            for row, source in zip(item.global_rows, item.source_indices):
                self.assertLess(source, initial + row)

    def test_parallel_units_preserve_stateful_boundaries(self):
        value = parallel._read_supplement()
        self.assertEqual(
            value["bootstrap_parallel_unit"],
            "physical_episode_with_serial_pool_dependency_barriers",
        )
        self.assertEqual(value["alignment_parallel_unit"], "whole_task")
        self.assertFalse(value["alignment_episode_parallelism_permitted"])
        self.assertTrue(value["exact_replay_preflight_required"])
        self.assertFalse(value["method_or_protocol_change"])


if __name__ == "__main__":
    unittest.main()
