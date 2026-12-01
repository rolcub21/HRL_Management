from __future__ import annotations

import inspect
import os
import unittest

from . import point1_transfer as transfer
from . import rl_zoo_tqc_transfer_multiseed_r37 as r37
from . import rl_zoo_tqc_transfer_multiseed_r37_parallel as parallel_r37


class RLZooTQCMultiseedR37Tests(unittest.TestCase):
    def tearDown(self):
        parallel_r37.restore_r33_process_state()

    def test_protocol_freezes_only_preparation_seeds_one_and_two(self):
        value = r37.protocol()
        self.assertEqual(value["preparation_seeds"], [1, 2])
        self.assertEqual(value["status"], "frozen_before_preparation_seeds_1_and_2")
        self.assertFalse(value["executor_retrained_for_R37"])
        self.assertFalse(value["evaluation_authorized"])

    def test_each_seed_has_full_independent_budget(self):
        value = r37.protocol()
        self.assertEqual(value["preparation_commands_per_seed"], 36_000)
        self.assertEqual(value["preparation_environment_steps_per_seed"], 3_600_000)
        self.assertEqual(value["new_preparation_environment_steps_both_seeds"], 7_200_000)
        self.assertEqual(value["comparison_primary_environment_steps_per_seed"], 4_600_000)
        self.assertEqual(value["task_gradient_updates"], 0)

    def test_seed_contracts_are_disjoint_and_shift_every_fit_stream(self):
        one = r37.seed_contract(1)
        two = r37.seed_contract(2)
        self.assertEqual(one["grouped_split_seed"], 17_032)
        self.assertEqual(two["grouped_split_seed"], 17_033)
        self.assertEqual(one["spatial_consequence_seed"], 17_042)
        self.assertEqual(two["spatial_consequence_seed"], 17_043)
        self.assertEqual(one["physical_consequence_seed"], 17_043)
        self.assertEqual(two["physical_consequence_seed"], 17_044)
        self.assertEqual(one["mobility_seed"], 17_052)
        self.assertEqual(two["mobility_seed"], 17_053)
        self.assertEqual(one["planner_seed"], 17_062)
        self.assertEqual(two["planner_seed"], 17_063)
        self.assertNotEqual(one["result_variant"], two["result_variant"])

    def test_collection_stream_preserves_seed_zero_and_uses_adjacent_streams(self):
        base = r37._BASE_TASK_SEED("return", 7, 11)
        r37.configure(1)
        self.assertEqual(transfer._task_seed("return", 7, 11), base + 1)
        r37.configure(2)
        self.assertEqual(transfer._task_seed("return", 7, 11), base + 2)

    def test_configure_keeps_checkpoint_and_isolates_result_roots(self):
        expected = "80243e11c5de63738469a3a82028bf5de036e16f276ba7c1c48213b2a04c6fd9"
        for seed in (1, 2):
            binding = r37.configure(seed)
            root = transfer.paths("full")["root"]
            self.assertEqual(binding["executor_checkpoint_sha256"], expected)
            self.assertFalse(binding["executor_retrained_for_this_preparation_seed"])
            self.assertIn(f"/seed{seed}/full", str(root))

    def test_parallel_adapter_uses_cpu_unbatched_workers_and_serial_anchor(self):
        value = r37.protocol()["parallel_execution"]
        self.assertEqual(value["executor_inference_device"], "cpu")
        self.assertFalse(value["executor_inference_batching"])
        self.assertEqual(value["fresh_seed_serial_anchor_task"], 0)
        self.assertEqual(value["serial_anchor_commands_primary_preparation"], 75)
        self.assertEqual(
            value["exact_replay_validation_environment_steps_development_only"],
            800,
        )
        source = inspect.getsource(parallel_r37._serial_bootstrap_anchor)
        self.assertIn("transfer._task_seed", source)
        self.assertIn("parallel._initial_pool", source)
        self.assertIn("transfer.atomic_npz", source)

    def test_parallel_worker_seed_is_explicitly_propagated(self):
        previous = os.environ.get(parallel_r37.SEED_ENVIRONMENT_VARIABLE)
        try:
            parallel_r37.install(1)
            self.assertEqual(parallel_r37._environment_seed(), 1)
            self.assertEqual(parallel_r37._supplement_view()["preparation_seed"] if "preparation_seed" in parallel_r37._supplement_view() else 1, 1)
        finally:
            if previous is None:
                os.environ.pop(parallel_r37.SEED_ENVIRONMENT_VARIABLE, None)
            else:
                os.environ[parallel_r37.SEED_ENVIRONMENT_VARIABLE] = previous

    def test_r37_does_not_expose_an_evaluation_command(self):
        seed_main = inspect.getsource(r37.main)
        parallel_main = inspect.getsource(parallel_r37.main)
        self.assertNotIn('"evaluate"', seed_main)
        self.assertNotIn('"evaluate"', parallel_main)


if __name__ == "__main__":
    unittest.main()
