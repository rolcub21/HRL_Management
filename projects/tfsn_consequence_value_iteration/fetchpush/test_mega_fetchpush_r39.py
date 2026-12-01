from __future__ import annotations

import json
import unittest

import numpy as np

from . import mega_fetchpush_r39 as mega


class MegaFetchPushR39Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.value = mega.protocol()

    def test_official_recipe_and_budget_are_frozen(self) -> None:
        recipe = self.value["training_recipe"]
        self.assertEqual(self.value["mega_training_environment_steps_per_seed"], 4_600_000)
        self.assertEqual(self.value["mega_training_seeds"], [111, 222, 333])
        self.assertEqual(recipe["algorithm"], "DDPG")
        self.assertEqual(recipe["layers"], [512, 512, 512])
        self.assertEqual(recipe["optimize_every"], 4)
        self.assertEqual(recipe["her"], "rfaab_1_5_2_1_1")
        self.assertEqual(recipe["curiosity"], "minkde")
        self.assertEqual(recipe["kde_samples"], 10_000)
        self.assertEqual(recipe["num_sampled_achieved_goals"], 100)

    def test_task_time_memory_is_online_but_learning_is_frozen(self) -> None:
        memory = self.value["task_time_memory"]
        self.assertTrue(memory["achieved_goal_archive_updates"])
        self.assertTrue(memory["kde_refits"])
        self.assertTrue(memory["actor_critic_targets_normalizer_optimizers_frozen"])
        self.assertTrue(memory["q_cutoff_frozen"])
        self.assertFalse(memory["replay_and_HER_updates"])
        self.assertFalse(memory["gradient_updates"])
        self.assertEqual(self.value["task_gradient_updates"], 0)

    def test_task_archive_appends_and_samples_both_parts(self) -> None:
        base = np.zeros((20, 3), dtype=np.float32)
        archive = mega.TaskArchive.from_training(base)
        archive.append([np.ones(3, dtype=np.float32), np.full(3, 2, dtype=np.float32)])
        self.assertEqual(archive.size, 22)
        self.assertEqual(archive.added_count, 2)
        sample = archive.sample(10_000, np.random.default_rng(4))
        self.assertEqual(sample.shape, (10_000, 3))
        self.assertTrue(np.any(sample[:, 0] > 0))

    def test_frozen_panel_is_fresh_and_paired(self) -> None:
        path = mega.result_paths(self.value)["panel"]
        panel = json.loads(path.read_text())
        mega._verify_panel(self.value, panel)
        self.assertEqual(panel["previous_exact_coordinate_overlap"], 0)
        self.assertTrue(panel["same_goals_and_reset_rows_for_all_six_system_seeds"])
        self.assertFalse(panel["outcomes_accessed_for_selection"])

    def test_evaluation_budget_and_pairing(self) -> None:
        self.assertEqual(
            self.value["evaluation_environment_steps_per_system_seed"],
            self.value["goal_count"]
            * self.value["episodes_per_goal"]
            * self.value["primitive_steps_per_episode"],
        )
        pairs = self.value["paired_seed_indices"]
        self.assertEqual(
            [(p["tfsn_preparation_seed"], p["mega_training_seed"]) for p in pairs],
            [(0, 111), (1, 222), (2, 333)],
        )

    def test_vendor_is_byte_identical(self) -> None:
        report = mega.verify_vendor()
        self.assertTrue(report["vendor_intact"])
        self.assertEqual(report["expected_file_count"], 45)


if __name__ == "__main__":
    unittest.main()
