from __future__ import annotations

import unittest
from collections import OrderedDict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

from .rl_zoo_tqc_executor import (
    TQCPushExecutor,
    _expected_recipe,
    _verify_saved_recipe,
    protocol,
    verify_software,
)


class RLZooTQCExecutorTests(unittest.TestCase):
    def test_protocol_freezes_public_recipe_and_budget(self):
        value = protocol()
        self.assertEqual(value["public_recipe"]["only_recipe_diff"], {
            "field": "environment_key",
            "from": "FetchPush-v1",
            "to": "FetchPush-v4",
        })
        self.assertFalse(value["public_recipe"]["normalization_enabled"])
        self.assertEqual(value["executor_training"]["environment_steps"], 1_000_000)
        self.assertEqual(value["comparison_budget"]["total_primary_environment_steps"], 4_600_000)
        self.assertEqual(
            value["comparison_budget"]["superseded_or_interrupted_attempts"],
            "appendix_development_log_not_primary_E",
        )

    def test_installed_public_source_and_tqc_defaults_match(self):
        report = verify_software(protocol())
        self.assertTrue(all(report["checks"].values()))
        self.assertTrue(all(report["tqc_default_checks"].values()))

    def test_rl_zoo_ordered_dict_config_is_checked_exactly(self):
        value = protocol()
        expected = _expected_recipe(value)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.yml"
            path.write_text(yaml.dump(OrderedDict(sorted(expected.items()))))
            report = _verify_saved_recipe(path, value)
        self.assertTrue(all(report["checks"].values()))

    def test_two_dimensional_transfer_target_uses_frozen_goal_plane(self):
        executor = TQCPushExecutor.__new__(TQCPushExecutor)
        executor.goal_plane_z_m = 0.4247
        executor.target = np.zeros(3, dtype=np.float32)
        executor.set_target(None, np.asarray([1.2, 0.8]))
        np.testing.assert_allclose(executor.target, [1.2, 0.8, 0.4247])
        executor.set_target(None, np.asarray([1.3, 0.7, 0.43]))
        np.testing.assert_allclose(executor.target, [1.3, 0.7, 0.43])


if __name__ == "__main__":
    unittest.main()
