#!/usr/bin/env python3
"""Contract tests for the three-seed post-sealed R47 native evaluation."""

from __future__ import annotations

import argparse
import tempfile
import unittest
from pathlib import Path

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    native_r47_multiseed_r49 as r49,
)


class NativeR47MultiseedR49Test(unittest.TestCase):
    def test_protocol_freezes_three_fresh_R47_seed_runs(self):
        protocol = r49.load_protocol()
        self.assertEqual(protocol["preparations"]["seeds"], [0, 1, 2])
        self.assertEqual(protocol["panel"]["task_ids"], [1, 2, 3, 4, 5])
        self.assertEqual(protocol["panel"]["episodes_per_task"], 50)
        self.assertEqual(protocol["panel"]["total_episodes"], 750)
        self.assertTrue(
            protocol["panel"][
                "same_native_reset_seeds_for_every_preparation_seed"
            ]
        )

    def test_old_seed_zero_is_history_only(self):
        protocol = r49.load_protocol()
        self.assertTrue(
            protocol["reporting"]["do_not_merge_R42_seed0_with_R49"]
        )
        self.assertEqual(
            protocol["historical_results"][
                "R42_old_R23_preparation_seed0_success_rate"
            ],
            0.76,
        )
        self.assertEqual(
            protocol["historical_results"]["R42_role"],
            "development_history_only_not_an_R49_seed",
        )

    def test_seed_zero_artifacts_self_authenticate(self):
        protocol = r49.load_protocol()
        record = r49.preparation_records(protocol, 0)
        self.assertTrue(record["passed"])
        self.assertEqual(record["seed"], 0)
        self.assertTrue(all(record["checks"].values()))

    def test_seed_only_preflight_does_not_claim_three_seed_aggregate(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = argparse.Namespace(
                protocol=r49.PROTOCOL,
                output=Path(temporary),
            )
            payload = r49.audit_seed(args, 0)
            self.assertTrue(payload["passed"])
            self.assertEqual(payload["preparation_seed"], 0)
            self.assertFalse(payload["three_seed_aggregate_claimed"])
            self.assertEqual(
                payload["scope"],
                "one_constituent_preparation_seed_not_the_R49_aggregate",
            )


if __name__ == "__main__":
    unittest.main()
