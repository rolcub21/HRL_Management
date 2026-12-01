import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    r68_corrected_router_upper_bound_r69 as r69,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    r55_all_bridge_reselection_r68 as r68,
)
from projects.tfsn_consequence_value_iteration.shared.stochastic_landing_backup import (
    TorchStochasticFirstArrival,
)


class R69Test(unittest.TestCase):
    def test_protocol_and_existing_route_length_strata(self):
        protocol, pinned = r69.load_protocol()
        self.assertEqual(protocol["population"]["paired_episodes"], 160)
        summary = json.loads(pinned["R55_summary"].read_text())
        report = r69.route_length_analysis(summary)
        self.assertEqual([row["tasks"] for row in report["strata"]], [10] * 4)
        self.assertFalse(report["HIQL_route_length_estimand_identifiable"])
        self.assertAlmostEqual(
            report["strata"][0]["R55_minus_direct_CRL"], -0.05
        )
        self.assertAlmostEqual(
            report["strata"][3]["R55_minus_direct_CRL"], 0.175
        )

    def test_collection_decision_requires_both_frozen_conditions(self):
        protocol, _ = r69.load_protocol()
        paired = {"R68_corrected_only": 12, "R55_only": 4}
        corrected = [
            {"R68_corrected": {"inverted_during_episode": index < 6}}
            for index in range(160)
        ]
        baseline = [
            {"R55": {"inverted_during_episode": index < 10}}
            for index in range(160)
        ]
        decision = r69.collection_decision(
            protocol, paired, corrected, baseline
        )
        self.assertTrue(decision["success_improvement_is_clear"])
        self.assertTrue(decision["flip_improvement_is_clear"])
        self.assertTrue(decision["collect_one_12000_command_round"])
        paired["R68_corrected_only"] = 11
        decision = r69.collection_decision(
            protocol, paired, corrected, baseline
        )
        self.assertFalse(decision["collect_one_12000_command_round"])

    def test_average_tie_ranks(self):
        ranks = r69.average_tie_ranks([3.0, 1.0, 1.0, 2.0])
        self.assertEqual(ranks.tolist(), [3.0, 0.5, 0.5, 2.0])

    def test_streamlined_solver_matches_r68_exact_recursion(self):
        rng = np.random.default_rng(69)
        members, nodes, choices, components = 2, 3, 128, 2
        bridge_index = rng.integers(
            0, nodes, (members, nodes, choices, components), dtype=np.int32
        )
        bridge_mass = rng.uniform(
            0.05, 0.45, bridge_index.shape
        ).astype(np.float32)
        bridge_mass *= (
            0.8 / bridge_mass.sum(axis=-1, keepdims=True)
        ).astype(np.float32)
        recorded_index = rng.integers(
            0, nodes, (members, nodes, components), dtype=np.int32
        )
        recorded_mass = np.full(
            (members, nodes, components), 0.4, np.float32
        )
        source = np.arange(nodes, dtype=np.int32)
        endpoint = np.roll(source, -1)
        solver = TorchStochasticFirstArrival(
            bridge_index, bridge_mass, recorded_index, recorded_mass,
            source, endpoint, np.ones(nodes, np.float32),
            np.full(nodes, 0.5, np.float32), "cpu",
        )
        graph_nodes = np.zeros((nodes, 29), np.float32)
        graph_nodes[:, :2] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
        graph = SimpleNamespace(nodes=graph_nodes)
        targets = rng.integers(0, nodes, (nodes, choices), dtype=np.int32)
        evidence = {
            "starts": np.pad(
                rng.uniform(0.0, 1.0, (4, 2)).astype(np.float32),
                ((0, 0), (0, 27)),
            ),
            "commands": rng.uniform(0.0, 1.0, (4, 2)).astype(np.float32),
            "endpoint_node": rng.integers(0, nodes, 4, dtype=np.int32),
            "endpoint_valid": np.ones(4, bool),
            "endpoint_alive": np.asarray([True, True, False, True]),
        }
        fields = rng.uniform(0.0, 1.0, (2, nodes)).astype(np.float32)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            full = r68.solve_all_action_posterior(
                solver, graph, targets, fields,
                np.asarray([2, 2], np.int16), evidence, 1.0, 2,
                root / "full", "full",
            )["corrected_values"]
            compact = r69.solve_corrected_values(
                solver, graph, targets, fields, evidence, 1.0, 2, 2,
                root / "compact", "compact",
            )
        np.testing.assert_allclose(compact, full, rtol=0.0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
