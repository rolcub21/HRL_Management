#!/usr/bin/env python3
"""Collect R47 alignment with a provisional bootstrap R40 controller."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    hidden_r40_development_r43 as r43,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    stochastic_landing_router_r40 as r40,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23 import (
    collect_alignment as base,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.contract import (
    load_preparation_contract,
    stream_seed,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.prepare_stage import (
    configure_runtime,
    paths,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r47 import (
    bootstrap_stochastic,
)
from projects.tfsn_consequence_value_iteration.shared.frozen_hub_method import (
    alias_hub_candidates,
)
from projects.tfsn_consequence_value_iteration.shared.stochastic_landing_backup import (
    LandingAlias,
    TorchStochasticFirstArrival,
)


METHOD_REVISION = bootstrap_stochastic.METHOD_REVISION


def runtime(args):
    protocol = load_preparation_contract(
        args.protocol, int(args.preparation_seed)
    )
    if protocol["method_revision"] != METHOD_REVISION:
        raise RuntimeError("R47 alignment protocol changed")
    summary = configure_runtime(
        args.output,
        "bootstrap",
        args.protocol,
        int(args.preparation_seed),
    )
    artifact = paths(args.output, "bootstrap")
    runtime_seed = stream_seed(47_100_000, int(args.preparation_seed))
    runtime_args = SimpleNamespace(
        graph=artifact["graph"],
        device=args.device,
        seed=runtime_seed,
        root=args.output,
    )
    graph, planner_artifact, landmark, targets, weight = (
        base.r48._load_bridges(runtime_args)
    )
    consequence = base.r48.AntConsequenceAdapter(
        artifact["consequence"], args.device
    )
    mobility = base.r48.mobility.MobilityModel(
        planner_artifact["mobility"], args.device
    )
    planner = r40.ExplicitUnsupportedPlanner(
        consequence,
        mobility,
        graph,
        landmark,
        targets,
        weight,
        np.random.default_rng(runtime_seed),
        runtime_seed,
    )
    geometry = base.r48.r31.r28.BoundedPassageGeometry(
        args.output, graph, targets, weight
    )
    base.r48.verify_passage_metadata(runtime_args, geometry.metadata)
    planner.configure_hidden_fields(float(summary["landing_sigma_m"]))
    planner.configure_empirical_passage(geometry)
    planner.horizon = base.HORIZON
    for cls in (
        base.r48.RuleFreeR39Planner,
        base.r51.DestinationArrivalOnlinePlanner,
        base.r53.E549DestinationArrivalPlanner,
        base.r71.SigmaGeneralizedDestinationArrivalPlanner,
    ):
        cls.horizon = base.HORIZON
    arrays = bootstrap_stochastic.load(args.output, graph)
    bridge_index, bridge_mass, recorded_index, recorded_mass, alive, report = arrays
    solver = TorchStochasticFirstArrival(
        bridge_index,
        bridge_mass,
        recorded_index,
        recorded_mass,
        graph.source_index,
        graph.endpoint_index,
        alive,
        graph.edge_reliability,
        args.device,
    )
    planner.configure_stochastic_solver(
        solver,
        LandingAlias(
            graph.nodes[:, :2], float(report["landing_alias_radius_m"])
        ),
        report,
    )
    representative, _inverse, _origin = alias_hub_candidates(
        graph.nodes[:, :2], float(summary["landing_sigma_m"])
    )
    hub_nodes = np.asarray(representative, np.int32)
    hub_xy = graph.nodes[hub_nodes, :2].astype(np.float64)
    scorer = r43.R40ReachScaleHubScorer(
        planner,
        hub_nodes,
        base.reach_covariance(graph, float(summary["landing_sigma_m"])),
        float(summary["landing_sigma_m"]),
        args.device,
    )
    planner.hub_score_override = scorer
    planner.hub_attempt_observer = scorer
    planner.method_revision = METHOD_REVISION
    planner.planner_name = (
        "provisional_bootstrap_R40_stochastic_first_arrival_"
        "explicit_unsupported_zero"
    )
    planner.alignment_controller_name = planner.planner_name
    planner.alignment_transition_metadata = {
        "path": str(bootstrap_stochastic.transition_paths(args.output)[
            "metadata"
        ]),
        "sha256": bootstrap_stochastic.r39.sha256(
            bootstrap_stochastic.transition_paths(args.output)["metadata"]
        ),
        "role": "provisional_controller_only_not_final_evidence",
    }
    return (
        planner,
        graph,
        hub_nodes,
        hub_xy,
        r43.R40ReachabilityView(scorer),
    )


def collect(args):
    base.runtime = runtime
    return base.collect(args)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--executor-freeze", type=Path, required=True)
    parser.add_argument("--train-dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--preparation-seed", type=int, default=0)
    collect(parser.parse_args())


if __name__ == "__main__":
    main()
