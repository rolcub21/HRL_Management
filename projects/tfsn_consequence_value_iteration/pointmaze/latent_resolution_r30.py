"""PointMaze adapter for the cross-domain R30 latent-resolution revision."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from projects.tfsn_consequence_value_iteration.shared.frozen_hub_method import (
    exact_hub_argmax,
    isotropic_landing_cubature,
    latent_hub_coverage_torch,
    route_mass,
)
from projects.tfsn_consequence_value_iteration.shared.latent_detection import (
    LatentRadiusPosterior,
)

from .frozen_r74_planner import FrozenR74PointPlanner
from .planner import load_planner


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SHARED_PROTOCOL = (
    ROOT / "projects/tfsn_consequence_value_iteration/shared"
    / "latent_resolution_r30_protocol.json"
)
SCALE_REPORT = (
    ROOT / "projects/tfsn_consequence_value_iteration/results"
    / "latent_resolution_r30/scales.json"
)
METHOD_REVISION = "pointmaze_latent_resolution_r30"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def contract() -> tuple[dict, dict, dict]:
    protocol = json.loads(SHARED_PROTOCOL.read_text())
    reference = ROOT / protocol["method_reference"]
    if sha256(reference) != protocol["method_reference_sha256"]:
        raise RuntimeError("R30 method reference changed")
    scales = json.loads(SCALE_REPORT.read_text())
    if scales.get("protocol_sha256") != sha256(SHARED_PROTOCOL):
        raise RuntimeError("R30 scale report has another protocol")
    if scales.get("passed") is not True:
        raise RuntimeError("R30 scale audit did not pass")
    domain = scales["domains"]["pointmaze"]
    if domain["preparation_revision"] != (
        "pointmaze_continuous_reference_roadmap_r11"
    ):
        raise RuntimeError("R30 PointMaze scale uses another preparation")
    return protocol, scales, domain


class LatentResolutionPointPlanner(FrozenR74PointPlanner):
    """R30 posterior and landing integration over the frozen R74 controller."""

    def __init__(self, base, device, *, rho_min, protocol_value):
        self.r30_rho_min = float(rho_min)
        if not np.isfinite(self.r30_rho_min) or self.r30_rho_min <= 0.0:
            raise ValueError("latent radius floor must be positive and finite")
        goal_dim = int(base.graph.goal_dim)
        self.landing_offsets, self.landing_weights = (
            isotropic_landing_cubature(goal_dim, float(base.sigma))
        )
        super().__init__(
            base,
            device,
            method_revision=METHOD_REVISION,
            protocol_value=protocol_value,
        )

    def _new_posterior(self):
        posterior = LatentRadiusPosterior(
            self.support_xy, rho_min=self.r30_rho_min
        )
        if not np.array_equal(posterior.goal_xy, self.support_xy):
            raise RuntimeError("latent support ordering changed")
        posterior._prior_per_goal = self.area_prior.copy()
        posterior._refresh()
        return posterior

    def _select_hub(self, state, remaining):
        coverage = latent_hub_coverage_torch(
            self.posterior,
            self.hub_xy,
            self.device,
            chunk_size=int(
                self.protocol_value["hub_target_batch_computational"]
            ),
            landing_offsets=self.landing_offsets,
            landing_weights=self.landing_weights,
        )
        current_node = int(self.graph.project(np.asarray(state)[None])[0][0])
        route_support, route_arrivals = route_mass(
            self.route_records,
            np.asarray(state, np.float64)[: self.goal_dim],
            self.hub_xy,
            int(remaining),
            self.reach_inverse,
        )
        bridge_weight = self.base.corrected_bridge_weight()
        decision = exact_hub_argmax(
            coverage,
            self.hub_nodes,
            int(remaining),
            current_node,
            self.solver,
            bridge_weight,
            route_support,
            route_arrivals,
            prior=float(
                self.protocol_value["recorded_evidence_prior_weight"]
            ),
        )
        selected = int(decision["selected"])
        evaluated = decision["evaluated_indices"]
        reaches = decision["reaches"]
        selected_position = np.flatnonzero(evaluated == selected)
        if not len(selected_position):
            raise RuntimeError("selected hub was not exactly evaluated")
        selected_reach = float(reaches[int(selected_position[0])])
        self.active_attempt = {
            "source_xy": np.asarray(state, np.float32)[
                : self.goal_dim
            ].tolist(),
            "hub_bank_index": selected,
            "hub_node_index": int(self.hub_nodes[selected]),
            "hub_xy": self.hub_xy[selected].astype(float).tolist(),
            "remaining_commands": int(remaining),
            "predicted_reachability": selected_reach,
        }
        self.hub_selections += 1
        self.last_hub_diagnostic = {
            "hub_bank_index": selected,
            "hub_node_index": int(self.hub_nodes[selected]),
            "hub_xy": self.hub_xy[selected].astype(float).tolist(),
            "hub_contact_probability": float(coverage[selected]),
            "hub_route_reachability": selected_reach,
            "hub_combined_score": float(decision["score"]),
            "hub_candidates": int(len(self.hub_nodes)),
            "hub_candidates_exactly_evaluated": int(len(evaluated)),
            "route_evidence_records": int(len(self.route_records)),
        }
        return selected

    def diagnostics(self):
        value = super().diagnostics()
        value.update({
            "hub_coverage_landing_integrated": True,
            "hub_coverage_landing_cubature_points": int(
                len(self.landing_weights)
            ),
        })
        return value


def load_planner_r30(*, models, roadmap, planner, device, seed):
    protocol, _scales, domain = contract()
    base = load_planner(
        models,
        roadmap,
        planner,
        device,
        seed,
        advance_weighting=True,
        consumptive_lookahead=True,
    )
    inherited = {
        "hub_target_batch_computational": 64,
        "recorded_evidence_prior_weight": 1.0,
    }
    value = LatentResolutionPointPlanner(
        base,
        device,
        protocol_value=inherited,
        rho_min=float(domain["rho_min_m"]),
    )
    value.r30_protocol = protocol
    value.r30_scale_report = str(SCALE_REPORT.resolve())
    value.r30_scale_report_sha256 = sha256(SCALE_REPORT)
    return value
