#!/usr/bin/env python3
"""R69: deploy R68-corrected continuation values on the hard panel.

This is deliberately an oracle upper-bound diagnostic.  Independent seed-1
command endpoints correct every seed-0 model bridge at every Bellman layer,
exactly as in R68, but here a separate corrected table is built for every
frozen noisy R44 goal and then used in paired rollouts against unchanged R55.
No model is trained and no task or hidden-goal row is loaded.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    hard_topological_routing_r44 as r44,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    paired_routing_panel_r41 as r41,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    posture_density_router_r54 as r54,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    r55_all_bridge_reselection_r68 as r68,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    r55_bridge_lineage_r60 as r60,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    stochastic_landing_router_r39 as r39,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    target_candidate_router_r55 as r55,
)
from projects.tfsn_consequence_value_iteration.shared.stochastic_landing_backup import (
    LandingAlias,
    TorchStochasticFirstArrival,
    quaternion_uprightness,
)


ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = Path(__file__).with_name(
    "R68_CORRECTED_ROUTER_UPPER_BOUND_PROTOCOL_R69.json"
)
REVISION = "tfsn_ogbench_antmaze_large_r68_corrected_router_upper_bound_r69"


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def distribution(values) -> dict:
    row = np.asarray(values, np.float64).reshape(-1)
    row = row[np.isfinite(row)]
    if not len(row):
        return {"count": 0}
    return {
        "count": int(len(row)),
        "minimum": float(row.min()),
        "q10": float(np.quantile(row, 0.1)),
        "q50": float(np.quantile(row, 0.5)),
        "q90": float(np.quantile(row, 0.9)),
        "maximum": float(row.max()),
        "mean": float(row.mean()),
    }


def load_protocol(path: Path = PROTOCOL) -> tuple[dict, dict[str, Path]]:
    protocol = json.loads(Path(path).read_text())
    expected = {
        "protocol_id": REVISION,
        "schema_version": 1,
        "method_revision_under_diagnosis": r55.REVISION,
        "preparation_revision_under_diagnosis": (
            "tfsn_ogbench_antmaze_large_r40_routing_aligned_preparation_r47"
        ),
        "model_parameters_changed": False,
        "training_performed": False,
        "collection_performed": False,
        "native_task_rows_loaded": False,
        "native_task_coordinates_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
        "task_gradient_updates": 0,
    }
    for key, value in expected.items():
        if protocol.get(key) != value:
            raise RuntimeError(f"R69 protocol has another {key}")
    population = protocol["population"]
    if not (
        int(population["tasks"]) == 40
        and int(population["episodes_per_task"]) == 4
        and int(population["paired_episodes"]) == 160
    ):
        raise RuntimeError("R69 population changed")
    correction = protocol["corrected_router"]
    if not (
        correction["support_cutoff"] is None
        and correction["top_k_cutoff"] is None
        and float(correction["model_prior_weight"]) == 1.0
        and correction["values_recomputed_for_each_noisy_goal"] is True
    ):
        raise RuntimeError("R69 correction changed")
    if sha256(resolve(protocol["method_reference"])) != protocol[
        "method_reference_sha256"
    ]:
        raise RuntimeError("R69 method reference changed")
    pinned = {}
    for key, record in protocol["pinned_inputs"].items():
        target = resolve(record["path"])
        if not target.is_file() or sha256(target) != record["sha256"]:
            raise RuntimeError(f"R69 pinned input changed: {key}")
        pinned[key] = target
    return protocol, pinned


def average_tie_ranks(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, np.float64).reshape(-1)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), np.float64)
    begin = 0
    while begin < len(values):
        stop = begin + 1
        while stop < len(values) and values[order[stop]] == values[order[begin]]:
            stop += 1
        ranks[order[begin:stop]] = 0.5 * (begin + stop - 1)
        begin = stop
    return ranks


def correlation(first, second) -> float | None:
    first = np.asarray(first, np.float64)
    second = np.asarray(second, np.float64)
    if len(first) < 2 or first.std() == 0.0 or second.std() == 0.0:
        return None
    return float(np.corrcoef(first, second)[0, 1])


def paired_counts(episodes: list[dict], first: str, second: str) -> dict:
    one = np.asarray([bool(row[first]["success"]) for row in episodes], bool)
    two = np.asarray([bool(row[second]["success"]) for row in episodes], bool)
    return {
        "paired_episodes": int(len(episodes)),
        f"{first}_success_count": int(one.sum()),
        f"{first}_success_rate": float(one.mean()),
        f"{second}_success_count": int(two.sum()),
        f"{second}_success_rate": float(two.mean()),
        f"{first}_only": int(np.sum(one & ~two)),
        f"{second}_only": int(np.sum(~one & two)),
        "both_success": int(np.sum(one & two)),
        "both_fail": int(np.sum(~one & ~two)),
    }


def route_length_analysis(r55_summary: dict) -> dict:
    rows = []
    for task in r55_summary["rows"]:
        episodes = task["episodes"]
        r55_rate = float(np.mean([
            bool(row["R40"]["success"]) for row in episodes
        ]))
        direct_rate = float(np.mean([
            bool(row["direct_XY"]["success"]) for row in episodes
        ]))
        rows.append({
            "task_id": int(task["task_id"]),
            "geometry_only_maze_geodesic_m": float(
                task["geometry_only_maze_geodesic_m"]
            ),
            "R55_success_rate": r55_rate,
            "direct_CRL_success_rate": direct_rate,
            "R55_minus_direct_CRL": r55_rate - direct_rate,
        })
    rows.sort(key=lambda row: (
        row["geometry_only_maze_geodesic_m"], row["task_id"]
    ))
    if len(rows) != 40:
        raise RuntimeError("R69 route-length audit expected forty tasks")
    strata = []
    for index in range(4):
        group = rows[index * 10:(index + 1) * 10]
        strata.append({
            "length_stratum": index + 1,
            "tasks": 10,
            "task_ids": [row["task_id"] for row in group],
            "geodesic_length_m": distribution([
                row["geometry_only_maze_geodesic_m"] for row in group
            ]),
            "R55_success_rate": float(np.mean([
                row["R55_success_rate"] for row in group
            ])),
            "direct_CRL_success_rate": float(np.mean([
                row["direct_CRL_success_rate"] for row in group
            ])),
            "R55_minus_direct_CRL": float(np.mean([
                row["R55_minus_direct_CRL"] for row in group
            ])),
        })
    length = np.asarray([
        row["geometry_only_maze_geodesic_m"] for row in rows
    ], np.float64)
    gap = np.asarray([row["R55_minus_direct_CRL"] for row in rows], np.float64)
    return {
        "source": "pinned_existing_R55_hard_panel_logs",
        "tasks": 40,
        "episodes": 160,
        "strata": strata,
        "pearson_length_vs_R55_minus_direct_gap": correlation(length, gap),
        "spearman_length_vs_R55_minus_direct_gap": correlation(
            average_tie_ranks(length), average_tie_ranks(gap)
        ),
        "HIQL_route_length_estimand_identifiable": False,
        "HIQL_limitation": (
            "HIQL has no rollouts on the self-drawn hard panel and its native "
            "aggregate score supplies no route-level outcomes"
        ),
        "rows": rows,
    }


def case_specifications(r55_summary: dict) -> list[dict]:
    cases = []
    for task in sorted(r55_summary["rows"], key=lambda row: int(row["task_id"])):
        for episode in sorted(task["episodes"], key=lambda row: int(row["episode"])):
            cases.append({
                "case": len(cases),
                "task_id": int(task["task_id"]),
                "episode": int(episode["episode"]),
                "reset_seed": int(episode["reset_seed"]),
                "goal_xy": np.asarray(episode["noisy_goal_xy"], np.float32),
                "saved_R55_success": bool(episode["R40"]["success"]),
            })
    if len(cases) != 160:
        raise RuntimeError("R69 expected 160 exact noisy goals")
    return cases


def preflight(args) -> dict:
    protocol, pinned = load_protocol(args.protocol)
    r68_report = json.loads(pinned["R68_report"].read_text())
    r55_summary = json.loads(pinned["R55_summary"].read_text())
    panel = json.loads(pinned["R44_panel"].read_text())
    cases = case_specifications(r55_summary)
    route = route_length_analysis(r55_summary)
    checks = {
        "R68_passed_and_found_endpoint_contribution": (
            r68_report.get("passed") is True
            and r68_report["primary_summary"]["diagnostic_reading"]
            == "endpoint_bias_contributes"
        ),
        "R68_had_no_rollouts": r68_report.get("rollouts_performed") is False,
        "R55_forty_tasks_and_160_episodes": (
            len(r55_summary.get("rows", ())) == 40 and len(cases) == 160
        ),
        "R44_panel_matches_R55_rows": (
            [int(row["task_id"]) for row in panel["tasks"]]
            == [int(row["task_id"]) for row in r55_summary["rows"]]
        ),
        "every_goal_is_finite": bool(np.isfinite(np.stack([
            row["goal_xy"] for row in cases
        ])).all()),
        "exact_table_per_noisy_goal": protocol["corrected_router"][
            "values_recomputed_for_each_noisy_goal"
        ] is True,
        "route_length_uses_existing_logs_only": route["episodes"] == 160,
        "HIQL_route_slope_not_claimed": (
            route["HIQL_route_length_estimand_identifiable"] is False
        ),
        "one_additional_round_maximum_frozen_before_rollout": (
            protocol["predeclared_collection_decision"]["round_stop_rule"]
            .startswith("at_most_one_additional")
        ),
        "native_and_hidden_rows_absent": True,
        "no_training_or_collection": True,
        "task_reward_absent": True,
    }
    payload = {
        "schema_version": 1,
        "audit_revision": REVISION,
        "claim_level": protocol["claim_level"],
        "protocol": str(Path(args.protocol).resolve()),
        "protocol_sha256": sha256(args.protocol),
        "cases": len(cases),
        "route_length": route,
        "collection_decision": protocol["predeclared_collection_decision"],
        "checks": checks,
        "passed": all(checks.values()),
        "native_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / protocol["outputs"]["preflight"], payload)
    atomic_json(args.output / protocol["outputs"]["route_length"], route)
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["passed"]:
        raise RuntimeError(f"R69 preflight failed: {checks}")
    return payload


def solve_corrected_values(
    solver,
    graph,
    bridge_targets: np.ndarray,
    node_fields: np.ndarray,
    evidence: dict[str, np.ndarray],
    sigma: float,
    horizon: int,
    node_batch: int,
    checkpoint_dir: Path,
    checkpoint_token: str,
) -> np.ndarray:
    """R68's exact corrected recursion without unused policy diagnostics."""
    import torch

    fields = torch.as_tensor(
        np.asarray(node_fields, np.float32), dtype=torch.float32,
        device=solver.device,
    )
    cases, nodes = fields.shape
    values = torch.zeros(
        (cases, int(horizon) + 1, nodes), dtype=torch.float32,
        device=solver.device,
    )
    external_features = np.concatenate((
        np.asarray(evidence["starts"][:, :2], np.float64),
        np.asarray(evidence["commands"], np.float64),
    ), axis=1) / float(sigma)
    external_features_t = torch.as_tensor(
        external_features, dtype=torch.float64, device=solver.device
    )
    endpoint = torch.as_tensor(
        np.asarray(evidence["endpoint_node"], np.int64),
        dtype=torch.long, device=solver.device,
    )
    represented_alive = torch.as_tensor(
        np.asarray(evidence["endpoint_valid"] & evidence["endpoint_alive"], bool),
        dtype=torch.bool, device=solver.device,
    )
    node_xy = torch.as_tensor(
        np.asarray(graph.nodes[:, :2], np.float64),
        dtype=torch.float64, device=solver.device,
    )
    target_index = torch.as_tensor(
        np.asarray(bridge_targets, np.int64),
        dtype=torch.long, device=solver.device,
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for remaining in range(1, int(horizon) + 1):
            checkpoint = checkpoint_dir / f"layer_{remaining:02d}.npz"
            if checkpoint.is_file():
                with np.load(checkpoint, allow_pickle=False) as stored:
                    token = str(stored["checkpoint_token"].item())
                    saved = np.asarray(stored["value"], np.float32)
                if token != checkpoint_token or saved.shape != (cases, nodes):
                    raise RuntimeError("R69 saved layer changed contract")
                values[:, remaining] = torch.as_tensor(
                    saved, dtype=torch.float32, device=solver.device
                )
                print(
                    f"R69 resumed {checkpoint_dir.name} "
                    f"layer={remaining}/{horizon}", flush=True,
                )
                continue
            previous = values[:, remaining - 1]
            endpoint_value = fields[:, endpoint] + (
                1.0 - fields[:, endpoint]
            ) * previous[:, endpoint]
            endpoint_value = endpoint_value.T.to(torch.float64)
            endpoint_value = torch.where(
                represented_alive[:, None], endpoint_value,
                torch.zeros_like(endpoint_value),
            )
            bridge_best = torch.zeros(
                (cases, nodes), dtype=torch.float32, device=solver.device
            )
            for begin in range(0, nodes, int(node_batch)):
                stop = min(begin + int(node_batch), nodes)
                count = stop - begin
                commands = target_index[begin:stop]
                source_xy = node_xy[begin:stop, None].expand(-1, 128, -1)
                command_xy = node_xy[commands]
                features = torch.cat((source_xy, command_xy), dim=2).reshape(
                    count * 128, 4
                ) / float(sigma)
                index = solver.bridge_index[:, begin:stop]
                mass = solver.bridge_mass[:, begin:stop]
                priors = []
                for case in range(cases):
                    continuation = fields[case][index] + (
                        1.0 - fields[case][index]
                    ) * previous[case][index]
                    priors.append((mass * continuation).sum(dim=-1).reshape(
                        int(solver.members), -1
                    ))
                prior = torch.stack(priors)
                posterior, _support = r68.kernel_prior_one(
                    features, external_features_t, endpoint_value,
                    prior.to(torch.float64),
                )
                bridge_best[:, begin:stop] = (
                    posterior.amin(dim=1).to(torch.float32)
                    .reshape(cases, count, 128).amax(dim=2)
                )
                if begin == 0 or stop == nodes or begin % (node_batch * 100) == 0:
                    print(
                        f"R69 {checkpoint_dir.name} layer={remaining}/{horizon} "
                        f"nodes={stop}/{nodes}", flush=True,
                    )
            recorded = r68._scatter_recorded_max(
                solver, r68._recorded_member_q(solver, fields, previous)
            )
            values[:, remaining] = torch.maximum(
                bridge_best, recorded
            ).clamp_(0.0, 1.0)
            saved = values[:, remaining].detach().cpu().numpy()
            r39.atomic_npz(
                checkpoint,
                checkpoint_token=np.asarray(checkpoint_token),
                value=saved,
            )
            print(
                f"R69 checkpointed {checkpoint_dir.name} "
                f"layer={remaining}/{horizon}", flush=True,
            )
    return values.detach().cpu().numpy()


def load_correction_runtime(args, protocol: dict, pinned: dict[str, Path]):
    r60_protocol, r60_pinned = r60.load_contract(pinned["R60_protocol"])
    del r60_protocol
    evidence = r60.load_external_evidence(r60_pinned)
    runtime_args = SimpleNamespace(
        preparation=args.preparation,
        preparation_protocol=args.preparation_protocol,
        preparation_seed=0,
        device="cpu",
    )
    _artifact, graph, targets, unused_model, summary = r54.runtime_artifacts(
        runtime_args
    )
    del unused_model
    arrays = r54.load_transitions(args.preparation, graph)
    bridge_index, bridge_mass, recorded_index, recorded_mass, alive, report = arrays
    solver = TorchStochasticFirstArrival(
        bridge_index, bridge_mass, recorded_index, recorded_mass,
        graph.source_index, graph.endpoint_index, alive,
        graph.edge_reliability, args.device,
    )
    alias = LandingAlias(
        graph.nodes[:, :2], float(report["landing_alias_radius_m"])
    )
    r60.prepare_external_outcomes(
        evidence, alias, quaternion_uprightness
    )
    return graph, targets, solver, evidence["pooled"], summary


def precompute(args) -> dict:
    protocol, pinned = load_protocol(args.protocol)
    preflight(args)
    if args.device != "cuda":
        raise RuntimeError("R69 exact all-action tables require CUDA")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("R69 requested unavailable CUDA")
    summary = json.loads(pinned["R55_summary"].read_text())
    cases = case_specifications(summary)
    graph, targets, solver, evidence, preparation = load_correction_runtime(
        args, protocol, pinned
    )
    sigma = float(preparation["landing_sigma_m"])
    fields = np.stack([
        r60.node_field(graph.nodes[:, :2], row["goal_xy"], sigma)
        for row in cases
    ])
    settings = protocol["computational_settings"]
    case_batch = int(settings["case_batch"])
    node_batch = int(settings["node_batch"])
    table_root = args.output / protocol["outputs"]["tables"]
    table_root.mkdir(parents=True, exist_ok=True)
    records = []
    protocol_hash = sha256(args.protocol)
    for begin in range(0, len(cases), case_batch):
        stop = min(begin + case_batch, len(cases))
        table = table_root / f"cases_{begin:03d}_{stop:03d}.npz"
        expected_key = np.asarray([
            [row["task_id"], row["episode"]] for row in cases[begin:stop]
        ], np.int16)
        expected_goal = np.stack([
            row["goal_xy"] for row in cases[begin:stop]
        ]).astype(np.float32)
        token = f"{protocol_hash}:cases:{begin}:{stop}"
        if table.is_file():
            with np.load(table, allow_pickle=False) as stored:
                valid = (
                    str(stored["checkpoint_token"].item()) == token
                    and np.array_equal(stored["task_episode"], expected_key)
                    and np.array_equal(stored["goal_xy"], expected_goal)
                    and stored["corrected_values"].shape
                    == (stop - begin, 11, graph.node_count)
                )
            if not valid:
                raise RuntimeError(f"R69 saved table changed contract: {table}")
        else:
            corrected = solve_corrected_values(
                solver, graph, targets, fields[begin:stop], evidence,
                sigma, 10, node_batch,
                table_root / f"layers_{begin:03d}_{stop:03d}", token,
            )
            r39.atomic_npz(
                table,
                checkpoint_token=np.asarray(token),
                task_episode=expected_key,
                reset_seed=np.asarray([
                    row["reset_seed"] for row in cases[begin:stop]
                ], np.int64),
                goal_xy=expected_goal,
                corrected_values=corrected.astype(np.float32),
            )
            del corrected
            gc.collect()
            torch.cuda.empty_cache()
        records.append({
            "begin": begin,
            "stop": stop,
            "cases": stop - begin,
            "file": table.name,
            "sha256": sha256(table),
        })
        print(f"R69 tables cases={stop}/160", flush=True)
    manifest = {
        "schema_version": 1,
        "audit_revision": REVISION,
        "protocol": str(Path(args.protocol).resolve()),
        "protocol_sha256": protocol_hash,
        "cases": len(cases),
        "roadmap_nodes": int(graph.node_count),
        "horizon_commands": 10,
        "landing_sigma_m": sigma,
        "external_evidence_rows": int(len(evidence["commands"])),
        "support_cutoff": None,
        "top_k_cutoff": None,
        "tables": records,
        "passed": len(records) == 10 and sum(row["cases"] for row in records) == 160,
        "training_performed": False,
        "collection_performed": False,
        "rollouts_performed": False,
        "native_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
    }
    manifest_path = args.output / protocol["outputs"]["table_manifest"]
    atomic_json(manifest_path, manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    if not manifest["passed"]:
        raise RuntimeError("R69 table manifest failed")
    return manifest


class CorrectedValuePlanner(r55.ExactTargetCandidatePlanner):
    """R55 whose global continuation table may be supplied by R68."""

    planner_name = "R69_R68-corrected_R55_upper-bound_router"

    def set_corrected_case(self, values: np.ndarray | None, goal: np.ndarray | None):
        self._r69_values = None if values is None else np.asarray(values, np.float32)
        self._r69_goal = None if goal is None else np.asarray(goal, np.float32).reshape(2)

    def _set_goal(self, fields):
        if self._r69_values is None or not fields.contacted:
            return super()._set_goal(fields)
        if not hasattr(fields, "goal"):
            raise RuntimeError("R69 corrected table requires a supplied goal")
        goal = np.asarray(fields.goal, np.float32).reshape(2)
        if not np.array_equal(goal, self._r69_goal):
            raise RuntimeError("R69 corrected table goal differs from reset goal")
        self.acquisition_active = False
        self.node_field = np.clip(
            fields.field(self.graph.nodes[:, :2]), 0.0, 1.0
        ).astype(np.float32)
        if self._r69_values.shape != (int(self.horizon) + 1, self.graph.node_count):
            raise RuntimeError("R69 corrected value table has another shape")
        self.values = self._r69_values.copy()
        self.coverage = [{
            "remaining": remaining,
            "positive_nodes": int(np.sum(self.values[remaining] > 0.0)),
            "positive_fraction": float(np.mean(self.values[remaining] > 0.0)),
            "meaningful_nodes": int(np.sum(self.values[remaining] > 1e-6)),
            "meaningful_fraction": float(np.mean(self.values[remaining] > 1e-6)),
            "minimum": float(self.values[remaining].min(initial=0.0)),
            "maximum": float(self.values[remaining].max(initial=0.0)),
        } for remaining in range(1, int(self.horizon) + 1)]
        self.goal_key = ("R69_corrected", *goal.tolist())


class MonitoredEnvironment:
    def __init__(self, base):
        self.base = base
        self.reset_monitor()

    def __getattr__(self, name):
        return getattr(self.base, name)

    def reset_monitor(self):
        self.commands = []

    def execute(self, executor, state, command):
        trajectory = self.base.execute(executor, state, command)
        upright = quaternion_uprightness(
            np.asarray(trajectory[1:, 3:7], np.float32)
        )
        inverted = np.flatnonzero(upright <= 0.0)
        self.commands.append({
            "inverted": bool(len(inverted)),
            "first_inverted_primitive_step": (
                int(inverted[0]) + 1 if len(inverted) else None
            ),
            "minimum_uprightness": float(upright.min(initial=1.0)),
        })
        return trajectory


def load_rollout_runtime(args, protocol: dict):
    r55_protocol = r55.load_protocol(args.r55_protocol)
    planner, executor, raw_env, summary = r44.r36.r29.load_runtime(
        args, r55_protocol,
        planner_class=CorrectedValuePlanner,
        method_revision=r55.REVISION,
        planner_name=CorrectedValuePlanner.planner_name,
    )
    arrays = r54.load_transitions(args.preparation, planner.graph)
    bridge_index, bridge_mass, recorded_index, recorded_mass, alive, report = arrays
    solver = TorchStochasticFirstArrival(
        bridge_index, bridge_mass, recorded_index, recorded_mass,
        planner.graph.source_index, planner.graph.endpoint_index, alive,
        planner.graph.edge_reliability, args.device,
    )
    planner.configure_stochastic_solver(
        solver,
        LandingAlias(
            planner.graph.nodes[:, :2], float(report["landing_alias_radius_m"])
        ),
        report,
    )
    planner.set_corrected_case(None, None)
    return planner, executor, MonitoredEnvironment(raw_env), summary


class TableStore:
    def __init__(self, root: Path, manifest: dict):
        self.root = root
        self.records = manifest["tables"]
        self.cached_file = None
        self.cached = {}

    def get(self, task_id: int, episode: int) -> tuple[np.ndarray, np.ndarray]:
        case = 4 * int(task_id) + int(episode)
        record = next(
            row for row in self.records if int(row["begin"]) <= case < int(row["stop"])
        )
        path = self.root / record["file"]
        if sha256(path) != record["sha256"]:
            raise RuntimeError("R69 table hash changed")
        if self.cached_file != path:
            with np.load(path, allow_pickle=False) as stored:
                self.cached = {
                    "keys": np.asarray(stored["task_episode"], np.int16),
                    "goals": np.asarray(stored["goal_xy"], np.float32),
                    "values": np.asarray(stored["corrected_values"], np.float32),
                }
            self.cached_file = path
        matches = np.flatnonzero(np.all(
            self.cached["keys"] == np.asarray([task_id, episode])[None], axis=1
        ))
        if len(matches) != 1:
            raise RuntimeError("R69 corrected table key is not unique")
        index = int(matches[0])
        return self.cached["values"][index], self.cached["goals"][index]


def routed_with_monitor(
    hard_protocol, planner, executor, env, geodesic, state, goal, seed,
    values: np.ndarray | None,
) -> dict:
    env.reset_monitor()
    planner.set_corrected_case(values, goal if values is not None else None)
    routed = r44.routed_episode_from_reset(
        hard_protocol, planner, executor, env, geodesic, state, goal, seed
    )
    routed["controller"] = (
        CorrectedValuePlanner.planner_name
        if values is not None else r55.ExactTargetCandidatePlanner.planner_name
    )
    routed["target_candidate_rows"] = list(planner.target_candidate_rows)
    inverted_commands = [
        index for index, row in enumerate(env.commands) if row["inverted"]
    ]
    routed.update({
        "inverted_during_episode": bool(inverted_commands),
        "first_inverted_command_index": (
            inverted_commands[0] if inverted_commands else None
        ),
        "inversion_by_command": list(env.commands),
    })
    return routed


def collection_decision(protocol: dict, paired: dict, corrected, baseline) -> dict:
    net = int(paired["R68_corrected_only"] - paired["R55_only"])
    corrected_flips = int(sum(
        row["R68_corrected"]["inverted_during_episode"] for row in corrected
    ))
    baseline_flips = int(sum(
        row["R55"]["inverted_during_episode"] for row in baseline
    ))
    success_clear = net >= 8
    flip_clear = (
        baseline_flips > 0
        and corrected_flips <= 0.75 * baseline_flips
        and corrected_flips <= baseline_flips - 2
    )
    collect = bool(success_clear and flip_clear)
    frozen = protocol["predeclared_collection_decision"]
    return {
        "paired_net_success_gain_episodes": net,
        "paired_net_success_gain_fraction": float(net / 160.0),
        "R68_corrected_inversion_episodes": corrected_flips,
        "R55_inversion_episodes": baseline_flips,
        "success_improvement_is_clear": bool(success_clear),
        "flip_improvement_is_clear": bool(flip_clear),
        "collect_one_12000_command_round": collect,
        "decision": frozen["if_collect"] if collect else frozen["if_not_collect"],
        "round_stop_rule": frozen["round_stop_rule"],
    }


def evaluate(args) -> dict:
    protocol, pinned = load_protocol(args.protocol)
    preflight_report = preflight(args)
    manifest_path = args.output / protocol["outputs"]["table_manifest"]
    if not manifest_path.is_file():
        raise FileNotFoundError("run R69 precompute before its rollouts")
    manifest = json.loads(manifest_path.read_text())
    if not (
        manifest.get("passed") is True
        and manifest.get("protocol_sha256") == sha256(args.protocol)
        and int(manifest.get("cases", 0)) == 160
    ):
        raise RuntimeError("R69 table manifest changed")
    summary_path = args.output / protocol["outputs"]["summary"]
    if summary_path.is_file():
        saved = json.loads(summary_path.read_text())
        if saved.get("evaluation_revision") != REVISION:
            raise RuntimeError("saved R69 summary has another revision")
        print(json.dumps(saved, indent=2, sort_keys=True))
        return saved
    hard_protocol = r44.load_protocol(args.r44_protocol)
    panel = json.loads(pinned["R44_panel"].read_text())
    saved_r55 = json.loads(pinned["R55_summary"].read_text())
    saved_map = {
        (int(task["task_id"]), int(episode["episode"])): episode
        for task in saved_r55["rows"] for episode in task["episodes"]
    }
    planner, executor, env, _summary = load_rollout_runtime(args, protocol)
    geodesic = r44.r37.r34.MazeVisibilityGeodesic(env.native)
    tables = TableStore(
        args.output / protocol["outputs"]["tables"], manifest
    )
    rows = []
    rollout_root = args.output / protocol["outputs"]["rollouts"]
    rollout_root.mkdir(parents=True, exist_ok=True)
    try:
        for task in panel["tasks"]:
            task_id = int(task["task_id"])
            task_path = rollout_root / f"task_{task_id:03d}.json"
            if task_path.is_file():
                row = json.loads(task_path.read_text())
                if row.get("evaluation_revision") != REVISION:
                    raise RuntimeError("saved R69 task has another revision")
                rows.append(row)
                continue
            episodes = []
            for episode in range(4):
                seed = r44.r37.reset_seed(
                    int(hard_protocol["execution"]["evaluation_seed"]),
                    task_id, episode,
                )
                corrected_values, table_goal = tables.get(task_id, episode)
                corrected_state, corrected_goal = r44.reset_self_drawn_task(
                    env, task, seed
                )
                if not np.array_equal(corrected_goal, table_goal):
                    raise RuntimeError("R69 reset goal differs from pinned R55 goal")
                corrected = routed_with_monitor(
                    hard_protocol, planner, executor, env, geodesic,
                    corrected_state, corrected_goal, seed, corrected_values,
                )
                baseline_state, baseline_goal = r44.reset_self_drawn_task(
                    env, task, seed
                )
                baseline = routed_with_monitor(
                    hard_protocol, planner, executor, env, geodesic,
                    baseline_state, baseline_goal, seed, None,
                )
                if not (
                    np.array_equal(corrected_state, baseline_state)
                    and np.array_equal(corrected_goal, baseline_goal)
                ):
                    raise RuntimeError("R69 paired reset changed")
                saved = saved_map[(task_id, episode)]
                episodes.append({
                    "episode": episode,
                    "reset_seed": seed,
                    "initial_states_match": True,
                    "noisy_goals_match": True,
                    "noisy_start_xy": corrected_state[:2].astype(float).tolist(),
                    "noisy_goal_xy": corrected_goal.astype(float).tolist(),
                    "R68_corrected": corrected,
                    "R55": baseline,
                    "saved_R55_success": bool(saved["R40"]["success"]),
                    "R55_replay_matches_saved": bool(
                        baseline["success"] == bool(saved["R40"]["success"])
                    ),
                })
            paired = paired_counts(episodes, "R68_corrected", "R55")
            row = {
                "schema_version": 1,
                "evaluation_revision": REVISION,
                **task,
                "episodes": episodes,
                "paired_summary": paired,
            }
            atomic_json(task_path, row)
            rows.append(row)
            print(
                f"R69 task={task_id + 1}/40 "
                f"corrected={paired['R68_corrected_success_rate']:.3f} "
                f"R55={paired['R55_success_rate']:.3f}", flush=True,
            )
    finally:
        env.close()
    episodes = [episode for task in rows for episode in task["episodes"]]
    paired = paired_counts(episodes, "R68_corrected", "R55")
    corrected_view = [{"R68_corrected": row["R68_corrected"]} for row in episodes]
    baseline_view = [{"R55": row["R55"]} for row in episodes]
    decision = collection_decision(
        protocol, paired, corrected_view, baseline_view
    )
    checks = {
        "preflight_passed": preflight_report["passed"] is True,
        "table_manifest_passed": manifest["passed"] is True,
        "forty_tasks_and_160_paired_episodes": (
            len(rows) == 40 and len(episodes) == 160
        ),
        "every_reset_is_paired": all(
            row["initial_states_match"] and row["noisy_goals_match"]
            for row in episodes
        ),
        "unchanged_R55_replay_matches_saved_outcomes": all(
            row["R55_replay_matches_saved"] for row in episodes
        ),
        "all_corrected_values_are_probabilities": all(
            0.0 <= row["R68_corrected"]["value_table_minimum"] <= 1.0
            and 0.0 <= row["R68_corrected"]["value_table_maximum"] <= 1.0 + 1e-6
            for row in episodes
        ),
        "native_and_hidden_rows_absent": True,
        "no_training_or_collection": True,
        "task_reward_absent": True,
    }
    payload = {
        "schema_version": 1,
        "evaluation_revision": REVISION,
        "claim_level": protocol["claim_level"],
        "protocol": str(Path(args.protocol).resolve()),
        "protocol_sha256": sha256(args.protocol),
        "table_manifest": str(manifest_path.resolve()),
        "table_manifest_sha256": sha256(manifest_path),
        "tasks": len(rows),
        "episodes_per_task": 4,
        "paired_episodes": len(episodes),
        "paired_summary": paired,
        "flip_summary": {
            "R68_corrected_inversion_episodes": int(sum(
                row["R68_corrected"]["inverted_during_episode"]
                for row in episodes
            )),
            "R55_inversion_episodes": int(sum(
                row["R55"]["inverted_during_episode"] for row in episodes
            )),
            "R68_corrected_failed_inversion_episodes": int(sum(
                row["R68_corrected"]["inverted_during_episode"]
                and not row["R68_corrected"]["success"] for row in episodes
            )),
            "R55_failed_inversion_episodes": int(sum(
                row["R55"]["inverted_during_episode"]
                and not row["R55"]["success"] for row in episodes
            )),
        },
        "progress_per_100_steps_m": {
            "R68_corrected": float(np.mean([
                row["R68_corrected"]["geodesic_progress_per_100_steps_m"]
                for row in episodes
            ])),
            "R55": float(np.mean([
                row["R55"]["geodesic_progress_per_100_steps_m"]
                for row in episodes
            ])),
        },
        "route_length": preflight_report["route_length"],
        "collection_decision": decision,
        "checks": checks,
        "passed": all(checks.values()),
        "training_performed": False,
        "collection_performed": False,
        "native_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
        "rows": rows,
    }
    atomic_json(summary_path, payload)
    print(json.dumps({
        "paired_summary": paired,
        "flip_summary": payload["flip_summary"],
        "progress_per_100_steps_m": payload["progress_per_100_steps_m"],
        "collection_decision": decision,
        "passed": payload["passed"],
    }, indent=2, sort_keys=True))
    if not payload["passed"]:
        raise RuntimeError(f"R69 rollout audit failed: {checks}")
    return payload


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("phase", choices=("preflight", "precompute", "evaluate"))
    value.add_argument("--protocol", type=Path, default=PROTOCOL)
    value.add_argument("--r55-protocol", type=Path, required=True)
    value.add_argument("--r44-protocol", type=Path, required=True)
    value.add_argument("--preparation", type=Path, required=True)
    value.add_argument("--preparation-protocol", type=Path, required=True)
    value.add_argument("--preparation-seed", type=int, default=0)
    value.add_argument("--executor-freeze", type=Path, required=True)
    value.add_argument("--train-dataset", type=Path, required=True)
    value.add_argument("--validation-dataset", type=Path, required=True)
    value.add_argument("--output", type=Path, required=True)
    value.add_argument("--device", default="cuda")
    return value


def main() -> None:
    args = parser().parse_args()
    if args.phase == "preflight":
        preflight(args)
    elif args.phase == "precompute":
        precompute(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
