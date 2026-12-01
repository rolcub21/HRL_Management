"""R67: cross-member double estimation and matched direct-target evidence.

R65 localized broad positive error in recursively maximized model bridges and
R66 found that within-episode member reweighting did not reverse any primary
comparison.  R67 therefore separates action selection from action evaluation
at every Bellman layer.  Independently, it audits whether the saved direct
target trajectory ever visits a state close enough to an R58 root to provide
descriptive evidence about the target side of the comparison.

This is an offline, outcome-conditioned diagnostic.  It performs no rollout,
training, model update, or deployed planner change.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = Path(__file__).with_name(
    "R55_DOUBLE_ESTIMATION_TARGET_PROTOCOL_R67.json"
)
REVISION = "tfsn_ogbench_antmaze_large_r55_double_estimation_target_r67"


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def atomic_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def distribution(values) -> dict:
    row = np.asarray(values, np.float64).reshape(-1)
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
    protocol = json.loads(path.read_text())
    expected = {
        "protocol_id": REVISION,
        "schema_version": 1,
        "model_parameters_changed": False,
        "planner_choices_changed": False,
        "training_performed": False,
        "rollouts_performed": False,
        "native_task_rows_loaded": False,
        "native_task_coordinates_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
    }
    for key, value in expected.items():
        if protocol.get(key) != value:
            raise RuntimeError(f"R67 protocol has another {key}")
    if protocol.get("acceptance_gate", "missing") is not None:
        raise RuntimeError("R67 must remain a no-performance-gate diagnostic")
    pinned = {}
    for key, record in protocol["pinned_inputs"].items():
        target = resolve(record["path"])
        if not target.is_file() or sha256(target) != record["sha256"]:
            raise RuntimeError(f"R67 pinned input changed: {key}")
        pinned[key] = target
    return protocol, pinned


def _member_action_values(solver, contact, previous, member: int):
    """Bridge and recorded-edge Q for one member and one scalar table."""
    endpoint = solver._endpoint_value(
        contact, previous, solver.bridge_index[int(member)]
    )
    bridge = (solver.bridge_mass[int(member)] * endpoint).sum(dim=-1)
    empirical = solver._endpoint_value(
        contact, previous, solver.recorded_endpoint
    ) * solver.recorded_endpoint_alive
    model_endpoint = solver._endpoint_value(
        contact, previous, solver.recorded_index[int(member)]
    )
    model = (
        solver.recorded_mass[int(member)] * model_endpoint
    ).sum(dim=-1)
    recorded = solver.recorded_reliability * empirical + (
        1.0 - solver.recorded_reliability
    ) * model
    return bridge, recorded


def cross_evaluated_layer(
    solver,
    contact: torch.Tensor,
    previous: torch.Tensor,
    selector: int,
    evaluator: int,
) -> torch.Tensor:
    """Select with one member, evaluate with another at every source node.

    Exact selector ties are retained and assigned the minimum evaluator value.
    That is ordering-free, conservative, and does not invent a probability over
    tied actions.
    """
    select_bridge, select_recorded = _member_action_values(
        solver, contact, previous, selector
    )
    eval_bridge, eval_recorded = _member_action_values(
        solver, contact, previous, evaluator
    )
    node_max = select_bridge.amax(dim=1)
    node_max.scatter_reduce_(
        0, solver.recorded_source, select_recorded,
        reduce="amax", include_self=True,
    )
    infinity = torch.full_like(eval_bridge, float("inf"))
    tied_bridge_eval = torch.where(
        select_bridge == node_max[:, None], eval_bridge, infinity
    ).amin(dim=1)
    tied_recorded_eval = torch.where(
        select_recorded == node_max[solver.recorded_source],
        eval_recorded,
        torch.full_like(eval_recorded, float("inf")),
    )
    tied_bridge_eval.scatter_reduce_(
        0, solver.recorded_source, tied_recorded_eval,
        reduce="amin", include_self=True,
    )
    if not torch.isfinite(tied_bridge_eval).all():
        raise RuntimeError("R67 found a node without a selector maximizer")
    return tied_bridge_eval.clamp_(0.0, 1.0)


def solve_double_estimation(solver, node_field: np.ndarray, horizon: int):
    """Return all ordered selector/evaluator cross-estimated value tables."""
    if int(solver.members) < 2:
        raise ValueError("R67 requires at least two ensemble members")
    contact = torch.as_tensor(
        np.asarray(node_field, np.float32),
        dtype=torch.float32,
        device=solver.device,
    )
    if tuple(contact.shape) != (int(solver.node_count),):
        raise ValueError("R67 contact field has another shape")
    pairs = [
        (selector, evaluator)
        for selector in range(int(solver.members))
        for evaluator in range(int(solver.members))
        if selector != evaluator
    ]
    layers = torch.zeros(
        (len(pairs), int(horizon) + 1, int(solver.node_count)),
        dtype=torch.float32,
        device=solver.device,
    )
    with torch.inference_mode():
        for pair_index, (selector, evaluator) in enumerate(pairs):
            for remaining in range(1, int(horizon) + 1):
                layers[pair_index, remaining] = cross_evaluated_layer(
                    solver,
                    contact,
                    layers[pair_index, remaining - 1],
                    selector,
                    evaluator,
                )
    return pairs, layers.detach().cpu().numpy().astype(np.float32, copy=False)


def candidate_evaluator_score(
    case: int,
    slot: int,
    local_candidate: int,
    global_candidate: int,
    evaluator: int,
    continuation: np.ndarray,
    artifact: dict[str, np.ndarray],
    report_row: dict,
) -> float:
    """Value one saved root command with one evaluator and cross-fit table."""
    live = artifact["component_live_mass"][case, slot, evaluator]
    contact = artifact["component_contact_field"][case, slot, evaluator]
    nodes = artifact["component_alias_node"][case, slot, evaluator]
    prior = float(np.sum(
        live * (1.0 - contact) * continuation[nodes]
    ))
    numerator = prior
    denominator = 1.0
    source = report_row["first_flip"]["continuation_source"]
    for evidence in source["online_evidence"]:
        similarity = float(
            evidence["similarity_by_candidate"][local_candidate]
        )
        denominator += similarity
        represented_alive = bool(
            evidence["represented"] and evidence["alive"]
        )
        observed = 0.0
        if represented_alive:
            node = int(evidence["aliased_node"])
            observed = (
                (1.0 - float(evidence["contact_field"]))
                * float(continuation[node])
            )
        numerator += similarity * observed
    immediate = float(
        artifact["candidate_corrected_immediate"][
            global_candidate, evaluator
        ]
    )
    return float(np.clip(immediate + numerator / denominator, 0.0, 1.0))


def double_reading(reductions: int, reversals: int) -> str:
    if reversals >= 7:
        return "double_estimation_sufficient_for_saved_pairwise_comparisons"
    if reductions >= 6:
        return "double_estimation_contributes_but_is_not_sufficient"
    return "double_estimation_not_supported"


def direct_target_match(
    case: int,
    root_state: np.ndarray,
    original_target_score: float,
    sigma: float,
    task_id: int,
    episode: int,
    direct: dict[str, np.ndarray],
) -> dict:
    mask = (
        (direct["task_id"] == int(task_id))
        & (direct["episode"] == int(episode))
    )
    indices = np.flatnonzero(mask)
    if not len(indices):
        raise RuntimeError("R67 direct trajectory lacks a root episode")
    distance = np.linalg.norm(
        direct["start_state"][indices, :2]
        - np.asarray(root_state, np.float32)[:2],
        axis=1,
    )
    selected = int(indices[int(np.argmin(distance))])
    command_index = int(direct["command_index"][selected])
    suffix = indices[
        direct["command_index"][indices] >= command_index
    ]
    suffix_success = bool(np.any(direct["actual_any_point_contact"][suffix]))
    match_distance = float(np.min(distance))
    eligible = match_distance <= float(sigma)
    return {
        "case": int(case),
        "task_id": int(task_id),
        "episode": int(episode),
        "matched_direct_command_index": command_index,
        "root_to_direct_start_XY_m": match_distance,
        "root_to_direct_start_in_landing_sigma": match_distance / float(sigma),
        "proximity_eligible": bool(eligible),
        "matched_command_target_progress_m": float(
            direct["actual_target_progress_m"][selected]
        ),
        "matched_command_endpoint_target_distance_m": float(
            direct["actual_endpoint_target_distance_m"][selected]
        ),
        "matched_command_endpoint_alive": bool(
            direct["actual_endpoint_alive"][selected]
        ),
        "matched_command_any_point_contact": bool(
            direct["actual_any_point_contact"][selected]
        ),
        "direct_target_suffix_success": suffix_success,
        "original_predicted_target_value": float(original_target_score),
        "suffix_success_minus_predicted_target_value": (
            float(suffix_success) - float(original_target_score)
        ),
    }


def preflight(args: argparse.Namespace) -> dict:
    protocol, pinned = load_protocol(args.protocol)
    reports = {
        key: json.loads(pinned[key].read_text())
        for key in ("R57_report", "R59_report", "R65_report", "R66_report")
    }
    with np.load(pinned["R58_artifact"], allow_pickle=False) as stored:
        r58_count = len(stored["task_id"])
        full_states = stored["decision_state_29d"].shape[1]
    with np.load(pinned["R59_artifact"], allow_pickle=False) as stored:
        r59_count = len(stored["task_id"])
    with np.load(pinned["R57_commands"], allow_pickle=False) as stored:
        direct_rows = len(stored["task_id"])
        direct_states = stored["start_state"].shape[1]
    r59_protocol = json.loads(pinned["R59_protocol"].read_text())
    checks = {
        "all_pins_match": True,
        "parent_reports_passed": all(row.get("passed") for row in reports.values()),
        "same_nine_R58_R59_roots": r58_count == r59_count == 9,
        "eight_primary_roots_declared": len(
            r59_protocol["primary_continuation_dominant_episode_keys"]
        ) == 8,
        "full_states_are_29D": full_states == direct_states == 29,
        "direct_target_evidence_is_nonempty": direct_rows > 0,
        "all_six_ordered_member_pairs_declared": protocol[
            "double_estimation"
        ]["ordered_selector_evaluator_pairs"].startswith("all_six"),
        "no_acceptance_gate": protocol["acceptance_gate"] is None,
        "no_rollout_training_model_or_planner_change": not any((
            protocol["rollouts_performed"], protocol["training_performed"],
            protocol["model_parameters_changed"],
            protocol["planner_choices_changed"],
        )),
        "native_and_sealed_rows_absent": not any((
            protocol["native_task_rows_loaded"],
            protocol["native_task_coordinates_loaded"],
            protocol["sealed_hidden_goal_panel_loaded"],
        )),
        "task_reward_absent": not protocol["task_reward_used"],
    }
    payload = {
        "schema_version": 1,
        "audit_revision": REVISION,
        "claim_level": protocol["claim_level"],
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256(args.protocol),
        "checks": checks,
        "passed": all(checks.values()),
        "native_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / protocol["outputs"]["preflight"], payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["passed"]:
        raise RuntimeError(f"R67 preflight failed: {checks}")
    return payload


def run(args: argparse.Namespace) -> dict:
    report_path = args.output / "report.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text())
        print(json.dumps({**report, "resumed": True}, indent=2, sort_keys=True))
        return report
    preflight_report = preflight(args)
    protocol, pinned = load_protocol(args.protocol)
    if args.device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("R67 exact full-graph double estimation requires CUDA")
    r59_report = json.loads(pinned["R59_report"].read_text())
    r59_protocol = json.loads(pinned["R59_protocol"].read_text())
    r57_report = json.loads(pinned["R57_report"].read_text())
    primary_keys = {
        tuple(map(int, row))
        for row in r59_protocol["primary_continuation_dominant_episode_keys"]
    }
    with np.load(pinned["R59_artifact"], allow_pickle=False) as stored:
        r59_artifact = {key: stored[key] for key in stored.files}
    with np.load(pinned["R58_artifact"], allow_pickle=False) as stored:
        r58_artifact = {key: stored[key] for key in stored.files}
    with np.load(pinned["R57_commands"], allow_pickle=False) as stored:
        direct = {key: stored[key] for key in stored.files}

    from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
        posture_density_router_r54 as r54,
    )
    from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
        r55_bridge_lineage_r60 as r60,
    )
    from projects.tfsn_consequence_value_iteration.shared.stochastic_landing_backup import (
        TorchStochasticFirstArrival,
    )

    runtime_args = SimpleNamespace(
        preparation=args.preparation,
        preparation_protocol=args.preparation_protocol,
        preparation_seed=0,
        device="cpu",
    )
    _runtime, graph, _targets, unused_model, summary = r54.runtime_artifacts(
        runtime_args
    )
    del unused_model
    (
        bridge_index, bridge_mass, recorded_index, recorded_mass,
        recorded_alive, _transition_report,
    ) = r54.load_transitions(args.preparation, graph)
    solver = TorchStochasticFirstArrival(
        bridge_index, bridge_mass, recorded_index, recorded_mass,
        graph.source_index, graph.endpoint_index, recorded_alive,
        graph.edge_reliability, args.device,
    )
    sigma = float(summary["landing_sigma_m"])
    if not np.isclose(sigma, float(r57_report["landing_sigma_m"]), rtol=0.1):
        raise RuntimeError("R67 R57 and runtime landing scales disagree")

    rows = []
    target_rows = []
    for case, report_row in enumerate(r59_report["rows"]):
        first_flip = report_row["first_flip"]
        remaining = int(first_flip["remaining_horizon_commands"])
        root_layer = remaining - 1
        horizon = int(first_flip["command_index"]) + remaining
        goal = np.asarray(
            first_flip["continuation_source"]["target"]["command_xy"],
            np.float32,
        )
        contact = r60.node_field(graph.nodes[:, :2], goal, sigma)
        pairs, tables = solve_double_estimation(solver, contact, horizon)

        begin = int(r59_artifact["candidate_offsets"][case])
        stop = int(r59_artifact["candidate_offsets"][case + 1])
        selected_local = int(np.flatnonzero(
            r59_artifact["candidate_selected"][begin:stop]
        )[0])
        target_local = int(np.flatnonzero(
            r59_artifact["candidate_exact_target"][begin:stop]
        )[0])
        selected_global = begin + selected_local
        target_global = begin + target_local
        original_selected = float(np.min(
            r59_artifact["candidate_corrected_Q"][selected_global, 0]
        ))
        original_target = float(np.min(
            r59_artifact["candidate_corrected_Q"][target_global, 0]
        ))
        selected_pair, target_pair = [], []
        for pair_index, (_selector, evaluator) in enumerate(pairs):
            table = tables[pair_index, root_layer]
            selected_pair.append(candidate_evaluator_score(
                case, 0, selected_local, selected_global, evaluator,
                table, r59_artifact, report_row,
            ))
            target_pair.append(candidate_evaluator_score(
                case, 1, target_local, target_global, evaluator,
                table, r59_artifact, report_row,
            ))
        selected_pair = np.asarray(selected_pair, np.float64)
        target_pair = np.asarray(target_pair, np.float64)
        pair_gap = selected_pair - target_pair
        key = (int(report_row["task_id"]), int(report_row["episode"]))
        row = {
            "case": int(case),
            "task_id": key[0],
            "episode": key[1],
            "primary_continuation_dominant": key in primary_keys,
            "command_index": int(first_flip["command_index"]),
            "remaining_horizon_commands": remaining,
            "ordered_selector_evaluator_pairs": [list(pair) for pair in pairs],
            "original_selected_score": original_selected,
            "original_target_score": original_target,
            "original_selected_minus_target_gap": original_selected - original_target,
            "double_selected_score_mean": float(selected_pair.mean()),
            "double_target_score_mean": float(target_pair.mean()),
            "double_selected_minus_target_gap_mean": float(pair_gap.mean()),
            "double_selected_score_min": float(selected_pair.min()),
            "double_target_score_min": float(target_pair.min()),
            "paired_gap_min": float(pair_gap.min()),
            "paired_gap_max": float(pair_gap.max()),
            "double_gap_reduction": float(
                original_selected - original_target - pair_gap.mean()
            ),
            "double_reduces_gap": bool(
                pair_gap.mean() < original_selected - original_target
            ),
            "double_pairwise_reversal": bool(pair_gap.mean() <= 0.0),
            "selected_pair_values": selected_pair.tolist(),
            "target_pair_values": target_pair.tolist(),
        }
        rows.append(row)
        target_rows.append(direct_target_match(
            case,
            r58_artifact["decision_state_29d"][case],
            original_target,
            float(r57_report["landing_sigma_m"]),
            key[0], key[1], direct,
        ))
        print(
            f"R67 case={case + 1}/9 task={key[0]} episode={key[1]} "
            f"gap={pair_gap.mean():.6f}",
            flush=True,
        )

    primary = [row for row in rows if row["primary_continuation_dominant"]]
    primary_targets = [
        row for row, score in zip(target_rows, rows)
        if score["primary_continuation_dominant"]
    ]
    eligible_targets = [
        row for row in primary_targets if row["proximity_eligible"]
    ]
    reductions = sum(row["double_reduces_gap"] for row in primary)
    reversals = sum(row["double_pairwise_reversal"] for row in primary)
    target_reading = (
        "target_check_inconclusive"
        if len(eligible_targets) < 4
        else (
            "matched_direct_evidence_supports_target_undervaluation"
            if np.mean([
                row["suffix_success_minus_predicted_target_value"]
                for row in eligible_targets
            ]) > 0.0
            else "matched_direct_evidence_does_not_support_target_undervaluation"
        )
    )
    checks = {
        "preflight_passed": bool(preflight_report["passed"]),
        "nine_roots_and_eight_primary": len(rows) == 9 and len(primary) == 8,
        "six_ordered_pairs_per_root": all(
            len(row["ordered_selector_evaluator_pairs"]) == 6 for row in rows
        ),
        "all_values_are_finite_probabilities": all(
            np.isfinite(value) and 0.0 <= value <= 1.0
            for row in rows
            for key in (
                "double_selected_score_mean", "double_target_score_mean",
                "double_selected_score_min", "double_target_score_min",
            )
            for value in (row[key],)
        ),
        "all_direct_roots_have_same_reset_trajectory": len(target_rows) == 9,
        "proximity_is_reported_not_assumed": all(
            "root_to_direct_start_in_landing_sigma" in row
            and "proximity_eligible" in row for row in target_rows
        ),
        "no_acceptance_gate": protocol["acceptance_gate"] is None,
        "no_rollout_training_model_or_planner_change": True,
        "native_and_sealed_rows_absent": True,
        "task_reward_absent": True,
    }
    artifact = args.output / protocol["outputs"]["artifact"]
    atomic_npz(
        artifact,
        task_id=np.asarray([row["task_id"] for row in rows], np.int16),
        episode=np.asarray([row["episode"] for row in rows], np.int16),
        primary=np.asarray([
            row["primary_continuation_dominant"] for row in rows
        ], bool),
        original_gap=np.asarray([
            row["original_selected_minus_target_gap"] for row in rows
        ], np.float32),
        double_gap=np.asarray([
            row["double_selected_minus_target_gap_mean"] for row in rows
        ], np.float32),
        double_reversal=np.asarray([
            row["double_pairwise_reversal"] for row in rows
        ], bool),
        target_match_distance_m=np.asarray([
            row["root_to_direct_start_XY_m"] for row in target_rows
        ], np.float32),
        target_match_eligible=np.asarray([
            row["proximity_eligible"] for row in target_rows
        ], bool),
        target_suffix_success=np.asarray([
            row["direct_target_suffix_success"] for row in target_rows
        ], bool),
    )
    report = {
        "schema_version": 1,
        "audit_revision": REVISION,
        "claim_level": protocol["claim_level"],
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256(args.protocol),
        "preflight": str((
            args.output / protocol["outputs"]["preflight"]
        ).resolve()),
        "preflight_sha256": sha256(
            args.output / protocol["outputs"]["preflight"]
        ),
        "rows": rows,
        "primary_summary": {
            "roots": len(primary),
            "gap_reductions": int(reductions),
            "pairwise_reversals": int(reversals),
            "gap_change": distribution([
                row["double_selected_minus_target_gap_mean"]
                - row["original_selected_minus_target_gap"]
                for row in primary
            ]),
            "diagnostic_reading": double_reading(reductions, reversals),
        },
        "target_evidence_rows": target_rows,
        "target_evidence_summary": {
            "primary_roots": len(primary_targets),
            "proximity_eligible_roots": len(eligible_targets),
            "match_distance_in_landing_sigma": distribution([
                row["root_to_direct_start_in_landing_sigma"]
                for row in primary_targets
            ]),
            "eligible_direct_suffix_success_rate": (
                float(np.mean([
                    row["direct_target_suffix_success"]
                    for row in eligible_targets
                ])) if eligible_targets else None
            ),
            "eligible_suffix_success_minus_predicted_target_value": (
                distribution([
                    row["suffix_success_minus_predicted_target_value"]
                    for row in eligible_targets
                ])
            ),
            "diagnostic_reading": target_reading,
        },
        "interpretation_limits": protocol["interpretation_limits"],
        "artifact": str(artifact.resolve()),
        "artifact_sha256": sha256(artifact),
        "checks": checks,
        "passed": all(checks.values()),
        "acceptance_gate": None,
        "model_parameters_changed": False,
        "planner_choices_changed": False,
        "training_performed": False,
        "rollouts_performed": False,
        "native_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
    }
    atomic_json(report_path, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        raise RuntimeError(f"R67 diagnostic failed: {checks}")
    return report


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("phase", choices=("preflight", "run"))
    value.add_argument("--protocol", type=Path, default=PROTOCOL)
    value.add_argument("--preparation", type=Path, required=True)
    value.add_argument("--preparation-protocol", type=Path, required=True)
    value.add_argument("--output", type=Path, required=True)
    value.add_argument("--device", default="cuda")
    return value


def main() -> None:
    args = parser().parse_args()
    if args.phase == "preflight":
        preflight(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
