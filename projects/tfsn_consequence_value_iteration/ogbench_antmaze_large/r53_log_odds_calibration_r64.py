#!/usr/bin/env python3
"""R64: held-out log-odds calibration at the nine frozen R59 roots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    posture_density_router_r54 as r54,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    r53_heldout_calibration_r63 as r63,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    r55_continuation_source_r59 as r59,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_bootstrap import (
    atomic_json,
    atomic_npz,
)
from projects.tfsn_consequence_value_iteration.shared.stochastic_landing_backup import (
    AliasedOutcomes,
    TorchStochasticFirstArrival,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = HERE / "R53_LOG_ODDS_CALIBRATION_PROTOCOL_R64.json"
REVISION = "tfsn_ogbench_antmaze_large_r53_log_odds_calibration_counterfactual_r64"
COUNTERFACTUAL_KEY = "R64_calibrated_dead_risk_counterfactual"


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_protocol(path: Path = PROTOCOL) -> dict:
    protocol = json.loads(Path(path).read_text())
    expected = {
        "protocol_id": REVISION,
        "parent_diagnostic": r63.REVISION,
        "native_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "model_parameters_changed": False,
        "planner_choices_changed": False,
        "training_performed": False,
        "rollouts_performed": False,
        "task_reward_used": False,
        "task_gradient_updates": 0,
    }
    for key, value in expected.items():
        if protocol.get(key) != value:
            raise RuntimeError(f"R64 protocol has another {key}")
    reference = resolve(protocol["method_reference"])
    if r63.sha256(reference) != protocol["method_reference_sha256"]:
        raise RuntimeError("R64 method reference changed")
    for name, item in protocol["pinned_inputs"].items():
        source = resolve(item["path"])
        if r63.sha256(source) != item["sha256"]:
            raise RuntimeError(f"R64 pinned input changed: {name}")
    calibration = protocol["calibration"]
    if not (
        calibration["family"] == "single_log_odds_intercept"
        and calibration["native_rows_used_to_fit"] is False
        and calibration["R59_rows_used_to_fit"] is False
        and calibration["feature_or_command_specific_parameters"] is False
    ):
        raise RuntimeError("R64 calibration family changed")
    if "at_least_7_of_8" not in protocol["predeclared_gate"]["pass"]:
        raise RuntimeError("R64 root gate changed")
    return protocol


def calibrate_probability(probability: np.ndarray, alpha: float) -> np.ndarray:
    value = np.asarray(probability, np.float64)
    scale = float(alpha)
    if not np.isfinite(scale) or scale < 0.0:
        raise ValueError("R64 calibration alpha must be finite and nonnegative")
    denominator = 1.0 - value + scale * value
    calibrated = np.divide(
        scale * value,
        denominator,
        out=np.zeros_like(value),
        where=denominator > 0.0,
    )
    return np.clip(calibrated, 0.0, 1.0)


def fit_log_odds_intercept(
    probability: np.ndarray, label: np.ndarray, tolerance: float = 1e-10
) -> dict:
    probability = np.asarray(probability, np.float64).reshape(-1)
    label = np.asarray(label, bool).reshape(-1)
    if len(probability) != len(label) or not len(probability):
        raise ValueError("R64 calibration rows do not align")
    if np.any(~np.isfinite(probability)) or np.any(
        (probability < 0.0) | (probability > 1.0)
    ):
        raise ValueError("R64 calibration probabilities are invalid")
    target = float(label.sum())
    if target <= 0.0 or target >= float(np.count_nonzero(probability > 0.0)):
        raise ValueError("R64 calibration target has no finite intercept")
    low, high = 0.0, 1.0
    while float(calibrate_probability(probability, high).sum()) < target:
        high *= 2.0
    for _ in range(256):
        middle = 0.5 * (low + high)
        expected = float(calibrate_probability(probability, middle).sum())
        if expected < target:
            low = middle
        else:
            high = middle
    alpha = 0.5 * (low + high)
    calibrated = calibrate_probability(probability, alpha)
    error = abs(float(calibrated.sum()) - target)
    if error > float(tolerance):
        raise RuntimeError(f"R64 intercept fit did not converge: {error}")
    return {
        "alpha": float(alpha),
        "log_odds_intercept": float(np.log(alpha)),
        "commands": int(len(probability)),
        "observed_inversions": int(label.sum()),
        "uncalibrated_expected_inversions": float(probability.sum()),
        "calibrated_expected_inversions": float(calibrated.sum()),
        "absolute_expected_count_error": float(error),
        "uncalibrated_mean_risk": float(probability.mean()),
        "calibrated_mean_risk": float(calibrated.mean()),
        "observed_rate": float(label.mean()),
    }


def load_calibration(protocol: dict) -> tuple[dict, np.ndarray, np.ndarray]:
    path = resolve(protocol["pinned_inputs"]["R63_predictions"]["path"])
    with np.load(path, allow_pickle=False) as stored:
        score = np.asarray(
            stored["mean_integrated_endpoint_inversion"], np.float64
        )
        label = np.asarray(stored["endpoint_inverted"], bool)
        primary = np.asarray(stored["primary_upright_start"], bool)
    fit = fit_log_odds_intercept(score[primary], label[primary])
    return fit, score[primary], label[primary]


def calibrate_live_distribution(
    live_mass: np.ndarray,
    dead_mass: np.ndarray,
    unsupported_mass: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    live = np.asarray(live_mass, np.float64)
    dead = np.asarray(dead_mass, np.float64)
    unsupported = np.asarray(unsupported_mass, np.float64)
    if live.shape[:-1] != dead.shape or dead.shape != unsupported.shape:
        raise ValueError("R64 transition mass tensors do not align")
    old_live = live.sum(axis=-1)
    original_error = float(np.max(np.abs(
        old_live + dead + unsupported - 1.0
    )))
    if original_error > 3e-5:
        raise RuntimeError(
            f"R64 input transition mass is incomplete: {original_error}"
        )
    available = np.maximum(1.0 - unsupported, 0.0)
    calibrated_dead = np.minimum(
        calibrate_probability(dead, alpha), available
    )
    new_live = np.maximum(available - calibrated_dead, 0.0)
    factor = np.divide(
        new_live,
        old_live,
        out=np.zeros_like(new_live),
        where=old_live > 0.0,
    )
    calibrated_live = live * factor[..., None]
    mass_error = float(np.max(np.abs(
        calibrated_live.sum(axis=-1)
        + calibrated_dead + unsupported - 1.0
    )))
    if mass_error > 3e-5:
        raise RuntimeError(f"R64 calibrated mass is incomplete: {mass_error}")
    return (
        calibrated_live.astype(np.float32),
        calibrated_dead.astype(np.float32),
    )


def _load_dead_and_unsupported(preparation: Path) -> tuple[np.ndarray, ...]:
    paths = r54.transition_paths(preparation)
    metadata = json.loads(paths["metadata"].read_text())
    bridge_dead, bridge_unsupported = [], []
    for record in metadata["bridge_shards"]:
        path = paths["shards"] / record["file"]
        if r63.sha256(path) != record["sha256"]:
            raise RuntimeError(f"R64 changed R54 transition shard: {path}")
        with np.load(path, allow_pickle=False) as stored:
            bridge_dead.append(np.asarray(stored["dead_mass"], np.float32))
            bridge_unsupported.append(
                np.asarray(stored["unsupported_mass"], np.float32)
            )
    if r63.sha256(paths["recorded"]) != metadata[
        "recorded_transitions_sha256"
    ]:
        raise RuntimeError("R64 changed R54 recorded transitions")
    with np.load(paths["recorded"], allow_pickle=False) as stored:
        recorded_dead = np.asarray(stored["dead_mass"], np.float32)
        recorded_unsupported = np.asarray(
            stored["unsupported_mass"], np.float32
        )
    return (
        np.concatenate(bridge_dead, axis=1),
        np.concatenate(bridge_unsupported, axis=1),
        recorded_dead,
        recorded_unsupported,
    )


def build_calibrated_solver(planner, preparation: Path, alpha: float):
    (
        bridge_index,
        bridge_live,
        recorded_index,
        recorded_live,
        recorded_alive,
        _report,
    ) = r54.load_transitions(preparation, planner.graph)
    (
        bridge_dead,
        bridge_unsupported,
        recorded_dead,
        recorded_unsupported,
    ) = _load_dead_and_unsupported(preparation)
    calibrated_bridge, calibrated_bridge_dead = calibrate_live_distribution(
        bridge_live, bridge_dead, bridge_unsupported, alpha
    )
    calibrated_recorded, calibrated_recorded_dead = calibrate_live_distribution(
        recorded_live, recorded_dead, recorded_unsupported, alpha
    )
    solver = TorchStochasticFirstArrival(
        bridge_index,
        calibrated_bridge,
        recorded_index,
        calibrated_recorded,
        planner.graph.source_index,
        planner.graph.endpoint_index,
        recorded_alive,
        planner.graph.edge_reliability,
        planner.stochastic_solver.device,
    )
    return solver, {
        "bridge_uncalibrated_dead_mean": float(bridge_dead.mean()),
        "bridge_calibrated_dead_mean": float(calibrated_bridge_dead.mean()),
        "recorded_uncalibrated_dead_mean": float(recorded_dead.mean()),
        "recorded_calibrated_dead_mean": float(calibrated_recorded_dead.mean()),
    }


def calibrate_outcome(outcome: AliasedOutcomes, alpha: float) -> AliasedOutcomes:
    live, dead = calibrate_live_distribution(
        outcome.live_mass,
        outcome.dead_mass,
        outcome.truncated_mass,
        alpha,
    )
    return AliasedOutcomes(
        node_index=np.asarray(outcome.node_index, np.int32),
        live_mass=live,
        dead_mass=dead,
        truncated_mass=np.asarray(outcome.truncated_mass, np.float32),
        spatial_mean_xy=np.asarray(outcome.spatial_mean_xy, np.float32),
    )


def calibrated_root_counterfactual(
    planner,
    snapshot: dict,
    goal: np.ndarray,
    base: dict,
    preparation: Path,
    alpha: float,
) -> dict:
    if not hasattr(planner, "_r64_calibrated_solver"):
        solver, transition_summary = build_calibrated_solver(
            planner, preparation, alpha
        )
        planner._r64_calibrated_solver = solver
        planner._r64_transition_summary = transition_summary
        planner._r64_table_cache = {}
    goal_key = tuple(np.asarray(goal, np.float32).reshape(2).tolist())
    if goal_key not in planner._r64_table_cache:
        planner._r64_table_cache[goal_key] = (
            planner._r64_calibrated_solver.solve(
                np.asarray(planner.node_field, np.float32),
                int(planner.horizon),
            )
        )
    table = planner._r64_table_cache[goal_key]
    outcomes = snapshot.get("_r59_exact_family_batched_outcomes")
    if outcomes is None:
        raise RuntimeError("R64 requires R59 exact candidate outcomes")
    calibrated_outcomes = [calibrate_outcome(row, alpha) for row in outcomes]
    value_tables = {name: table for name in r59.TABLE_NAMES}
    rescored = r59._posterior_components(
        planner,
        np.asarray(snapshot["decision_state_29d"], np.float32),
        np.asarray(snapshot["commands"], np.float32),
        np.asarray(snapshot["destinations"], np.float32),
        calibrated_outcomes,
        value_tables,
        int(snapshot["remaining"]),
    )
    scores = rescored["pessimistic"]["full_graph"]
    choice = r59._table_choice(snapshot, scores, "calibrated_full_graph")
    selected = int(snapshot["selected_index"])
    target = int(snapshot["target_index"])
    original = base["table_choices"]["full_graph"]
    return {
        "original_selected_minus_target_gap": float(
            original["selected_minus_target_gap"]
        ),
        "calibrated_selected_minus_target_gap": float(
            choice["selected_minus_target_gap"]
        ),
        "pairwise_reversal": bool(
            choice["selected_minus_target_gap"] <= 0.0
        ),
        "calibrated_choice": choice,
        "original_selected_remains_winner": bool(
            int(choice["winner_index"]) == selected
        ),
        "calibrated_winner_is_exact_target": bool(
            int(choice["winner_index"]) == target
        ),
        "calibrated_selected_dead_mass_by_member": rescored[
            "corrected_dead"
        ][selected].astype(float).tolist(),
        "calibrated_target_dead_mass_by_member": rescored[
            "corrected_dead"
        ][target].astype(float).tolist(),
        "transition_summary": planner._r64_transition_summary,
    }


def preflight(args: argparse.Namespace) -> dict:
    protocol = load_protocol(args.protocol)
    fit, score, label = load_calibration(protocol)
    r63_report = json.loads(resolve(
        protocol["pinned_inputs"]["R63_report"]["path"]
    ).read_text())
    r59_report = json.loads(resolve(
        protocol["pinned_inputs"]["R59_report"]["path"]
    ).read_text())
    calibrated = calibrate_probability(score, fit["alpha"])
    checks = {
        "R63_global_branch_is_pinned": r63_report[
            "predeclared_branch_result"
        ]["predeclared_reading"]
        == "global_miscalibration_calibrate_from_preparation",
        "R63_same_scale_support_is_false": not r63_report[
            "predeclared_branch_result"
        ]["same_scale_support"],
        "calibration_uses_exact_R63_primary_population": len(score) == 3362,
        "calibration_matches_observed_count": fit[
            "absolute_expected_count_error"
        ] <= 1e-10,
        "calibration_is_strictly_monotone_on_distinct_probabilities": bool(
            np.all(np.diff(calibrated[np.argsort(score, kind="stable")]) >= 0.0)
        ),
        "R59_identity_replay_previously_passed": bool(r59_report["passed"]),
        "R59_has_nine_roots": int(r59_report[
            "first_flip_decisions_traced"
        ]) == 9,
        "gate_is_seven_of_eight": "at_least_7_of_8" in protocol[
            "predeclared_gate"
        ]["pass"],
        "native_rows_absent": not protocol["native_task_rows_loaded"],
        "sealed_hidden_panel_absent": not protocol[
            "sealed_hidden_goal_panel_loaded"
        ],
        "model_parameters_unchanged": not protocol["model_parameters_changed"],
        "planner_choices_unchanged": not protocol["planner_choices_changed"],
        "no_training": not protocol["training_performed"],
        "no_rollouts": not protocol["rollouts_performed"],
        "task_reward_unused": not protocol["task_reward_used"],
    }
    report = {
        "schema_version": 1,
        "revision": REVISION,
        "claim_level": protocol["claim_level"],
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": r63.sha256(args.protocol),
        "calibration_fit": fit,
        "checks": checks,
        "passed": all(checks.values()),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / "preflight.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        raise RuntimeError(f"R64 preflight failed: {checks}")
    return report


def _r59_args(args: argparse.Namespace, protocol: dict) -> SimpleNamespace:
    return SimpleNamespace(
        protocol=resolve(protocol["pinned_inputs"]["R59_protocol"]["path"]),
        r58_protocol=args.r58_protocol,
        r58_report=args.r58_report,
        r58_artifact=args.r58_artifact,
        r55_protocol=args.r55_protocol,
        r44_protocol=args.r44_protocol,
        preparation=args.preparation,
        preparation_protocol=args.preparation_protocol,
        preparation_seed=int(args.preparation_seed),
        executor_freeze=args.executor_freeze,
        train_dataset=args.train_dataset,
        validation_dataset=args.validation_dataset,
        panel=args.panel,
        output=args.output / "r59_identity_replay",
        device=args.device,
    )


def run(args: argparse.Namespace) -> dict:
    protocol = load_protocol(args.protocol)
    report_path = args.output / "report.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text())
        print(json.dumps({**report, "resumed": True}, indent=2, sort_keys=True))
        return report
    preflight(args)
    fit, _score, _label = load_calibration(protocol)
    r59_args = _r59_args(args, protocol)
    identity_report = r59_args.output / "report.json"
    original = r59.ContinuationSourcePlanner.continuation_source

    def augmented(planner, snapshot, goal):
        base = original(planner, snapshot, goal)
        base[COUNTERFACTUAL_KEY] = calibrated_root_counterfactual(
            planner,
            snapshot,
            goal,
            base,
            args.preparation,
            float(fit["alpha"]),
        )
        return base

    if not identity_report.is_file():
        r59.ContinuationSourcePlanner.continuation_source = augmented
        try:
            r59._replay_locked(r59_args)
        finally:
            r59.ContinuationSourcePlanner.continuation_source = original
    identity = json.loads(identity_report.read_text())
    rows = []
    primary_keys = {
        tuple(map(int, row))
        for row in json.loads(resolve(
            protocol["pinned_inputs"]["R59_protocol"]["path"]
        ).read_text())["primary_continuation_dominant_episode_keys"]
    }
    for source in identity["rows"]:
        key = (int(source["task_id"]), int(source["episode"]))
        counterfactual = source["first_flip"]["continuation_source"].get(
            COUNTERFACTUAL_KEY
        )
        if counterfactual is None:
            raise RuntimeError("R64 identity replay lacks calibrated counterfactual")
        rows.append({
            "task_id": key[0],
            "episode": key[1],
            "primary_continuation_dominant": key in primary_keys,
            **counterfactual,
        })
    primary = [row for row in rows if row["primary_continuation_dominant"]]
    reversals = sum(row["pairwise_reversal"] for row in primary)
    target_wins = sum(
        row["calibrated_winner_is_exact_target"] for row in primary
    )
    winner_changes = sum(
        not row["original_selected_remains_winner"] for row in primary
    )
    gate_passed = int(reversals) >= 7
    checks = {
        "R59_identity_replay_passed": bool(identity["passed"]),
        "nine_roots_rescored": len(rows) == 9,
        "eight_primary_roots_rescored": len(primary) == 8,
        "all_counterfactual_scores_are_finite": bool(all(
            np.isfinite(row["calibrated_selected_minus_target_gap"])
            for row in rows
        )),
        "model_parameters_unchanged": not protocol["model_parameters_changed"],
        "planner_choices_unchanged": not protocol["planner_choices_changed"],
        "no_branching_rollouts": not protocol["rollouts_performed"],
        "native_rows_absent": not protocol["native_task_rows_loaded"],
        "sealed_hidden_panel_absent": not protocol[
            "sealed_hidden_goal_panel_loaded"
        ],
        "task_reward_unused": not protocol["task_reward_used"],
    }
    artifact = args.output / "root_counterfactual.npz"
    atomic_npz(
        artifact,
        task_id=np.asarray([row["task_id"] for row in rows], np.int16),
        episode=np.asarray([row["episode"] for row in rows], np.int16),
        primary=np.asarray([
            row["primary_continuation_dominant"] for row in rows
        ], bool),
        original_selected_minus_target_gap=np.asarray([
            row["original_selected_minus_target_gap"] for row in rows
        ], np.float32),
        calibrated_selected_minus_target_gap=np.asarray([
            row["calibrated_selected_minus_target_gap"] for row in rows
        ], np.float32),
        pairwise_reversal=np.asarray([
            row["pairwise_reversal"] for row in rows
        ], bool),
        winner_is_exact_target=np.asarray([
            row["calibrated_winner_is_exact_target"] for row in rows
        ], bool),
    )
    report = {
        "schema_version": 1,
        "revision": REVISION,
        "claim_level": protocol["claim_level"],
        "declared_deviations": protocol["declared_deviations"],
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": r63.sha256(args.protocol),
        "calibration_fit": fit,
        "identity_replay_report": str(identity_report.resolve()),
        "identity_replay_report_sha256": r63.sha256(identity_report),
        "artifact": str(artifact.resolve()),
        "artifact_sha256": r63.sha256(artifact),
        "rows": rows,
        "primary_summary": {
            "roots": len(primary),
            "selected_vs_target_pairwise_reversals": int(reversals),
            "calibrated_winner_changes": int(winner_changes),
            "calibrated_exact_target_wins": int(target_wins),
            "required_pairwise_reversals": 7,
            "gate_passed": bool(gate_passed),
            "predeclared_reading": (
                "calibration_is_choice_causal_permit_router_revision"
                if gate_passed
                else "calibration_reverses_too_few_roots_do_not_integrate"
            ),
        },
        "checks": checks,
        "passed": all(checks.values()),
        "gate_passed": bool(gate_passed),
        "model_parameters_changed": False,
        "planner_choices_changed": False,
        "rollouts_performed": False,
        "native_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
        "task_gradient_updates": 0,
        "oracle_inputs": protocol["oracle_inputs"],
    }
    atomic_json(report_path, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        raise RuntimeError(f"R64 counterfactual failed: {checks}")
    return report


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser()
    value.add_argument("command", choices=("audit", "run"))
    value.add_argument("--protocol", type=Path, default=PROTOCOL)
    value.add_argument("--r58-protocol", type=Path, required=True)
    value.add_argument("--r58-report", type=Path, required=True)
    value.add_argument("--r58-artifact", type=Path, required=True)
    value.add_argument("--r55-protocol", type=Path, required=True)
    value.add_argument("--r44-protocol", type=Path, required=True)
    value.add_argument("--preparation", type=Path, required=True)
    value.add_argument("--preparation-protocol", type=Path, required=True)
    value.add_argument("--preparation-seed", type=int, required=True)
    value.add_argument("--executor-freeze", type=Path, required=True)
    value.add_argument("--train-dataset", type=Path, required=True)
    value.add_argument("--validation-dataset", type=Path, required=True)
    value.add_argument("--panel", type=Path, required=True)
    value.add_argument("--output", type=Path, required=True)
    value.add_argument("--device", default="cpu")
    return value


def main() -> None:
    args = parser().parse_args()
    if args.command == "audit":
        preflight(args)
    else:
        if args.device != "cuda":
            raise RuntimeError("R64 exact root rescore requires --device cuda")
        run(args)


if __name__ == "__main__":
    main()
