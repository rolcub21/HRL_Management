#!/usr/bin/env python3
"""R66: prior-landing Bayesian member reweighting at frozen R59 roots.

This diagnostic replays the already frozen R59 commands only to recover the
full endpoints observed before each root.  It compares a uniform member mean
with a correlation-tempered member mean and an exact-Bayes sensitivity.  No
counterfactual command is executed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    r55_continuation_source_r59 as r59,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_bootstrap import (
    atomic_json,
    atomic_npz,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = HERE / "R55_MEMBER_REWEIGHTING_PROTOCOL_R66.json"
REVISION = "tfsn_ogbench_antmaze_large_r55_member_reweighting_r66"
COUNTERFACTUAL_KEY = "R66_prior_landing_member_reweighting"


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def consequence_inputs(states: np.ndarray, commands: np.ndarray) -> np.ndarray:
    """Frozen Ant consequence features, kept local to avoid extra imports."""
    state = np.asarray(states, np.float32).reshape(-1, 29)
    command = np.asarray(commands, np.float32).reshape(-1, 2)
    if len(state) != len(command):
        raise ValueError("R66 states and commands must align")
    delta = command - state[:, :2]
    return np.concatenate((
        state,
        command,
        delta,
        np.abs(delta).sum(axis=1, keepdims=True),
    ), axis=1).astype(np.float32)


def load_protocol(path: Path = PROTOCOL) -> tuple[dict, dict[str, Path]]:
    protocol = json.loads(Path(path).read_text())
    expected = {
        "protocol_id": REVISION,
        "schema_version": 1,
        "model_parameters_changed": False,
        "planner_choices_changed": False,
        "training_performed": False,
        "branching_rollouts_performed": False,
        "native_task_rows_loaded": False,
        "native_task_coordinates_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
        "task_gradient_updates": 0,
    }
    for key, value in expected.items():
        if protocol.get(key) != value:
            raise RuntimeError(f"R66 protocol has another {key}")
    if protocol.get("acceptance_gate", "missing") is not None:
        raise RuntimeError("R66 must remain a no-performance-gate diagnostic")
    reference = resolve(protocol["method_reference"])
    if sha256(reference) != protocol["method_reference_sha256"]:
        raise RuntimeError("R66 method reference changed")
    pinned = {}
    for name, record in protocol["pinned_inputs"].items():
        target = resolve(record["path"])
        if not target.is_file() or sha256(target) != record["sha256"]:
            raise RuntimeError(f"R66 pinned input changed: {name}")
        pinned[name] = target
    if protocol["population"] != {
        "all_roots": 9,
        "primary_continuation_dominant_roots": 8,
        "primary_roots_with_at_least_one_prior_landing": 5,
        "primary_command_zero_negative_controls": 3,
        "non_continuation_dominant_negative_control": 1,
        "outcome_conditioned": True,
    }:
        raise RuntimeError("R66 population declaration changed")
    return protocol, pinned


def diagonal_mixture_log_density(
    weight: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    target: np.ndarray,
) -> float:
    """Stable log density of a diagonal Gaussian mixture at one target."""
    weights = np.asarray(weight, np.float64).reshape(-1)
    means = np.asarray(mean, np.float64)
    scales = np.asarray(std, np.float64)
    value = np.asarray(target, np.float64).reshape(-1)
    if means.shape != scales.shape or means.ndim != 2:
        raise ValueError("R66 mixture parameters do not align")
    if means.shape[0] != len(weights) or means.shape[1] != len(value):
        raise ValueError("R66 mixture target has another shape")
    if np.any(weights < 0.0) or not np.isclose(weights.sum(), 1.0):
        raise ValueError("R66 mixture weights are invalid")
    if np.any(scales <= 0.0) or not all(
        np.isfinite(row).all() for row in (weights, means, scales, value)
    ):
        raise ValueError("R66 mixture parameters are invalid")
    standardized = (value[None] - means) / scales
    component = (
        np.log(np.maximum(weights, 1e-300))
        - np.log(scales).sum(axis=1)
        - 0.5 * float(len(value)) * math.log(2.0 * math.pi)
        - 0.5 * np.square(standardized).sum(axis=1)
    )
    maximum = float(component.max())
    return float(maximum + np.log(np.exp(component - maximum).sum()))


def endpoint_member_log_likelihoods(
    consequence,
    start: np.ndarray,
    command: np.ndarray,
    endpoint: np.ndarray,
) -> dict[str, np.ndarray]:
    """Evaluate the frozen factorized endpoint likelihood per member."""
    source = np.asarray(start, np.float32).reshape(1, 29)
    target = np.asarray(command, np.float32).reshape(1, 2)
    outcome = np.asarray(endpoint, np.float32).reshape(29)
    features = consequence_inputs(source, target)
    spatial, posture = [], []
    for member in range(len(consequence.members)):
        weight, residual, scale = consequence.spatial_parameters(
            features, member
        )
        spatial.append(diagonal_mixture_log_density(
            weight[0], residual[0], scale[0], outcome[:2] - target[0]
        ))
        posture_weight, posture_mean, posture_scale = (
            consequence._posture_parameters(
                features, outcome[None, None, :2], member
            )
        )
        posture.append(diagonal_mixture_log_density(
            posture_weight[0, 0],
            posture_mean[0, 0],
            posture_scale[0, 0],
            outcome[2:],
        ))
    spatial = np.asarray(spatial, np.float64)
    posture = np.asarray(posture, np.float64)
    return {"spatial": spatial, "posture": posture, "joint": spatial + posture}


def normalized_member_weights(
    log_likelihood: np.ndarray,
    *,
    tempered: bool,
    members: int = 3,
) -> np.ndarray:
    """Equal-prior Bayes weights; tempering counts the history once."""
    evidence = np.asarray(log_likelihood, np.float64)
    if evidence.size == 0:
        return np.full(int(members), 1.0 / float(members), np.float64)
    if evidence.ndim != 2 or evidence.shape[1] != int(members):
        raise ValueError("R66 member likelihood history has another shape")
    score = evidence.sum(axis=0)
    if tempered:
        score /= float(len(evidence))
    score -= float(score.max())
    weight = np.exp(score)
    weight /= weight.sum()
    return weight


def effective_members(weight: np.ndarray) -> float:
    value = np.asarray(weight, np.float64).reshape(-1)
    return float(1.0 / np.square(value).sum())


def solve_weighted(solver, node_field: np.ndarray, horizon: int,
                   weight: np.ndarray) -> np.ndarray:
    """R40 first-arrival solve with a fixed member expectation, not a min."""
    member_weight = np.asarray(weight, np.float32).reshape(-1)
    if len(member_weight) != int(solver.members):
        raise ValueError("R66 solver weights do not match the ensemble")
    if np.any(member_weight < 0.0) or not np.isclose(
        member_weight.sum(), 1.0
    ):
        raise ValueError("R66 solver weights are invalid")
    contact = torch.as_tensor(
        np.asarray(node_field, np.float32),
        dtype=torch.float32,
        device=solver.device,
    )
    weights = torch.as_tensor(
        member_weight, dtype=torch.float32, device=solver.device
    )
    layers = torch.zeros(
        (int(horizon) + 1, int(solver.node_count)),
        dtype=torch.float32,
        device=solver.device,
    )
    with torch.inference_mode():
        for remaining in range(1, int(horizon) + 1):
            previous = layers[remaining - 1]
            empirical = solver._endpoint_value(
                contact, previous, solver.recorded_endpoint
            ) * solver.recorded_endpoint_alive
            bridge_member, recorded_member = [], []
            for member in range(int(solver.members)):
                bridge_endpoint = solver._endpoint_value(
                    contact, previous, solver.bridge_index[member]
                )
                bridge_member.append(
                    (solver.bridge_mass[member] * bridge_endpoint).sum(dim=-1)
                )
                recorded_endpoint = solver._endpoint_value(
                    contact, previous, solver.recorded_index[member]
                )
                model_value = (
                    solver.recorded_mass[member] * recorded_endpoint
                ).sum(dim=-1)
                recorded_member.append(
                    solver.recorded_reliability * empirical
                    + (1.0 - solver.recorded_reliability) * model_value
                )
            bridge_q = (
                weights[:, None, None] * torch.stack(bridge_member)
            ).sum(dim=0).amax(dim=1)
            recorded_q = (
                weights[:, None] * torch.stack(recorded_member)
            ).sum(dim=0)
            row = bridge_q
            row.scatter_reduce_(
                0,
                solver.recorded_source,
                recorded_q,
                reduce="amax",
                include_self=True,
            )
            layers[remaining] = row.clamp_(0.0, 1.0)
    return layers.cpu().numpy()


def weighted_root_score(
    planner,
    snapshot: dict,
    outcomes,
    table: np.ndarray,
    weight: np.ndarray,
) -> dict:
    value_tables = {name: table for name in r59.TABLE_NAMES}
    rescored = r59._posterior_components(
        planner,
        np.asarray(snapshot["decision_state_29d"], np.float32),
        np.asarray(snapshot["commands"], np.float32),
        np.asarray(snapshot["destinations"], np.float32),
        outcomes,
        value_tables,
        int(snapshot["remaining"]),
    )
    member_q = np.asarray(
        rescored["corrected_q"]["full_graph"], np.float64
    )
    weights = np.asarray(weight, np.float64).reshape(-1)
    score = member_q @ weights
    selected = int(snapshot["selected_index"])
    target = int(snapshot["target_index"])
    winner = int(np.argmax(score))
    return {
        "selected_score": float(score[selected]),
        "target_score": float(score[target]),
        "selected_minus_target_gap": float(score[selected] - score[target]),
        "winner_index": winner,
        "winner_is_exact_target": winner == target,
        "selected_member_Q": member_q[selected].astype(float).tolist(),
        "target_member_Q": member_q[target].astype(float).tolist(),
    }


def root_counterfactual(planner, snapshot: dict, goal: np.ndarray,
                        base: dict) -> dict:
    outcomes = snapshot.get("_r59_exact_family_batched_outcomes")
    if outcomes is None or len(outcomes) != len(planner.consequence.members):
        raise RuntimeError("R66 requires R59 exact candidate outcomes")
    history = np.asarray(
        snapshot.get("_r66_joint_log_likelihood", []), np.float64
    )
    spatial_history = np.asarray(
        snapshot.get("_r66_spatial_log_likelihood", []), np.float64
    )
    posture_history = np.asarray(
        snapshot.get("_r66_posture_log_likelihood", []), np.float64
    )
    members = len(planner.consequence.members)
    if history.size == 0:
        history = np.empty((0, members), np.float64)
        spatial_history = np.empty((0, members), np.float64)
        posture_history = np.empty((0, members), np.float64)
    if (
        spatial_history.shape != history.shape
        or posture_history.shape != history.shape
        or not np.allclose(
            spatial_history + posture_history,
            history,
            rtol=0.0,
            atol=1e-10,
        )
    ):
        raise RuntimeError("R66 factorized likelihood accounting changed")
    uniform = normalized_member_weights(
        np.empty((0, members)), tempered=True, members=members
    )
    tempered = normalized_member_weights(
        history, tempered=True, members=members
    )
    exact = normalized_member_weights(
        history, tempered=False, members=members
    )
    rows = {}
    tables = {}
    for name, weight in (
        ("uniform_mean", uniform),
        ("correlation_tempered", tempered),
        ("exact_bayes", exact),
    ):
        if len(history) == 0 and name != "uniform_mean":
            table = tables["uniform_mean"]
        else:
            table = solve_weighted(
                planner.stochastic_solver,
                np.asarray(planner.node_field, np.float32),
                int(planner.horizon),
                weight,
            )
        tables[name] = table
        rows[name] = weighted_root_score(
            planner, snapshot, outcomes, table, weight
        )
        rows[name].update({
            "member_weights": weight.astype(float).tolist(),
            "effective_members": effective_members(weight),
            "value_table_maximum": float(table.max()),
        })
    uniform_gap = rows["uniform_mean"]["selected_minus_target_gap"]
    tempered_gap = rows["correlation_tempered"][
        "selected_minus_target_gap"
    ]
    exact_gap = rows["exact_bayes"]["selected_minus_target_gap"]
    original = base["table_choices"]["full_graph"]
    return {
        "prior_landings": int(len(history)),
        "joint_log_likelihood_by_landing_and_member": history.astype(
            float
        ).tolist(),
        "spatial_log_likelihood_by_landing_and_member": (
            spatial_history.astype(float).tolist()
        ),
        "posture_log_likelihood_by_landing_and_member": (
            posture_history.astype(float).tolist()
        ),
        "original_pessimistic_min": {
            "selected_score": float(original["selected_score"]),
            "target_score": float(original["target_score"]),
            "selected_minus_target_gap": float(
                original["selected_minus_target_gap"]
            ),
        },
        **rows,
        "tempered_gap_reduction_from_uniform": float(
            uniform_gap - tempered_gap
        ),
        "exact_gap_reduction_from_uniform": float(uniform_gap - exact_gap),
        "tempered_reduces_gap": bool(tempered_gap < uniform_gap),
        "exact_reduces_gap": bool(exact_gap < uniform_gap),
        "tempered_evidence_induced_pairwise_reversal": bool(
            uniform_gap > 0.0 and tempered_gap <= 0.0
        ),
        "exact_evidence_induced_pairwise_reversal": bool(
            uniform_gap > 0.0 and exact_gap <= 0.0
        ),
    }


def preflight(args: argparse.Namespace) -> dict:
    protocol, pinned = load_protocol(args.protocol)
    r59_protocol = json.loads(pinned["R59_protocol"].read_text())
    r59_report = json.loads(pinned["R59_report"].read_text())
    primary = {
        tuple(map(int, row))
        for row in r59_protocol["primary_continuation_dominant_episode_keys"]
    }
    command = {
        (int(row["task_id"]), int(row["episode"])):
        int(row["first_flip"]["command_index"])
        for row in r59_report["rows"]
    }
    eligible = [key for key in primary if command[key] > 0]
    command_zero = [key for key in primary if command[key] == 0]
    checks = {
        "R59_report_passed": bool(r59_report["passed"]),
        "nine_R59_roots": len(command) == 9,
        "eight_primary_roots": len(primary) == 8,
        "five_evidence_eligible_primary_roots": len(eligible) == 5,
        "three_command_zero_primary_controls": len(command_zero) == 3,
        "joint_factorized_likelihood_is_declared": "factorized_joint_density"
        in protocol["member_evidence"]["likelihood"],
        "correlation_tempering_has_no_tuned_power": "mean_of_the_n_joint"
        in protocol["aggregation_counterfactuals"][
            "correlation_tempered_primary"
        ],
        "uniform_mean_causal_control_is_declared": "uniform-mean_gap"
        in protocol["causal_comparisons"]["primary"],
        "no_acceptance_gate": protocol["acceptance_gate"] is None,
        "model_parameters_unchanged": not protocol["model_parameters_changed"],
        "planner_choices_unchanged": not protocol["planner_choices_changed"],
        "no_training": not protocol["training_performed"],
        "no_branching_rollouts": not protocol[
            "branching_rollouts_performed"
        ],
        "native_rows_absent": not protocol["native_task_rows_loaded"],
        "sealed_hidden_panel_absent": not protocol[
            "sealed_hidden_goal_panel_loaded"
        ],
        "task_reward_unused": not protocol["task_reward_used"],
    }
    report = {
        "schema_version": 1,
        "revision": REVISION,
        "claim_level": protocol["claim_level"],
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256(args.protocol),
        "evidence_eligible_primary_keys": sorted(map(list, eligible)),
        "command_zero_primary_control_keys": sorted(map(list, command_zero)),
        "checks": checks,
        "passed": all(checks.values()),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / protocol["outputs"]["preflight"], report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        raise RuntimeError(f"R66 preflight failed: {checks}")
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


def diagnostic_reading(eligible: list[dict]) -> str:
    reductions = sum(row["tempered_reduces_gap"] for row in eligible)
    reversals = sum(
        row["tempered_evidence_induced_pairwise_reversal"]
        for row in eligible
    )
    uniform_reversals = sum(
        row["uniform_mean"]["selected_minus_target_gap"] <= 0.0
        for row in eligible
    )
    if reductions >= 4 and reversals >= 4:
        return "strong_support_for_prior_landing_member_reweighting"
    if reductions >= 4:
        return "member_reweighting_helps_but_is_not_sufficient"
    if uniform_reversals >= 4:
        return "aggregation_change_not_landing_evidence_explains_reversals"
    return "prior_landing_member_reweighting_not_supported"


def run(args: argparse.Namespace) -> dict:
    protocol, _pinned = load_protocol(args.protocol)
    report_path = args.output / protocol["outputs"]["report"]
    if report_path.is_file():
        report = json.loads(report_path.read_text())
        print(json.dumps({**report, "resumed": True}, indent=2, sort_keys=True))
        return report
    preflight(args)
    if args.device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("R66 exact replay and weighted solve require CUDA")

    replay_args = _r59_args(args, protocol)
    identity_report = replay_args.output / "report.json"
    original_reset = r59.ContinuationSourcePlanner.reset_online_correction_task
    original_choose = r59.ContinuationSourcePlanner.choose
    original_source = r59.ContinuationSourcePlanner.continuation_source

    def reset_with_member_history(planner, *values, **keywords):
        result = original_reset(planner, *values, **keywords)
        planner._r66_pending = None
        planner._r66_joint_history = []
        planner._r66_spatial_history = []
        planner._r66_posture_history = []
        return result

    def choose_with_member_history(
        planner, state, command_index, fields, *values, **keywords
    ):
        if getattr(planner, "_r66_pending", None) is not None:
            start, command = planner._r66_pending
            likelihood = endpoint_member_log_likelihoods(
                planner.consequence, start, command, state
            )
            planner._r66_joint_history.append(likelihood["joint"])
            planner._r66_spatial_history.append(likelihood["spatial"])
            planner._r66_posture_history.append(likelihood["posture"])
        result = original_choose(
            planner, state, command_index, fields, *values, **keywords
        )
        snapshot = planner.last_decomposition_snapshot
        if snapshot is not None:
            snapshot["_r66_joint_log_likelihood"] = np.asarray(
                planner._r66_joint_history, np.float64
            ).copy()
            snapshot["_r66_spatial_log_likelihood"] = np.asarray(
                planner._r66_spatial_history, np.float64
            ).copy()
            snapshot["_r66_posture_log_likelihood"] = np.asarray(
                planner._r66_posture_history, np.float64
            ).copy()
        planner._r66_pending = (
            np.asarray(state, np.float32).copy(),
            np.asarray(result[0], np.float32).copy(),
        )
        return result

    def source_with_reweighting(planner, snapshot, goal):
        base = original_source(planner, snapshot, goal)
        base[COUNTERFACTUAL_KEY] = root_counterfactual(
            planner, snapshot, goal, base
        )
        return base

    if not identity_report.is_file():
        r59.ContinuationSourcePlanner.reset_online_correction_task = (
            reset_with_member_history
        )
        r59.ContinuationSourcePlanner.choose = choose_with_member_history
        r59.ContinuationSourcePlanner.continuation_source = (
            source_with_reweighting
        )
        try:
            r59._replay_locked(replay_args)
        finally:
            r59.ContinuationSourcePlanner.reset_online_correction_task = (
                original_reset
            )
            r59.ContinuationSourcePlanner.choose = original_choose
            r59.ContinuationSourcePlanner.continuation_source = original_source
    identity = json.loads(identity_report.read_text())
    primary_keys = {
        tuple(map(int, row))
        for row in json.loads(resolve(
            protocol["pinned_inputs"]["R59_protocol"]["path"]
        ).read_text())["primary_continuation_dominant_episode_keys"]
    }
    rows = []
    for source in identity["rows"]:
        key = (int(source["task_id"]), int(source["episode"]))
        value = source["first_flip"]["continuation_source"].get(
            COUNTERFACTUAL_KEY
        )
        if value is None:
            raise RuntimeError("R66 replay lacks member counterfactual")
        rows.append({
            "task_id": key[0],
            "episode": key[1],
            "command_index": int(source["first_flip"]["command_index"]),
            "primary_continuation_dominant": key in primary_keys,
            **value,
        })
    primary = [row for row in rows if row["primary_continuation_dominant"]]
    eligible = [row for row in primary if row["prior_landings"] > 0]
    zero = [row for row in primary if row["prior_landings"] == 0]
    zero_control_exact = all(
        row["uniform_mean"]["member_weights"]
        == row["correlation_tempered"]["member_weights"]
        == row["exact_bayes"]["member_weights"]
        and row["uniform_mean"]["selected_minus_target_gap"]
        == row["correlation_tempered"]["selected_minus_target_gap"]
        == row["exact_bayes"]["selected_minus_target_gap"]
        for row in zero
    )
    reductions = sum(row["tempered_reduces_gap"] for row in eligible)
    reversals = sum(
        row["tempered_evidence_induced_pairwise_reversal"]
        for row in eligible
    )
    exact_reductions = sum(row["exact_reduces_gap"] for row in eligible)
    exact_reversals = sum(
        row["exact_evidence_induced_pairwise_reversal"]
        for row in eligible
    )
    reading = diagnostic_reading(eligible)
    checks = {
        "R59_identity_replay_passed": bool(identity["passed"]),
        "nine_roots_rescored": len(rows) == 9,
        "eight_primary_roots_rescored": len(primary) == 8,
        "five_evidence_eligible_primary_roots": len(eligible) == 5,
        "three_command_zero_primary_controls": len(zero) == 3,
        "prior_landing_count_matches_command_index": all(
            row["prior_landings"] == row["command_index"] for row in rows
        ),
        "all_member_weights_are_finite_and_normalized": all(
            np.isfinite(branch["member_weights"]).all()
            and np.isclose(sum(branch["member_weights"]), 1.0)
            for row in rows
            for branch in (
                row["uniform_mean"], row["correlation_tempered"],
                row["exact_bayes"],
            )
        ),
        "command_zero_controls_are_exactly_unchanged": zero_control_exact,
        "model_parameters_unchanged": not protocol["model_parameters_changed"],
        "planner_choices_unchanged": not protocol["planner_choices_changed"],
        "no_branching_rollouts": not protocol[
            "branching_rollouts_performed"
        ],
        "native_rows_absent": not protocol["native_task_rows_loaded"],
        "sealed_hidden_panel_absent": not protocol[
            "sealed_hidden_goal_panel_loaded"
        ],
        "task_reward_unused": not protocol["task_reward_used"],
    }
    artifact = args.output / protocol["outputs"]["artifact"]
    atomic_npz(
        artifact,
        task_id=np.asarray([row["task_id"] for row in rows], np.int16),
        episode=np.asarray([row["episode"] for row in rows], np.int16),
        command_index=np.asarray([
            row["command_index"] for row in rows
        ], np.int16),
        primary=np.asarray([
            row["primary_continuation_dominant"] for row in rows
        ], bool),
        uniform_weight=np.asarray([
            row["uniform_mean"]["member_weights"] for row in rows
        ], np.float64),
        tempered_weight=np.asarray([
            row["correlation_tempered"]["member_weights"] for row in rows
        ], np.float64),
        exact_weight=np.asarray([
            row["exact_bayes"]["member_weights"] for row in rows
        ], np.float64),
        original_min_gap=np.asarray([
            row["original_pessimistic_min"]["selected_minus_target_gap"]
            for row in rows
        ], np.float32),
        uniform_gap=np.asarray([
            row["uniform_mean"]["selected_minus_target_gap"] for row in rows
        ], np.float32),
        tempered_gap=np.asarray([
            row["correlation_tempered"]["selected_minus_target_gap"]
            for row in rows
        ], np.float32),
        exact_gap=np.asarray([
            row["exact_bayes"]["selected_minus_target_gap"] for row in rows
        ], np.float32),
    )
    report = {
        "schema_version": 1,
        "revision": REVISION,
        "claim_level": protocol["claim_level"],
        "declared_deviations": protocol["declared_deviations"],
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256(args.protocol),
        "identity_replay_report": str(identity_report.resolve()),
        "identity_replay_report_sha256": sha256(identity_report),
        "artifact": str(artifact.resolve()),
        "artifact_sha256": sha256(artifact),
        "rows": rows,
        "primary_summary": {
            "roots": len(primary),
            "evidence_eligible_roots": len(eligible),
            "command_zero_controls": len(zero),
            "tempered_gap_reductions": int(reductions),
            "tempered_evidence_induced_pairwise_reversals": int(reversals),
            "exact_bayes_gap_reductions": int(exact_reductions),
            "exact_bayes_evidence_induced_pairwise_reversals": int(
                exact_reversals
            ),
            "diagnostic_reading": reading,
        },
        "checks": checks,
        "passed": all(checks.values()),
        "model_parameters_changed": False,
        "planner_choices_changed": False,
        "training_performed": False,
        "branching_rollouts_performed": False,
        "native_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
        "task_gradient_updates": 0,
        "oracle_inputs": protocol["oracle_inputs"],
    }
    atomic_json(report_path, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        raise RuntimeError(f"R66 diagnostic failed: {checks}")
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
        run(args)


if __name__ == "__main__":
    main()
