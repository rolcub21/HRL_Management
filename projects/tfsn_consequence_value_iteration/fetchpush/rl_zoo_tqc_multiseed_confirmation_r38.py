#!/usr/bin/env python3
"""Prospective paired FetchPush confirmation for TF-SN preparation seeds 0-2."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import point1_transfer as transfer
from . import rl_zoo_tqc_transfer_multiseed_r37 as r37
from . import rl_zoo_tqc_transfer_r33 as r33
from projects.tfsn_consequence_value_iteration.pointmaze.fields import TaskFields


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL_PATH = HERE / "FETCHPUSH_MULTISEED_CONFIRMATION_PROTOCOL_R38.json"


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (ROOT / path).resolve()


def goal_coordinates_sha256(goals: list) -> str:
    canonical = json.dumps(goals, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _artifact_paths(root: Path) -> dict[str, Path]:
    return {
        "factorized_consequence": root / "models/factorized_consequence.pt",
        "recorded_graph": root / "runtime/recorded_graph.npz",
        "mobility": root / "runtime/mobility.pt",
        "bridges": root / "runtime/bridges.npz",
    }


def protocol() -> dict:
    value = json.loads(PROTOCOL_PATH.read_text())
    checks = {
        "protocol_id": value["protocol_id"]
        == "fetchpush_R31_checkpoint_paired_three_preparation_seed_confirmation_r38",
        "status": value["status"]
        == "design_frozen_before_panel_generation_coordinate_hash_frozen_before_outcomes",
        "freeze_chronology": value["freeze_chronology"] == {
            "design_and_aggregation_frozen_before_panel_generation": True,
            "goal_coordinates_generated_after_design_freeze": True,
            "goal_coordinates_hash_appended_before_evaluation": True,
            "evaluation_outcomes_accessed_at_coordinate_hash_freeze": False,
        },
        "seeds": value["preparation_seeds"] == [0, 1, 2],
        "replication_unit": value["replication_unit"] == "TF_SN_preparation_seed",
        "method_reference": transfer.sha256(resolve(value["method_reference"]))
        == value["method_reference_sha256"],
        "confirmation_reference": transfer.sha256(
            resolve(value["confirmation_reference"])
        )
        == value["confirmation_reference_sha256"],
        "seed0_protocol": transfer.sha256(resolve(value["seed0_protocol"]))
        == value["seed0_protocol_sha256"],
        "multiseed_protocol": transfer.sha256(
            resolve(value["multiseed_preparation_protocol"])
        )
        == value["multiseed_preparation_protocol_sha256"],
        "implementation": transfer.sha256(resolve(value["implementation"]))
        == value["implementation_sha256"],
        "development_panel": transfer.sha256(resolve(value["development_panel"]))
        == value["development_panel_sha256"],
        "R34_panel": transfer.sha256(resolve(
            value["previous_evidence_known_at_freeze"]["R34_panel"]
        ))
        == value["previous_evidence_known_at_freeze"]["R34_panel_sha256"],
        "R34_result": transfer.sha256(resolve(
            value["previous_evidence_known_at_freeze"]["R34_result"]
        ))
        == value["previous_evidence_known_at_freeze"]["R34_result_sha256"],
        "R36_result": transfer.sha256(resolve(
            value["previous_evidence_known_at_freeze"]["R36_result"]
        ))
        == value["previous_evidence_known_at_freeze"]["R36_result_sha256"],
        "fresh_goal_seed": value["confirmation_goal_seed"] == 17_037_001,
        "fresh_reset_seed": value["confirmation_reset_seed"] == 17_038_001,
        "goal_count": value["goal_count"] == 9,
        "goal_coordinates_hash_declared": len(
            value["confirmation_panel"]["goal_coordinates_sha256"]
        ) == 64,
        "episodes": value["episodes_per_goal"] == 8,
        "evaluation_steps_per_seed": value["goal_count"]
        * value["episodes_per_goal"]
        * value["primitive_steps_per_episode"]
        == value["evaluation_environment_steps_per_preparation_seed"]
        == 14_400,
        "evaluation_steps_all": value[
            "evaluation_environment_steps_all_preparation_seeds"
        ]
        == 43_200,
        "evaluation_device": value["evaluation_inference_device"] == "cuda",
        "one_shot": value["evaluation_attempts_per_preparation_seed"] == 1
        and value["automatic_rerun_permitted"] is False,
        "all_seeds": value["all_prespecified_seeds_required"] is True
        and value["early_stopping_permitted"] is False
        and value["seed_exclusion_or_replacement_permitted"] is False,
        "headline": value["estimands"]["headline"]
        == "equal_seed_mean_final_acquisition_rate",
        "equal_seed_aggregation": value["estimands"]["aggregation"]
        == "arithmetic_mean_of_seed_level_estimands_with_equal_weight_per_preparation_seed",
        "no_tests": value["estimands"][
            "confidence_intervals_or_hypothesis_tests"
        ]
        is False,
        "no_hidden_input": value[
            "hidden_goal_visible_to_planner_executor_or_models"
        ]
        is False,
        "zero_task_updates": value["task_gradient_updates"] == 0,
        "no_efficiency_claim": value["fetchpush_efficiency_claim_permitted"]
        is False,
        "no_oracles": value["oracle_inputs"] == [],
    }
    correction = value["R37_execution_validation_accounting_correction"]
    checks.update({
        "correction_bootstrap": correction[
            "realized_bootstrap_validation_environment_steps"
        ]
        == 700,
        "correction_alignment": correction[
            "realized_alignment_acquisition_validation_environment_steps"
        ]
        == correction["realized_alignment_return_validation_environment_steps"]
        == 400,
        "correction_total": correction[
            "realized_total_validation_environment_steps_per_new_seed"
        ]
        == 1_500,
        "no_more_validation": correction["additional_validation_authorized"]
        is False,
        "primary_unchanged": correction[
            "primary_preparation_environment_steps_per_seed_unchanged"
        ]
        == 3_600_000,
    })
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R38 confirmation protocol changed: {failed}")
    return value


def result_paths(value: dict | None = None) -> dict[str, Path]:
    value = protocol() if value is None else value
    root = resolve(value["result_root"])
    return {
        "root": root,
        "panel": resolve(value["confirmation_panel"]["artifact"]),
        "aggregate": root / "aggregate.json",
    }


def seed_paths(preparation_seed: int, value: dict | None = None) -> dict[str, Path]:
    value = protocol() if value is None else value
    seed = int(preparation_seed)
    if seed not in value["preparation_seeds"]:
        raise ValueError("R38 preparation seed must be 0, 1, or 2")
    root = result_paths(value)["root"] / f"seed{seed}"
    return {
        "root": root,
        "started": root / "evaluation_started.json",
        "summary": root / "summary.json",
    }


def _verify_preparation(value: dict, preparation_seed: int) -> dict:
    seed = int(preparation_seed)
    declared = value["preparations"][str(seed)]
    summary_path = resolve(declared["summary"])
    root = resolve(declared["root"])
    summary = json.loads(summary_path.read_text())
    checks = {
        "summary_hash": transfer.sha256(summary_path) == declared["summary_sha256"],
        "ready": summary.get("ready_for_evaluation") is True,
        "rows": int(summary.get("rows", -1)) == 36_000,
        "checkpoint": summary.get("executor_binding", {}).get(
            "executor_checkpoint_sha256"
        )
        == value["executor_checkpoint_sha256"],
        "hidden_goals": summary.get("hidden_goals_accessed") is False,
        "task_reward": summary.get("task_reward_used") is False,
        "environment_reward": summary.get("environment_reward_consumed") is False,
        "task_updates": int(summary.get("task_gradient_updates", -1)) == 0,
        "seed_identity": (
            seed == 0 and summary.get("preparation_seed") in (None, 0)
        )
        or summary.get("preparation_seed") == seed,
    }
    for name, path in _artifact_paths(root).items():
        checks[f"artifact_{name}"] = (
            path.is_file()
            and transfer.sha256(path) == declared[f"{name}_sha256"]
        )
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R38 preparation seed {seed} changed: {failed}")
    return {
        "preparation_seed": seed,
        "summary": str(summary_path.resolve()),
        "summary_sha256": declared["summary_sha256"],
        "root": str(root.resolve()),
        "checks": checks,
    }


def _verify_accounting_correction(value: dict) -> dict:
    correction = value["R37_execution_validation_accounting_correction"]
    checks = {}
    realized = {}
    for name, artifact in correction["artifacts"].items():
        path = resolve(artifact["path"])
        checks[f"hash_{name}"] = transfer.sha256(path) == artifact["sha256"]
        report = json.loads(path.read_text())
        checks[f"passed_{name}"] = report.get("passed") is True
        steps = int(report.get("validation_environment_steps_development_only", -1))
        realized[name] = steps
    checks.update({
        "seed1_bootstrap_steps": realized["seed1_bootstrap"] == 700,
        "seed2_bootstrap_steps": realized["seed2_bootstrap"] == 700,
        "seed1_alignment_steps": realized["seed1_acquisition"]
        + realized["seed1_return"]
        == 800,
        "seed2_alignment_steps": realized["seed2_acquisition"]
        + realized["seed2_return"]
        == 800,
    })
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R37 accounting correction evidence changed: {failed}")
    return {
        "passed": True,
        "checks": checks,
        "realized_environment_steps": realized,
        "realized_total_per_new_seed": 1_500,
        "additional_validation_required": False,
    }


def verify_handoff() -> dict:
    value = protocol()
    preparations = {
        str(seed): _verify_preparation(value, seed)
        for seed in value["preparation_seeds"]
    }
    artifact_hash_sets = {
        name: {
            value["preparations"][str(seed)][f"{name}_sha256"]
            for seed in value["preparation_seeds"]
        }
        for name in ("factorized_consequence", "recorded_graph", "mobility", "bridges")
    }
    if any(len(hashes) != 3 for hashes in artifact_hash_sets.values()):
        raise RuntimeError("R38 preparations are not artifact-independent")
    return {
        "passed": True,
        "preparations": preparations,
        "three_distinct_artifacts_per_type": True,
        "accounting_correction": _verify_accounting_correction(value),
    }


def configure_seed(preparation_seed: int) -> dict:
    seed = int(preparation_seed)
    if seed == 0:
        r37.restore_seed0_stream_implementations()
        return r33.configure()
    return r37.configure(seed)


def _verify_panel(value: dict, panel: dict) -> None:
    expected = value["confirmation_panel"]
    checks = {
        "protocol": panel.get("protocol_id") == value["protocol_id"],
        "protocol_hash": panel.get("protocol_sha256")
        == transfer.sha256(PROTOCOL_PATH),
        "status": panel.get("status")
        == "frozen_before_R38_multiseed_outcome_evaluation",
        "panel": panel.get("confirmation_panel") is True,
        "goal_seed": panel.get("goal_seed") == value["confirmation_goal_seed"],
        "reset_seed": panel.get("reset_seed") == value["confirmation_reset_seed"],
        "goal_count": len(panel.get("goals_xyz", [])) == value["goal_count"],
        "unique_goals": len({
            tuple(goal) for goal in panel.get("goals_xyz", [])
        })
        == value["goal_count"],
        "goal_coordinates_hash": goal_coordinates_sha256(
            panel.get("goals_xyz", [])
        )
        == expected["goal_coordinates_sha256"],
        "episodes": panel.get("episodes_per_goal") == value["episodes_per_goal"],
        "generation": panel.get("generation_rule") == expected["generation_rule"],
        "development_disjoint": panel.get("development_exact_coordinate_overlap")
        == 0,
        "R34_disjoint": panel.get("R34_exact_coordinate_overlap") == 0,
        "outcome_blind": panel.get("outcomes_accessed_for_selection") is False,
        "paired": panel.get("same_goals_and_reset_rows_for_all_preparation_seeds")
        is True,
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R38 panel changed: {failed}")


def freeze_panel() -> dict:
    value = protocol()
    verify_handoff()
    paths = result_paths(value)
    if paths["panel"].is_file():
        panel = json.loads(paths["panel"].read_text())
        _verify_panel(value, panel)
        return panel
    development = json.loads(resolve(value["development_panel"]).read_text())
    R34 = json.loads(resolve(
        value["previous_evidence_known_at_freeze"]["R34_panel"]
    ).read_text())
    development_goals = {tuple(goal) for goal in development["goals_xyz"]}
    R34_goals = {tuple(goal) for goal in R34["goals_xyz"]}
    configure_seed(0)
    env = transfer.make_env(
        transfer.TASK, int(transfer.PROTOCOL["episode_primitive_steps"])
    )
    goals = []
    try:
        for index in range(int(value["goal_count"])):
            observation, _info = env.reset(
                seed=int(value["confirmation_goal_seed"]) + index
            )
            goals.append(np.asarray(
                observation["desired_goal"], np.float64
            ).tolist())
    finally:
        env.close()
    panel = {
        "schema_version": 1,
        "protocol_id": value["protocol_id"],
        "protocol_sha256": transfer.sha256(PROTOCOL_PATH),
        "status": "frozen_before_R38_multiseed_outcome_evaluation",
        "confirmation_panel": True,
        "goal_seed": int(value["confirmation_goal_seed"]),
        "goal_seed_range_inclusive": expected_range(value),
        "reset_seed": int(value["confirmation_reset_seed"]),
        "reset_seed_rule": value["confirmation_panel"]["reset_seed_rule"],
        "episodes_per_goal": int(value["episodes_per_goal"]),
        "generation_rule": value["confirmation_panel"]["generation_rule"],
        "goals_xyz": goals,
        "development_panel_sha256": value["development_panel_sha256"],
        "R34_panel_sha256": value["previous_evidence_known_at_freeze"][
            "R34_panel_sha256"
        ],
        "development_exact_coordinate_overlap": int(sum(
            tuple(goal) in development_goals for goal in goals
        )),
        "R34_exact_coordinate_overlap": int(sum(
            tuple(goal) in R34_goals for goal in goals
        )),
        "outcomes_accessed_for_selection": False,
        "same_goals_and_reset_rows_for_all_preparation_seeds": True,
        "preparation_seeds": list(value["preparation_seeds"]),
    }
    _verify_panel(value, panel)
    transfer.atomic_json(paths["panel"], panel)
    return panel


def expected_range(value: dict) -> list[int]:
    begin = int(value["confirmation_goal_seed"])
    return [begin, begin + int(value["goal_count"]) - 1]


def _create_attempt_marker(path: Path, value: dict, panel_path: Path, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    marker = {
        "schema_version": 1,
        "protocol_id": value["protocol_id"],
        "protocol_sha256": transfer.sha256(PROTOCOL_PATH),
        "panel_sha256": transfer.sha256(panel_path),
        "preparation_seed": int(seed),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "single_R38_evaluation_attempt_started",
        "goals": int(value["goal_count"]),
        "episodes_per_goal": int(value["episodes_per_goal"]),
    }
    try:
        with path.open("x") as stream:
            stream.write(json.dumps(marker, indent=2, sort_keys=True) + "\n")
    except FileExistsError as error:
        raise RuntimeError(
            f"R38 seed {seed} evaluation was already started; rerun forbidden"
        ) from error


def _seed_estimands(rows: list[dict], episodes: int) -> dict:
    acquisition = transfer.acquisition_summary(rows, episodes)
    returns = [
        float(row["conditional_return"])
        for row in rows if row["conditional_return"] is not None
    ]
    acquired = int(sum(row["acquired"] for row in rows))
    return {
        "acquisition_at_1": acquisition["acquisition_by_episode"][0][
            "acquisition_rate"
        ],
        "acquisition_at_5": acquisition["acquisition_by_episode"][4][
            "acquisition_rate"
        ],
        "acquisition_at_8": acquisition["acquisition_by_episode"][7][
            "acquisition_rate"
        ],
        "final_acquired_goals": acquired,
        "final_acquisition_rate": float(acquired / len(rows)),
        "mean_end_to_end_success": acquisition["mean_end_to_end_success"],
        "task_mean_conditional_return": (
            float(np.mean(returns)) if returns else None
        ),
        "conditional_return_contributing_goals": len(returns),
        "conditional_return_total_goals": len(rows),
        "acquisition_by_episode": acquisition["acquisition_by_episode"],
        "end_to_end_by_episode": acquisition["end_to_end_by_episode"],
    }


def evaluate_seed(preparation_seed: int, device: str) -> dict:
    value = protocol()
    verify_handoff()
    if device != value["evaluation_inference_device"]:
        raise RuntimeError(
            "R38 evaluation device is frozen to "
            f"{value['evaluation_inference_device']}, got {device}"
        )
    seed = int(preparation_seed)
    paths = seed_paths(seed, value)
    panel_path = result_paths(value)["panel"]
    if not panel_path.is_file():
        raise RuntimeError("freeze the R38 panel before evaluation")
    panel = json.loads(panel_path.read_text())
    _verify_panel(value, panel)
    if paths["summary"].is_file():
        raise RuntimeError(f"R38 seed {seed} result already exists; rerun forbidden")
    configure_seed(seed)
    _create_attempt_marker(paths["started"], value, panel_path, seed)

    planner = transfer.load_runtime("full", "final", device)
    env = transfer.make_env(
        transfer.TASK, int(transfer.PROTOCOL["episode_primitive_steps"])
    )
    executor = transfer.executor_instance()
    episodes = int(value["episodes_per_goal"])
    horizon = int(transfer.PROTOCOL["derived_command_horizon"])
    rows = []
    try:
        for goal_index, raw_goal in enumerate(panel["goals_xyz"]):
            goal = np.asarray(raw_goal, np.float64)
            planner.reset_task_memory()
            fields = TaskFields(planner.sigma, 2)
            successes = []
            first = None
            for episode in range(episodes):
                observation = transfer._reset(
                    env,
                    int(value["confirmation_reset_seed"])
                    + goal_index * 10_000 + episode,
                )
                transfer.set_hidden_goal(env, goal)
                transfer.hide_native_target(env)
                planner.begin_episode()
                episode_success = False
                for command_index in range(horizon):
                    state, _xy, _view = transfer.state_from_observation(observation)
                    command, _diagnostic = planner.choose(
                        state, command_index, fields
                    )
                    primitive, path_xy, rewards = transfer._execute(
                        env, executor, command, hidden_goal=goal
                    )
                    observation = env.unwrapped._get_obs()
                    endpoint = primitive[-1]
                    planner.observe_transition(state, command, endpoint)
                    fields.extend(path_xy, rewards)
                    planner.observe_passage(path_xy, rewards)
                    episode_success = episode_success or bool(np.any(rewards > 0))
                planner.end_episode(fields.contacted, endpoint[:2])
                if episode_success and first is None:
                    first = episode
                successes.append(bool(episode_success))
            row = {
                "goal_index": int(goal_index),
                "goal_xyz": goal.tolist(),
                # Keep the canonical R33/R34 field consumed by
                # point1_transfer.acquisition_summary.  The explicit alias
                # documents that the stored value is zero based.
                "first_contact_episode": first,
                "first_contact_episode_zero_based": first,
                "successes": successes,
                "acquired": first is not None,
                "conditional_return": (
                    float(np.mean(successes[first + 1:]))
                    if first is not None and first + 1 < len(successes)
                    else None
                ),
                "conditional_return_episode_count": (
                    len(successes) - first - 1 if first is not None else 0
                ),
                "planner_diagnostics": planner.diagnostics(),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    finally:
        env.close()

    estimands = _seed_estimands(rows, episodes)
    report = {
        "schema_version": 1,
        "protocol": str(PROTOCOL_PATH.resolve()),
        "protocol_sha256": transfer.sha256(PROTOCOL_PATH),
        "protocol_id": value["protocol_id"],
        "claim_level": value["claim_level"],
        "declared_deviations": value["declared_deviations"],
        "oracle_inputs": [],
        "phase": "fresh_paired_multiseed_hidden_goal_confirmation",
        "preparation_seed": seed,
        "preparation_summary": value["preparations"][str(seed)]["summary"],
        "preparation_summary_sha256": value["preparations"][str(seed)][
            "summary_sha256"
        ],
        "executor_checkpoint_sha256": value["executor_checkpoint_sha256"],
        "panel": str(panel_path.resolve()),
        "panel_sha256": transfer.sha256(panel_path),
        "confirmation_attempts": 1,
        "goals": len(rows),
        "episodes_per_goal": episodes,
        "evaluation_environment_steps": int(
            len(rows) * episodes * value["primitive_steps_per_episode"]
        ),
        "evaluation_inference_device": device,
        "task_gradient_updates": 0,
        "hidden_goal_accessed_by_evaluator": True,
        "hidden_goal_accessed_by_planner_executor_or_models": False,
        "same_goals_and_reset_rows_for_all_preparation_seeds": True,
        "confirmation_panel_accessed": True,
        "confirmation_outcomes_accessed": True,
        "goal_generation_outcomes_consulted": False,
        "estimands": estimands,
        "rows": rows,
        "success_radius_role": "evaluator_only",
        "executor_budget": transfer.executor_budget_report(),
    }
    transfer.atomic_json(paths["summary"], report)
    print(json.dumps(report, indent=2))
    return report


def _distribution(values: list[float]) -> dict:
    array = np.asarray(values, np.float64)
    return {
        "seed_values": [float(item) for item in array],
        "mean": float(array.mean()),
        "sample_standard_deviation": float(array.std(ddof=1)),
        "minimum": float(array.min()),
        "maximum": float(array.max()),
        "preparation_seed_count": int(len(array)),
    }


def _verify_seed_report(value: dict, panel_path: Path, report: dict, seed: int) -> None:
    estimands = report.get("estimands", {})
    rows = report.get("rows", [])
    checks = {
        "seed": report.get("preparation_seed") == seed,
        "protocol": report.get("protocol_sha256") == transfer.sha256(PROTOCOL_PATH),
        "panel": report.get("panel_sha256") == transfer.sha256(panel_path),
        "attempts": report.get("confirmation_attempts") == 1,
        "goals": report.get("goals") == value["goal_count"] == len(rows),
        "episodes": report.get("episodes_per_goal") == value["episodes_per_goal"],
        "steps": report.get("evaluation_environment_steps")
        == value["evaluation_environment_steps_per_preparation_seed"],
        "device": report.get("evaluation_inference_device")
        == value["evaluation_inference_device"],
        "task_updates": report.get("task_gradient_updates") == 0,
        "hidden_input": report.get(
            "hidden_goal_accessed_by_planner_executor_or_models"
        ) is False,
        "paired": report.get(
            "same_goals_and_reset_rows_for_all_preparation_seeds"
        ) is True,
        "outcomes": report.get("confirmation_outcomes_accessed") is True,
        "selection": report.get("goal_generation_outcomes_consulted") is False,
        "estimands": all(name in estimands for name in (
            "acquisition_at_1",
            "acquisition_at_5",
            "acquisition_at_8",
            "final_acquired_goals",
            "final_acquisition_rate",
            "mean_end_to_end_success",
            "task_mean_conditional_return",
        )),
        "row_episode_lengths": all(
            len(row.get("successes", [])) == value["episodes_per_goal"]
            for row in rows
        ),
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R38 result for preparation seed {seed} changed: {failed}")


def aggregate() -> dict:
    value = protocol()
    verify_handoff()
    paths = result_paths(value)
    panel = json.loads(paths["panel"].read_text())
    _verify_panel(value, panel)
    reports = []
    for seed in value["preparation_seeds"]:
        path = seed_paths(seed, value)["summary"]
        if not path.is_file():
            raise RuntimeError("all three R38 seed evaluations are required")
        report = json.loads(path.read_text())
        _verify_seed_report(value, paths["panel"], report, seed)
        reports.append(report)

    names = (
        "acquisition_at_1",
        "acquisition_at_5",
        "final_acquisition_rate",
        "mean_end_to_end_success",
    )
    distributions = {
        name: _distribution([
            float(report["estimands"][name]) for report in reports
        ])
        for name in names
    }
    conditional = [
        float(report["estimands"]["task_mean_conditional_return"])
        for report in reports
        if report["estimands"]["task_mean_conditional_return"] is not None
    ]
    raw_acquired = int(sum(
        report["estimands"]["final_acquired_goals"] for report in reports
    ))
    report = {
        "schema_version": 1,
        "protocol": str(PROTOCOL_PATH.resolve()),
        "protocol_sha256": transfer.sha256(PROTOCOL_PATH),
        "protocol_id": value["protocol_id"],
        "claim_level": value["claim_level"],
        "panel": str(paths["panel"].resolve()),
        "panel_sha256": transfer.sha256(paths["panel"]),
        "preparation_seeds": list(value["preparation_seeds"]),
        "replication_unit": value["replication_unit"],
        "all_prespecified_seeds_included": True,
        "headline_estimand": "equal_seed_mean_final_acquisition_rate",
        "headline": distributions["final_acquisition_rate"],
        "secondary_estimands": {
            "acquisition_at_1": distributions["acquisition_at_1"],
            "acquisition_at_5": distributions["acquisition_at_5"],
            "mean_end_to_end_success": distributions[
                "mean_end_to_end_success"
            ],
            "task_mean_conditional_return": (
                _distribution(conditional) if conditional else None
            ),
        },
        "conditional_return_defined_seed_count": len(conditional),
        "conditional_return_total_seed_count": len(reports),
        "raw_acquired_goal_seed_cells": raw_acquired,
        "raw_total_goal_seed_cells": int(value["goal_count"] * len(reports)),
        "raw_cell_fraction_descriptive_only": float(
            raw_acquired / (value["goal_count"] * len(reports))
        ),
        "confidence_intervals_or_hypothesis_tests": False,
        "individual_seed_results": [
            {
                "preparation_seed": item["preparation_seed"],
                "summary": str(seed_paths(item["preparation_seed"], value)["summary"]),
                "summary_sha256": transfer.sha256(
                    seed_paths(item["preparation_seed"], value)["summary"]
                ),
                "estimands": item["estimands"],
            }
            for item in reports
        ],
        "R34_and_R36_excluded_from_aggregate": True,
        "evaluation_environment_steps_total": int(
            sum(item["evaluation_environment_steps"] for item in reports)
        ),
        "task_gradient_updates": 0,
    }
    transfer.atomic_json(paths["aggregate"], report)
    print(json.dumps(report, indent=2))
    return report


def audit() -> dict:
    value = protocol()
    handoff = verify_handoff()
    paths = result_paths(value)
    panel = None
    if paths["panel"].is_file():
        panel = json.loads(paths["panel"].read_text())
        _verify_panel(value, panel)
    seeds = {}
    for seed in value["preparation_seeds"]:
        seed_path = seed_paths(seed, value)
        seeds[str(seed)] = {
            "attempt_started": seed_path["started"].is_file(),
            "complete": seed_path["summary"].is_file(),
        }
    complete = all(item["complete"] for item in seeds.values())
    next_action = (
        "freeze_panel"
        if panel is None
        else "aggregate_completed_results"
        if complete and not paths["aggregate"].is_file()
        else "record_complete_no_rerun"
        if paths["aggregate"].is_file()
        else "evaluate_each_incomplete_prespecified_seed_once"
    )
    report = {
        "schema_version": 1,
        "passed": True,
        "protocol_id": value["protocol_id"],
        "protocol_sha256": transfer.sha256(PROTOCOL_PATH),
        "handoff": handoff,
        "panel_frozen": panel is not None,
        "panel_sha256": transfer.sha256(paths["panel"]) if panel else None,
        "preparation_seed_evaluations": seeds,
        "aggregate_complete": paths["aggregate"].is_file(),
        "R37_validation_accounting_corrected_to_steps_per_new_seed": 1_500,
        "additional_validation_required": False,
        "next_action": next_action,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command", choices=("audit", "freeze-panel", "evaluate-seed", "aggregate")
    )
    parser.add_argument("--preparation-seed", type=int, choices=(0, 1, 2))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.command == "audit":
        audit()
    elif args.command == "freeze-panel":
        print(json.dumps(freeze_panel(), indent=2))
    elif args.command == "evaluate-seed":
        if args.preparation_seed is None:
            parser.error("evaluate-seed requires --preparation-seed")
        evaluate_seed(args.preparation_seed, args.device)
    else:
        aggregate()


if __name__ == "__main__":
    main()
