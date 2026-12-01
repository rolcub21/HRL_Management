#!/usr/bin/env python3
"""R56: nonbenchmark 20-command budget diagnostic for frozen R55."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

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
    stochastic_landing_router_r39 as r39,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    target_candidate_router_r55 as r55,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_bootstrap import (
    atomic_json,
)
from projects.tfsn_consequence_value_iteration.shared.stochastic_landing_backup import (
    LandingAlias,
    TorchStochasticFirstArrival,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = HERE / "EXTENDED_BUDGET_DIAGNOSTIC_PROTOCOL_R56.json"
REVISION = "tfsn_ogbench_antmaze_large_r55_extended_budget_diagnostic_r56"


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_protocol(path: Path = PROTOCOL) -> dict:
    value = json.loads(Path(path).read_text())
    expected = {
        "protocol_id": REVISION,
        "evaluation_revision": REVISION,
        "base_method_revision": r55.REVISION,
        "model_parameters_changed": False,
        "training_performed": False,
        "native_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
    }
    for key, item in expected.items():
        if value.get(key) != item:
            raise RuntimeError(f"R56 protocol has another {key}")
    execution = value["execution"]
    checks = {
        "H_is_T_over_tau": int(execution["commands_per_episode"])
        == int(execution["primitive_steps_per_episode"])
        // int(execution["fixed_command_duration"]),
        "twenty_commands": int(execution["commands_per_episode"]) == 20,
        "two_thousand_steps": int(execution["primitive_steps_per_episode"])
        == 2000,
        "tau_unchanged": int(execution["fixed_command_duration"]) == 100,
        "nonbenchmark": execution["canonical_benchmark_budget"] is False,
    }
    if not all(checks.values()):
        raise RuntimeError(f"R56 budget contract changed: {checks}")
    for item in value["pinned_inputs"].values():
        pinned = resolve(item["path"])
        if r39.sha256(pinned) != item["sha256"]:
            raise RuntimeError(f"R56 pinned input changed: {pinned}")
    return value


class ExtendedBudgetTargetPlanner(r55.ExactTargetCandidatePlanner):
    method_revision = REVISION
    planner_name = "R56_R55_exact_target_router_extended_20_command_diagnostic"


def load_runtime(args, protocol):
    planner, executor, env, summary = r44.r36.r29.load_runtime(
        args,
        protocol,
        planner_class=ExtendedBudgetTargetPlanner,
        method_revision=REVISION,
        planner_name=ExtendedBudgetTargetPlanner.planner_name,
    )
    arrays = r54.load_transitions(args.preparation, planner.graph)
    bridge_index, bridge_mass, recorded_index, recorded_mass, alive, report = arrays
    solver = TorchStochasticFirstArrival(
        bridge_index,
        bridge_mass,
        recorded_index,
        recorded_mass,
        planner.graph.source_index,
        planner.graph.endpoint_index,
        alive,
        planner.graph.edge_reliability,
        args.device,
    )
    planner.configure_stochastic_solver(
        solver,
        LandingAlias(
            planner.graph.nodes[:, :2], float(report["landing_alias_radius_m"])
        ),
        report,
    )
    return planner, executor, env, summary


def _original_outcomes(summary: dict) -> dict[tuple[int, int], tuple[bool, bool]]:
    return {
        (int(row["task_id"]), int(episode["episode"])): (
            bool(episode["R40"]["success"]),
            bool(episode["direct_XY"]["success"]),
        )
        for row in summary["rows"]
        for episode in row["episodes"]
    }


def _by_ten(controller: dict) -> bool:
    steps = controller.get("primitive_steps_to_goal")
    return bool(controller["success"] and steps is not None and int(steps) <= 1000)


def _paired_at_ten(episodes: list[dict]) -> dict:
    routed = np.asarray([_by_ten(row["R40"]) for row in episodes], bool)
    direct = np.asarray([_by_ten(row["direct_XY"]) for row in episodes], bool)
    test = r41.exact_mcnemar(routed, direct)
    return {
        **test,
        "paired_episodes": int(len(episodes)),
        "R56_success_rate_by_command_10": float(routed.mean()),
        "direct_XY_success_rate_by_command_10": float(direct.mean()),
        "both_success": int(np.sum(routed & direct)),
        "both_fail": int(np.sum(~routed & ~direct)),
    }


def _group_summary(
    named_episodes: list[tuple[tuple[int, int], dict]],
    original: dict[tuple[int, int], tuple[bool, bool]],
) -> dict:
    keys = [key for key, _episode in named_episodes]
    routed_10 = np.asarray([_by_ten(row["R40"]) for _, row in named_episodes])
    routed_20 = np.asarray([row["R40"]["success"] for _, row in named_episodes])
    direct_10 = np.asarray([_by_ten(row["direct_XY"]) for _, row in named_episodes])
    direct_20 = np.asarray([row["direct_XY"]["success"] for _, row in named_episodes])
    converted = [
        key for key, success in zip(keys, routed_20)
        if (not original[key][0]) and bool(success)
    ]
    still_failed = [key for key, success in zip(keys, routed_20) if not success]
    steps = [
        int(row["R40"]["primitive_steps_to_goal"])
        for _, row in named_episodes
        if row["R40"]["success"]
    ]
    return {
        "episodes": int(len(named_episodes)),
        "R56_successes_by_command_10": int(routed_10.sum()),
        "R56_success_rate_by_command_10": (
            float(routed_10.mean()) if len(routed_10) else None
        ),
        "R56_successes_by_command_20": int(routed_20.sum()),
        "R56_success_rate_by_command_20": (
            float(routed_20.mean()) if len(routed_20) else None
        ),
        "direct_successes_by_command_10": int(direct_10.sum()),
        "direct_success_rate_by_command_10": (
            float(direct_10.mean()) if len(direct_10) else None
        ),
        "direct_successes_by_command_20": int(direct_20.sum()),
        "direct_success_rate_by_command_20": (
            float(direct_20.mean()) if len(direct_20) else None
        ),
        "original_R55_failure_conversions": int(len(converted)),
        "converted_episode_keys": [list(key) for key in converted],
        "remaining_failure_episode_keys": [list(key) for key in still_failed],
        "R56_success_steps": {
            "count": int(len(steps)),
            "mean": float(np.mean(steps)) if steps else None,
            "median": float(np.median(steps)) if steps else None,
            "maximum": int(max(steps)) if steps else None,
        },
    }


def audit(args) -> dict:
    protocol = load_protocol(args.protocol)
    r44_protocol = r44.load_protocol(args.r44_protocol)
    panel_args = argparse.Namespace(**vars(args))
    panel_args.protocol = args.r44_protocol
    panel = r44.load_panel(panel_args, r44_protocol)
    r55_summary = json.loads(
        resolve(protocol["pinned_inputs"]["R55_summary"]["path"]).read_text()
    )
    original = _original_outcomes(r55_summary)
    failures = [key for key, (routed, _direct) in original.items() if not routed]
    direct_only = [
        key for key, (routed, direct) in original.items() if not routed and direct
    ]
    both_fail = [
        key for key, (routed, direct) in original.items()
        if not routed and not direct
    ]
    prior_R54 = r55_summary["target_candidate_diagnostics"][
        "prior_R54_direct_only"
    ]["episode_keys"]
    checks = {
        "R55_summary_passed": r55_summary.get("passed") is True,
        "R55_gate_passed": r55_summary.get("development_gate_passed") is True,
        "twenty_one_original_R55_failures": len(failures) == 21,
        "twelve_original_R55_direct_only": len(direct_only) == 12,
        "nine_original_R55_both_fail": len(both_fail) == 9,
        "thirteen_prior_R54_direct_only": len(prior_R54) == 13,
        "forty_frozen_R44_tasks": len(panel["tasks"]) == 40,
        "four_episodes_per_task": protocol["panel"]["episodes_per_task"] == 4,
        "H_is_twenty": protocol["execution"]["planner_horizon_commands"] == 20,
        "tau_is_unchanged": protocol["execution"]["fixed_command_duration"]
        == 100,
        "diagnostic_is_nonbenchmark": protocol["execution"][
            "canonical_benchmark_budget"
        ] is False,
        "model_parameters_unchanged": not protocol["model_parameters_changed"],
        "native_rows_absent": not protocol["native_task_rows_loaded"],
        "sealed_hidden_absent": not protocol["sealed_hidden_goal_panel_loaded"],
        "task_reward_absent": not protocol["task_reward_used"],
    }
    payload = {
        "schema_version": 1,
        "evaluation_revision": REVISION,
        "claim_level": protocol["claim_level"],
        "declared_deviations": protocol["declared_deviations"],
        "oracle_inputs": protocol["oracle_inputs"],
        "panel": str(args.panel.resolve()),
        "panel_sha256": r39.sha256(args.panel),
        "original_R55_failure_episode_keys": [list(key) for key in failures],
        "original_R55_direct_only_episode_keys": [
            list(key) for key in direct_only
        ],
        "original_R55_both_fail_episode_keys": [list(key) for key in both_fail],
        "prior_R54_direct_only_episode_keys": prior_R54,
        "checks": checks,
        "passed": all(checks.values()),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / "preflight.json", payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["passed"]:
        raise RuntimeError(f"R56 preflight failed: {checks}")
    return payload


def evaluate(args) -> dict:
    protocol = load_protocol(args.protocol)
    preflight = audit(args)
    r44_protocol = r44.load_protocol(args.r44_protocol)
    panel_args = argparse.Namespace(**vars(args))
    panel_args.protocol = args.r44_protocol
    panel = r44.load_panel(panel_args, r44_protocol)
    summary_path = args.output / "summary.json"
    if summary_path.is_file():
        saved = json.loads(summary_path.read_text())
        if saved.get("evaluation_revision") != REVISION:
            raise RuntimeError("saved R56 summary has another revision")
        print(json.dumps(saved, indent=2, sort_keys=True))
        return saved

    planner, executor, env, _summary = load_runtime(args, protocol)
    geodesic = r44.r37.r34.MazeVisibilityGeodesic(env.native)
    rows = []
    try:
        for task in panel["tasks"]:
            task_id = int(task["task_id"])
            task_path = args.output / f"task_{task_id:03d}.json"
            if task_path.is_file():
                row = json.loads(task_path.read_text())
                if row.get("evaluation_revision") != REVISION:
                    raise RuntimeError("saved R56 task has another revision")
                rows.append(row)
                continue
            episodes = []
            for episode in range(int(protocol["panel"]["episodes_per_task"])):
                seed = r44.r37.reset_seed(
                    int(protocol["execution"]["evaluation_seed"]),
                    task_id,
                    episode,
                )
                routed_state, routed_goal = r44.reset_self_drawn_task(
                    env, task, seed
                )
                routed = r44.routed_episode_from_reset(
                    protocol,
                    planner,
                    executor,
                    env,
                    geodesic,
                    routed_state,
                    routed_goal,
                    seed,
                )
                routed["controller"] = ExtendedBudgetTargetPlanner.planner_name
                routed["target_candidate_rows"] = list(
                    planner.target_candidate_rows
                )
                direct_state, direct_goal = r44.reset_self_drawn_task(
                    env, task, seed
                )
                direct = r44.direct_episode_from_reset(
                    protocol,
                    executor,
                    env,
                    geodesic,
                    direct_state,
                    direct_goal,
                    seed,
                )
                if not np.allclose(
                    routed_state, direct_state, rtol=0.0, atol=1e-7
                ):
                    raise RuntimeError("paired R56 controller starts differ")
                if not np.allclose(
                    routed_goal, direct_goal, rtol=0.0, atol=1e-7
                ):
                    raise RuntimeError("paired R56 noisy goals differ")
                episodes.append({
                    "episode": int(episode),
                    "reset_seed": int(seed),
                    "initial_states_match": True,
                    "noisy_goals_match": True,
                    "R40": routed,
                    "direct_XY": direct,
                })
            row = {
                "schema_version": 1,
                "evaluation_revision": REVISION,
                "method_revision_under_test": r55.REVISION,
                **task,
                "episodes": episodes,
                "paired_summary_at_20_commands": r41.paired_summary(episodes),
                "paired_summary_at_10_commands": _paired_at_ten(episodes),
            }
            atomic_json(task_path, row)
            rows.append(row)
            print(
                f"R56 task={task_id + 1}/40 "
                f"R56-H20@10={row['paired_summary_at_10_commands']['R56_success_rate_by_command_10']:.3f} "
                f"R56-H20@20={row['paired_summary_at_20_commands']['R40_success_rate']:.3f} "
                f"direct@20={row['paired_summary_at_20_commands']['direct_XY_success_rate']:.3f}",
                flush=True,
            )
    finally:
        env.close()

    episodes = [item for row in rows for item in row["episodes"]]
    named = [
        ((int(row["task_id"]), int(episode["episode"])), episode)
        for row in rows for episode in row["episodes"]
    ]
    r55_summary = json.loads(
        resolve(protocol["pinned_inputs"]["R55_summary"]["path"]).read_text()
    )
    original = _original_outcomes(r55_summary)
    prior_R54 = {
        tuple(int(value) for value in key)
        for key in preflight["prior_R54_direct_only_episode_keys"]
    }
    groups = {
        "all_160": named,
        "original_21_R55_failures": [
            row for row in named if not original[row[0]][0]
        ],
        "original_12_R55_direct_only": [
            row for row in named
            if not original[row[0]][0] and original[row[0]][1]
        ],
        "original_9_R55_and_direct_both_fail": [
            row for row in named
            if not original[row[0]][0] and not original[row[0]][1]
        ],
        "prior_13_R54_direct_only": [
            row for row in named if row[0] in prior_R54
        ],
    }
    group_summary = {
        name: _group_summary(value, original) for name, value in groups.items()
    }
    overall_20 = r41.paired_summary(episodes)
    overall_10 = _paired_at_ten(episodes)
    direct_by_10 = [
        _by_ten(episode["direct_XY"]) for episode in episodes
    ]
    original_direct = [original[key][1] for key, _episode in named]
    checks = {
        "forty_tasks": len(rows) == 40,
        "one_hundred_sixty_paired_episodes": len(episodes) == 160,
        "direct_first_ten_commands_match_pinned_R55": direct_by_10
        == original_direct,
        "R56_success_is_monotone_from_10_to_20": all(
            (not _by_ten(episode["R40"])) or episode["R40"]["success"]
            for episode in episodes
        ),
        "direct_success_is_monotone_from_10_to_20": all(
            (not _by_ten(episode["direct_XY"]))
            or episode["direct_XY"]["success"]
            for episode in episodes
        ),
        "all_R56_values_bounded": all(
            episode["R40"]["value_table_maximum"] <= 1.0 + 1e-6
            and episode["R40"]["value_table_minimum"] >= -1e-6
            for episode in episodes
        ),
        "all_rows_use_R56_controller": all(
            episode["R40"]["controller"]
            == ExtendedBudgetTargetPlanner.planner_name
            for episode in episodes
        ),
        "original_failure_groups_partition_21": (
            group_summary["original_12_R55_direct_only"]["episodes"]
            + group_summary["original_9_R55_and_direct_both_fail"]["episodes"]
            == 21
        ),
        "canonical_result_not_replaced": protocol["inference"][
            "canonical_result_unchanged"
        ] is True,
        "native_rows_not_loaded": True,
        "sealed_hidden_not_loaded": True,
    }
    payload = {
        "schema_version": 1,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": r39.sha256(args.protocol),
        "evaluation_revision": REVISION,
        "method_revision_under_test": r55.REVISION,
        "claim_level": protocol["claim_level"],
        "canonical_benchmark_budget": False,
        "primitive_step_budget": 2000,
        "command_budget": 20,
        "command_duration_steps": 100,
        "tasks": len(rows),
        "paired_episodes": len(episodes),
        "paired_summary_at_10_commands_under_H20_planning": overall_10,
        "paired_summary_at_20_commands": overall_20,
        "budget_sensitivity": group_summary,
        "important_limitation": protocol["inference"]["important_limitation"],
        "pinned_R55_canonical_overall": r55_summary["overall"],
        "checks": checks,
        "passed": all(checks.values()),
        "native_ogbench_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
        "rows": rows,
    }
    atomic_json(summary_path, payload)
    print(json.dumps({
        "paired_summary_at_10_commands_under_H20_planning": overall_10,
        "paired_summary_at_20_commands": overall_20,
        "budget_sensitivity": group_summary,
        "passed": payload["passed"],
    }, indent=2, sort_keys=True))
    if not payload["passed"]:
        raise RuntimeError(f"R56 evaluation checks failed: {checks}")
    return payload


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser()
    value.add_argument("command", choices=("audit", "evaluate"))
    value.add_argument("--protocol", type=Path, default=PROTOCOL)
    value.add_argument("--r44-protocol", type=Path, required=True)
    value.add_argument("--preparation", type=Path, required=True)
    value.add_argument("--preparation-protocol", type=Path, required=True)
    value.add_argument("--preparation-seed", type=int, default=0)
    value.add_argument("--executor-freeze", type=Path, required=True)
    value.add_argument("--train-dataset", type=Path, required=True)
    value.add_argument("--validation-dataset", type=Path, required=True)
    value.add_argument("--panel", type=Path, required=True)
    value.add_argument("--output", type=Path, required=True)
    value.add_argument("--device", default="cuda")
    return value


def main() -> None:
    args = parser().parse_args()
    if args.command == "audit":
        audit(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
