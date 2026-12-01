#!/usr/bin/env python3
"""Post-sealed native OGBench evaluation of R40 with R47 seeds 0--2."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    native_r40_seed0_r42 as r42,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    stochastic_landing_router_r39 as r39,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    stochastic_landing_router_r40 as r40,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_bootstrap import (
    atomic_json,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r47 import (
    bootstrap_stochastic,
)
from projects.tfsn_consequence_value_iteration.shared.stochastic_landing_backup import (
    LandingAlias,
    TorchStochasticFirstArrival,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = HERE / "NATIVE_R47_MULTISEED_PROTOCOL_R49.json"
EVALUATION_REVISION = "tfsn_ogbench_antmaze_large_native_r47_multiseed_r49"
PLANNER_REVISION = r40.METHOD_REVISION
PREPARATION_REVISION = bootstrap_stochastic.METHOD_REVISION


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_protocol(path: Path = PROTOCOL) -> dict:
    value = json.loads(Path(path).read_text())
    expected = {
        "protocol_id": EVALUATION_REVISION,
        "evaluation_revision": EVALUATION_REVISION,
        "planner_revision": PLANNER_REVISION,
        "preparation_revision": PREPARATION_REVISION,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used_by_planner_executor_or_models": False,
    }
    for key, item in expected.items():
        if value.get(key) != item:
            raise RuntimeError(f"R49 protocol has another {key}")
    reference = resolve(value["method_reference"])
    if r39.sha256(reference) != value["method_reference_sha256"]:
        raise RuntimeError("R49 method reference changed")
    for item in value["pinned_inputs"].values():
        path = resolve(item["path"])
        if r39.sha256(path) != item["sha256"]:
            raise RuntimeError(f"R49 pinned input changed: {path}")
    if value["preparations"]["seeds"] != [0, 1, 2]:
        raise RuntimeError("R49 preparation seeds changed")
    if value["panel"]["task_ids"] != [1, 2, 3, 4, 5]:
        raise RuntimeError("R49 native task IDs changed")
    if int(value["panel"]["episodes_per_task"]) != 50:
        raise RuntimeError("R49 native episode count changed")
    environment = value["environment"]
    if int(environment["commands_per_episode"]) != (
        int(environment["primitive_steps_per_episode"])
        // int(environment["command_duration_primitive_steps"])
    ):
        raise RuntimeError("R49 command horizon is not T/tau")
    if not value["reporting"]["do_not_merge_R42_seed0_with_R49"]:
        raise RuntimeError("R49 would merge the historical R42 seed")
    return value


def preparation_path(protocol: dict, seed: int) -> Path:
    template = protocol["preparations"]["root_template"]
    return resolve(template.format(seed=int(seed)))


def preparation_protocol(protocol: dict, seed: int) -> Path:
    key = "seed0_protocol" if int(seed) == 0 else "seed1_and_seed2_protocol"
    return resolve(protocol["preparations"][key])


def preparation_records(protocol: dict, seed: int) -> dict:
    root = preparation_path(protocol, seed)
    declared_protocol = preparation_protocol(protocol, seed)
    expected_hash = r39.sha256(declared_protocol)
    final_path = root / "audit/final_specification.json"
    transition_path = root / "final/stochastic_r40_r47/metadata.json"
    final = json.loads(final_path.read_text()) if final_path.is_file() else {}
    transitions = (
        json.loads(transition_path.read_text())
        if transition_path.is_file() else {}
    )
    checks = {
        "final_specification_exists": final_path.is_file(),
        "final_specification_passed": final.get("passed") is True,
        "final_specification_revision_matches": final.get("method_revision")
        == PREPARATION_REVISION,
        "final_specification_seed_matches": final.get("preparation_seed")
        == int(seed),
        "final_specification_protocol_matches": final.get("protocol_sha256")
        == expected_hash,
        "final_transitions_exist": transition_path.is_file(),
        "final_transitions_passed": transitions.get("passed") is True,
        "final_transitions_revision_matches": transitions.get("method_revision")
        == PREPARATION_REVISION,
        "final_transitions_seed_matches": transitions.get("preparation_seed")
        == int(seed),
        "final_transitions_protocol_matches": transitions.get("protocol_sha256")
        == expected_hash,
        "final_transitions_are_final": transitions.get("runtime_stage")
        == "final",
    }
    return {
        "seed": int(seed),
        "root": str(root),
        "protocol": str(declared_protocol),
        "protocol_sha256": expected_hash,
        "final_specification": str(final_path),
        "final_specification_sha256": (
            r39.sha256(final_path) if final_path.is_file() else None
        ),
        "final_transitions": str(transition_path),
        "final_transitions_sha256": (
            r39.sha256(transition_path) if transition_path.is_file() else None
        ),
        "checks": checks,
        "passed": all(checks.values()),
    }


def audit(args) -> dict:
    protocol = load_protocol(args.protocol)
    preparations = [
        preparation_records(protocol, seed)
        for seed in protocol["preparations"]["seeds"]
    ]
    development = json.loads(resolve(
        protocol["pinned_inputs"]["R48_development_gate"]["path"]
    ).read_text())
    historical = json.loads(resolve(
        protocol["pinned_inputs"]["R42_old_preparation_seed0_history"]["path"]
    ).read_text())
    direct = json.loads(resolve(
        protocol["pinned_inputs"]["R32_direct_CRL_native_summary"]["path"]
    ).read_text())
    checks = {
        "all_three_R47_preparations_ready": all(
            item["passed"] for item in preparations
        ),
        "R48_development_gate_passed": development.get(
            "development_gate_passed"
        ) is True and development.get("passed") is True,
        "historical_R42_is_0p76": bool(np.isclose(
            float(historical["success_rate"]), 0.76
        )),
        "direct_CRL_comparison_is_0p78": bool(np.isclose(
            float(direct["success_rate"]), 0.78
        )),
        "five_native_tasks": protocol["panel"]["task_ids"]
        == [1, 2, 3, 4, 5],
        "fifty_episodes_per_task": int(
            protocol["panel"]["episodes_per_task"]
        ) == 50,
        "same_reset_seeds_for_all_preparations": protocol["panel"][
            "same_native_reset_seeds_for_every_preparation_seed"
        ] is True,
        "corrections_reset_per_episode": protocol["evaluation_independence"][
            "cross_episode_learning"
        ] is False,
        "historical_seed_not_merged": protocol["reporting"][
            "do_not_merge_R42_seed0_with_R49"
        ] is True,
        "hidden_panel_not_loaded": protocol["sealed_hidden_goal_panel_loaded"]
        is False,
        "task_reward_absent": protocol[
            "task_reward_used_by_planner_executor_or_models"
        ] is False,
    }
    payload = {
        "schema_version": 1,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": r39.sha256(args.protocol),
        "evaluation_revision": EVALUATION_REVISION,
        "planner_revision": PLANNER_REVISION,
        "preparation_revision": PREPARATION_REVISION,
        "claim_level": protocol["claim_level"],
        "declared_deviations": protocol["declared_deviations"],
        "oracle_inputs": protocol["oracle_inputs"],
        "preparations": preparations,
        "checks": checks,
        "passed": all(checks.values()),
        "native_task_rows_accessed_by_audit": False,
        "sealed_hidden_goal_panel_loaded": False,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / "preflight.json", payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["passed"]:
        missing = [
            item["seed"] for item in preparations if not item["passed"]
        ]
        raise RuntimeError(
            f"R49 preflight failed; incomplete R47 preparation seeds: {missing}"
        )
    return payload


def audit_seed(args, seed: int) -> dict:
    """Preflight one constituent seed without claiming the 3-seed result."""
    protocol = load_protocol(args.protocol)
    record = preparation_records(protocol, int(seed))
    development = json.loads(resolve(
        protocol["pinned_inputs"]["R48_development_gate"]["path"]
    ).read_text())
    checks = {
        "selected_R47_preparation_ready": record["passed"],
        "selected_seed_is_declared": int(seed)
        in protocol["preparations"]["seeds"],
        "R48_development_gate_passed": development.get(
            "development_gate_passed"
        ) is True and development.get("passed") is True,
        "fifty_episodes_per_task": int(
            protocol["panel"]["episodes_per_task"]
        ) == 50,
        "corrections_reset_per_episode": protocol["evaluation_independence"][
            "cross_episode_learning"
        ] is False,
        "historical_seed_not_merged": protocol["reporting"][
            "do_not_merge_R42_seed0_with_R49"
        ] is True,
        "hidden_panel_not_loaded": protocol["sealed_hidden_goal_panel_loaded"]
        is False,
        "task_reward_absent": protocol[
            "task_reward_used_by_planner_executor_or_models"
        ] is False,
    }
    payload = {
        "schema_version": 1,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": r39.sha256(args.protocol),
        "evaluation_revision": EVALUATION_REVISION,
        "scope": "one_constituent_preparation_seed_not_the_R49_aggregate",
        "preparation_seed": int(seed),
        "preparation": record,
        "checks": checks,
        "passed": all(checks.values()),
        "three_seed_aggregate_claimed": False,
        "native_task_rows_accessed_by_audit": False,
        "sealed_hidden_goal_panel_loaded": False,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / f"preflight_seed{int(seed)}.json", payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["passed"]:
        raise RuntimeError(f"R49 seed {seed} preflight failed: {checks}")
    return payload


def load_runtime(args, protocol: dict, seed: int):
    runtime_args = argparse.Namespace(**vars(args))
    runtime_args.preparation = preparation_path(protocol, seed)
    runtime_args.preparation_protocol = preparation_protocol(protocol, seed)
    runtime_args.preparation_seed = int(seed)
    planner, executor, env, summary = r42.r37.r36.r29.load_runtime(
        runtime_args,
        protocol,
        planner_class=r40.ExplicitUnsupportedPlanner,
        method_revision=PLANNER_REVISION,
        planner_name=r40.ExplicitUnsupportedPlanner.planner_name,
    )
    arrays = bootstrap_stochastic.load(
        runtime_args.preparation, planner.graph, "final"
    )
    bridge_index, bridge_mass, recorded_index, recorded_mass, alive, report = (
        arrays
    )
    planner.configure_stochastic_solver(
        TorchStochasticFirstArrival(
            bridge_index,
            bridge_mass,
            recorded_index,
            recorded_mass,
            planner.graph.source_index,
            planner.graph.endpoint_index,
            alive,
            planner.graph.edge_reliability,
            args.device,
        ),
        LandingAlias(
            planner.graph.nodes[:, :2],
            float(report["landing_alias_radius_m"]),
        ),
        report,
    )
    return planner, executor, env, summary


def summarize_seed(protocol: dict, seed: int, rows: list[dict]) -> dict:
    episodes = [episode for row in rows for episode in row["episodes"]]
    success = np.asarray([episode["success"] for episode in episodes], bool)
    start_value = np.asarray(
        [episode["starting_value"] for episode in episodes], np.float64
    )
    landing = r40._aggregate_landing([{
        "episodes": [{"R40": episode} for episode in episodes]
    }])
    unsupported = np.asarray([
        item["unsupported_mass_mean"]
        for episode in episodes
        for item in episode["selected_command_unsupported_mass"]
    ], np.float64)
    checks = {
        "five_native_tasks": len(rows) == 5,
        "two_hundred_fifty_independent_episodes": len(episodes) == 250,
        "every_correction_reset": all(
            episode["correction_reset_before_episode"]
            for episode in episodes
        ),
        "online_evidence_never_exceeds_one_episode": all(
            episode["online_endpoint_observations"]
            <= int(protocol["environment"]["commands_per_episode"])
            for episode in episodes
        ),
        "values_bounded": bool(np.all(
            (start_value >= 0.0) & (start_value <= 1.0 + 1e-6)
        )),
        "landing_calibration_reported": landing["observations"] > 0,
        "unsupported_mass_reported": len(unsupported) > 0,
        "hidden_panel_not_loaded": True,
    }
    return {
        "schema_version": 1,
        "evaluation_revision": EVALUATION_REVISION,
        "planner_revision": PLANNER_REVISION,
        "preparation_revision": PREPARATION_REVISION,
        "preparation_seed": int(seed),
        "tasks": len(rows),
        "episodes_per_task": int(protocol["panel"]["episodes_per_task"]),
        "episodes": len(episodes),
        "success_count": int(success.sum()),
        "success_rate": float(success.mean()),
        "success_rate_by_task": {
            str(row["native_task_id"]): row["success_rate"] for row in rows
        },
        "starting_value_mean": float(start_value.mean()),
        "starting_value_brier_score": float(np.mean(np.square(
            start_value - success.astype(np.float64)
        ))),
        "selected_command_landing_distribution_calibration": landing,
        "selected_command_unsupported_mass": {
            "commands": int(len(unsupported)),
            "mean": float(unsupported.mean()),
            "p90": float(np.quantile(unsupported, 0.9)),
            "maximum": float(unsupported.max()),
        },
        "online_correction_scope": "reset_before_every_physical_episode",
        "native_success_is_any_point_in_episode": True,
        "checks": checks,
        "passed": all(checks.values()),
        "native_task_rows_accessed": True,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used_by_planner_executor_or_models": False,
        "rows": rows,
    }


def evaluate_seed(args, protocol: dict, seed: int) -> dict:
    seed_output = args.output / f"seed{int(seed)}"
    summary_path = seed_output / "summary.json"
    if summary_path.is_file():
        saved = json.loads(summary_path.read_text())
        if (
            saved.get("evaluation_revision") != EVALUATION_REVISION
            or saved.get("preparation_seed") != int(seed)
        ):
            raise RuntimeError("saved R49 seed summary has another contract")
        return saved
    seed_output.mkdir(parents=True, exist_ok=True)
    planner, executor, env, _summary = load_runtime(args, protocol, seed)
    rows = []
    try:
        for task_index, task_id in enumerate(protocol["panel"]["task_ids"]):
            task_path = seed_output / f"task_{int(task_id):03d}.json"
            if task_path.is_file():
                row = json.loads(task_path.read_text())
                if (
                    row.get("evaluation_revision") != EVALUATION_REVISION
                    or row.get("preparation_seed") != int(seed)
                ):
                    raise RuntimeError("saved R49 task has another contract")
                rows.append(row)
                continue
            episodes = []
            for episode in range(int(protocol["panel"]["episodes_per_task"])):
                episodes.append(r42.evaluate_episode(
                    protocol,
                    planner,
                    executor,
                    env,
                    int(task_id),
                    task_index,
                    episode,
                ))
                if (episode + 1) % 10 == 0:
                    print(
                        f"R49 seed={seed} native task={task_id}/5 "
                        f"episode={episode + 1}/50 "
                        f"success={np.mean([row['success'] for row in episodes]):.3f}",
                        flush=True,
                    )
            row = {
                "schema_version": 1,
                "evaluation_revision": EVALUATION_REVISION,
                "planner_revision": PLANNER_REVISION,
                "preparation_revision": PREPARATION_REVISION,
                "preparation_seed": int(seed),
                "native_task_id": int(task_id),
                "episodes": episodes,
                "success_rate": float(np.mean([
                    episode["success"] for episode in episodes
                ])),
                "mean_minimum_distance_m": float(np.mean([
                    episode["minimum_goal_distance_m"] for episode in episodes
                ])),
            }
            atomic_json(task_path, row)
            rows.append(row)
            print(
                f"R49 seed={seed} native task={task_id}/5 "
                f"success={row['success_rate']:.3f}",
                flush=True,
            )
    finally:
        env.close()
    payload = summarize_seed(protocol, seed, rows)
    atomic_json(summary_path, payload)
    return payload


def evaluate(args) -> dict:
    protocol = load_protocol(args.protocol)
    audit(args)
    summary_path = args.output / "summary.json"
    if summary_path.is_file():
        saved = json.loads(summary_path.read_text())
        if saved.get("evaluation_revision") != EVALUATION_REVISION:
            raise RuntimeError("saved R49 summary has another revision")
        print(json.dumps(saved, indent=2, sort_keys=True))
        return saved
    seed_rows = []
    for seed in protocol["preparations"]["seeds"]:
        seed_rows.append(evaluate_seed(args, protocol, int(seed)))
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
    rates = np.asarray(
        [row["success_rate"] for row in seed_rows], np.float64
    )
    task_rates = {
        str(task): np.asarray([
            row["success_rate_by_task"][str(task)] for row in seed_rows
        ], np.float64)
        for task in protocol["panel"]["task_ids"]
    }
    checks = {
        "three_preparation_seeds": [
            row["preparation_seed"] for row in seed_rows
        ] == [0, 1, 2],
        "all_seed_reports_passed": all(row["passed"] for row in seed_rows),
        "seven_hundred_fifty_independent_episodes": sum(
            row["episodes"] for row in seed_rows
        ) == 750,
        "historical_R42_not_used_as_R49_seed": all(
            row["evaluation_revision"] == EVALUATION_REVISION
            for row in seed_rows
        ),
        "hidden_panel_not_loaded": True,
    }
    payload = {
        "schema_version": 1,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": r39.sha256(args.protocol),
        "evaluation_revision": EVALUATION_REVISION,
        "planner_revision": PLANNER_REVISION,
        "preparation_revision": PREPARATION_REVISION,
        "claim_level": protocol["claim_level"],
        "preparation_seeds": [0, 1, 2],
        "tasks": 5,
        "episodes_per_task_per_preparation_seed": 50,
        "total_episodes": 750,
        "success_rate_by_preparation_seed": {
            str(row["preparation_seed"]): row["success_rate"]
            for row in seed_rows
        },
        "success_rate_mean_across_preparation_seeds": float(rates.mean()),
        "success_rate_sample_std_across_preparation_seeds": float(
            rates.std(ddof=1)
        ),
        "success_rate_by_task_across_preparation_seeds": {
            task: {
                "by_seed": {
                    str(seed): float(values[seed]) for seed in range(3)
                },
                "mean": float(values.mean()),
                "sample_std": float(values.std(ddof=1)),
            }
            for task, values in task_rates.items()
        },
        "R42_old_R23_preparation_seed0_success_rate_history_only": 0.76,
        "R32_direct_CRL_success_rate": 0.78,
        "checks": checks,
        "passed": all(checks.values()),
        "native_task_rows_accessed": True,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used_by_planner_executor_or_models": False,
        "seed_reports": seed_rows,
    }
    atomic_json(summary_path, payload)
    print(json.dumps({
        key: payload[key] for key in (
            "success_rate_by_preparation_seed",
            "success_rate_mean_across_preparation_seeds",
            "success_rate_sample_std_across_preparation_seeds",
            "success_rate_by_task_across_preparation_seeds",
            "R42_old_R23_preparation_seed0_success_rate_history_only",
            "R32_direct_CRL_success_rate",
            "checks",
            "passed",
        )
    }, indent=2, sort_keys=True))
    return payload


def evaluate_selected_seed(args) -> dict:
    protocol = load_protocol(args.protocol)
    seed = int(args.preparation_seed)
    audit_seed(args, seed)
    payload = evaluate_seed(args, protocol, seed)
    print(json.dumps({
        "evaluation_revision": EVALUATION_REVISION,
        "scope": "one_constituent_preparation_seed_not_the_R49_aggregate",
        "preparation_seed": seed,
        "success_count": payload["success_count"],
        "success_rate": payload["success_rate"],
        "success_rate_by_task": payload["success_rate_by_task"],
        "passed": payload["passed"],
        "three_seed_aggregate_claimed": False,
    }, indent=2, sort_keys=True))
    return payload


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser()
    value.add_argument(
        "command", choices=("audit", "evaluate", "evaluate-seed")
    )
    value.add_argument("--protocol", type=Path, default=PROTOCOL)
    value.add_argument("--executor-freeze", type=Path, required=True)
    value.add_argument("--train-dataset", type=Path, required=True)
    value.add_argument("--validation-dataset", type=Path, required=True)
    value.add_argument("--output", type=Path, required=True)
    value.add_argument("--device", default="cuda")
    value.add_argument("--preparation-seed", type=int, choices=(0, 1, 2))
    return value


def main() -> None:
    args = parser().parse_args()
    if args.command == "audit":
        audit(args)
    elif args.command == "evaluate-seed":
        if args.preparation_seed is None:
            raise ValueError("evaluate-seed requires --preparation-seed")
        evaluate_selected_seed(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
