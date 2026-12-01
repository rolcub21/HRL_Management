#!/usr/bin/env python3
"""Unconditioned calibration and discrimination audit for R47 flip risk."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    native_r40_seed0_r42 as r42,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    native_r47_multiseed_r49 as r49,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    stochastic_landing_router_r39 as r39,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_bootstrap import (
    atomic_json,
)
from projects.tfsn_consequence_value_iteration.shared.stochastic_landing_backup import (
    model_member_outcomes,
    quaternion_uprightness,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = HERE / "NATIVE_R47_FLIP_DISCRIMINATION_PROTOCOL_R52.json"
AUDIT_REVISION = "tfsn_ogbench_antmaze_large_r47_flip_discrimination_r52"


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_contract(path: Path = PROTOCOL) -> tuple[dict, dict, list[dict]]:
    protocol = json.loads(Path(path).read_text())
    expected = {
        "protocol_id": AUDIT_REVISION,
        "method_revision_under_diagnosis": r49.PLANNER_REVISION,
        "preparation_revision_under_diagnosis": r49.PREPARATION_REVISION,
        "evaluation_revision_under_diagnosis": r49.EVALUATION_REVISION,
        "preparation_seed": 0,
        "native_task_rows_already_opened": True,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
        "task_gradient_updates": 0,
        "oracle_inputs": [],
    }
    for key, value in expected.items():
        if protocol.get(key) != value:
            raise RuntimeError(f"R52 protocol has another {key}")
    reference = resolve(protocol["method_reference"])
    if r39.sha256(reference) != protocol["method_reference_sha256"]:
        raise RuntimeError("R52 method reference changed")
    loaded = {}
    for name, item in protocol["pinned_inputs"].items():
        source = resolve(item["path"])
        if r39.sha256(source) != item["sha256"]:
            raise RuntimeError(f"R52 pinned input changed: {name}")
        if source.suffix == ".json":
            loaded[name] = json.loads(source.read_text())
    r49_protocol = r49.load_protocol(resolve(
        protocol["pinned_inputs"]["R49_protocol"]["path"]
    ))
    task_rows = [loaded[f"R49_seed0_task_{task}"] for task in range(1, 6)]
    if sum(len(row["episodes"]) for row in task_rows) != 250:
        raise RuntimeError("R52 expected all 250 R49 seed-0 episodes")
    return protocol, r49_protocol, task_rows


def rank_auc(score: np.ndarray, label: np.ndarray) -> float | None:
    score = np.asarray(score, np.float64).reshape(-1)
    label = np.asarray(label, bool).reshape(-1)
    positive = int(label.sum())
    negative = int(len(label) - positive)
    if not positive or not negative:
        return None
    order = np.argsort(score, kind="stable")
    sorted_score = score[order]
    rank = np.empty(len(score), np.float64)
    start = 0
    while start < len(score):
        stop = start + 1
        while stop < len(score) and sorted_score[stop] == sorted_score[start]:
            stop += 1
        rank[order[start:stop]] = 0.5 * ((start + 1) + stop)
        start = stop
    return float(
        (rank[label].sum() - positive * (positive + 1) / 2.0)
        / (positive * negative)
    )


def equal_count_bins(score: np.ndarray, label: np.ndarray) -> list[dict]:
    score = np.asarray(score, np.float64).reshape(-1)
    label = np.asarray(label, bool).reshape(-1)
    order = np.argsort(score, kind="stable")
    rows = []
    for index, members in enumerate(np.array_split(order, 10)):
        if not len(members):
            continue
        rows.append({
            "bin": int(index + 1),
            "commands": int(len(members)),
            "predicted_risk_minimum": float(score[members].min()),
            "predicted_risk_maximum": float(score[members].max()),
            "predicted_risk_mean": float(score[members].mean()),
            "observed_inversion_rate": float(label[members].mean()),
            "observed_inversions": int(label[members].sum()),
        })
    return rows


def population_summary(
    score: np.ndarray,
    member_score: np.ndarray,
    label: np.ndarray,
) -> dict:
    score = np.asarray(score, np.float64).reshape(-1)
    member_score = np.asarray(member_score, np.float64)
    label = np.asarray(label, bool).reshape(-1)
    bins = equal_count_bins(score, label)
    epsilon = float(np.finfo(np.float32).eps)
    ece = sum(
        row["commands"]
        * abs(row["predicted_risk_mean"] - row["observed_inversion_rate"])
        for row in bins
    ) / len(score)
    return {
        "commands": int(len(score)),
        "observed_inversions": int(label.sum()),
        "observed_inversion_rate": float(label.mean()),
        "predicted_expected_inversions": float(score.sum()),
        "predicted_inversion_rate_mean": float(score.mean()),
        "observed_minus_predicted_rate": float(label.mean() - score.mean()),
        "brier_score": float(np.mean(np.square(score - label.astype(float)))),
        "equal_count_10_bin_expected_calibration_error": float(ece),
        "rank_AUC": rank_auc(score, label),
        "member_predicted_risk_mean": member_score.mean(axis=0).tolist(),
        "commands_with_any_member_at_float32_epsilon_or_below": int(
            np.any(member_score <= epsilon, axis=1).sum()
        ),
        "fraction_with_any_member_at_float32_epsilon_or_below": float(
            np.any(member_score <= epsilon, axis=1).mean()
        ),
        "commands_with_all_members_at_float32_epsilon_or_below": int(
            np.all(member_score <= epsilon, axis=1).sum()
        ),
        "calibration_bins": bins,
    }


def saved_marginal(task_rows: list[dict]) -> dict:
    episodes = [episode for task in task_rows for episode in task["episodes"]]
    count = sum(
        int(row["selected_command_landing_calibration"]["observations"])
        for row in episodes
    )
    observed = sum(
        int(row["selected_command_landing_calibration"]["observations"])
        * float(row["selected_command_landing_calibration"][
            "observed_inversion_rate"
        ])
        for row in episodes
    )
    predicted = sum(
        int(row["selected_command_landing_calibration"]["observations"])
        * float(row["selected_command_landing_calibration"][
            "predicted_inversion_rate_mean"
        ])
        for row in episodes
    )
    return {
        "commands": int(count),
        "observed_inversions": float(observed),
        "observed_inversion_rate": float(observed / count),
        "predicted_expected_inversions": float(predicted),
        "predicted_inversion_rate": float(predicted / count),
    }


def replay_saved_commands(args, protocol: dict, task_rows: list[dict]):
    planner, executor, env, _summary = r49.load_runtime(args, protocol, 0)
    task_id_rows, episode_rows, command_rows = [], [], []
    starts, commands, endpoints = [], [], []
    episodes_replayed = 0
    try:
        for task_index, task_id in enumerate(protocol["panel"]["task_ids"]):
            task = task_rows[task_index]
            if int(task["native_task_id"]) != int(task_id):
                raise RuntimeError("R52 task order changed")
            for source in task["episodes"]:
                episode = int(source["episode"])
                seed = r42.reset_seed(
                    int(protocol["panel"]["evaluation_seed"]),
                    task_index,
                    episode,
                )
                if seed != int(source["reset_seed"]):
                    raise RuntimeError("R52 reset seed changed")
                np.random.seed(seed)
                state, goal = env.reset_native_task(int(task_id), seed)
                if not np.array_equal(
                    state[:2], np.asarray(source["start_xy"], np.float32)
                ) or not np.array_equal(
                    goal, np.asarray(source["goal_xy"], np.float32)
                ):
                    raise RuntimeError("R52 reset changed a saved start or goal")
                executor.reset_seed(seed)
                for saved in source["commands"]:
                    command = np.asarray(saved["command_xy"], np.float32)
                    if not np.array_equal(
                        state[:2], np.asarray(saved["start_xy"], np.float32)
                    ):
                        raise RuntimeError("R52 command start changed")
                    trajectory, contact_step = r42.execute_until_success(
                        env,
                        executor,
                        state,
                        command,
                        goal,
                        float(protocol["environment"][
                            "success_radius_m_evaluator_only"
                        ]),
                        int(protocol["environment"][
                            "command_duration_primitive_steps"
                        ]),
                    )
                    contact = contact_step is not None
                    local_steps = int(contact_step) if contact else int(
                        protocol["environment"][
                            "command_duration_primitive_steps"
                        ]
                    )
                    endpoint = trajectory[local_steps].copy()
                    if (
                        contact != bool(saved["contact"])
                        or local_steps != int(saved["primitive_steps"])
                        or not np.array_equal(
                            endpoint[:2],
                            np.asarray(saved["endpoint_xy"], np.float32),
                        )
                    ):
                        raise RuntimeError(
                            f"R52 replay changed task {task_id} episode "
                            f"{episode} command {saved['command_index']}"
                        )
                    if not contact:
                        task_id_rows.append(int(task_id))
                        episode_rows.append(episode)
                        command_rows.append(int(saved["command_index"]))
                        starts.append(state.copy())
                        commands.append(command.copy())
                        endpoints.append(endpoint.copy())
                    state = endpoint
                episodes_replayed += 1
                if episodes_replayed % 25 == 0:
                    print(
                        f"R52 replayed {episodes_replayed}/250 episodes",
                        flush=True,
                    )
    finally:
        env.close()
    return planner, {
        "native_task_id": np.asarray(task_id_rows, np.int16),
        "episode": np.asarray(episode_rows, np.int16),
        "command_index": np.asarray(command_rows, np.int16),
        "start_state": np.asarray(starts, np.float32),
        "command_xy": np.asarray(commands, np.float32),
        "endpoint_state": np.asarray(endpoints, np.float32),
        "episodes_replayed": episodes_replayed,
    }


def save_artifact(path: Path, arrays: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def evaluate(args: argparse.Namespace) -> dict:
    contract, r49_protocol, task_rows = load_contract(args.protocol)
    marginal = saved_marginal(task_rows)
    planner, arrays = replay_saved_commands(args, r49_protocol, task_rows)
    states = arrays["start_state"]
    commands = arrays["command_xy"]
    endpoints = arrays["endpoint_state"]
    member_score = []
    for member in range(len(planner.consequence.members)):
        outcome = model_member_outcomes(
            planner.consequence,
            planner.landing_alias,
            states,
            commands,
            member,
        )
        member_score.append(np.asarray(outcome.dead_mass, np.float32))
    member_score = np.stack(member_score, axis=1)
    score = member_score.mean(axis=1)
    start_inverted = quaternion_uprightness(states[:, 3:7]) <= 0.0
    endpoint_inverted = quaternion_uprightness(endpoints[:, 3:7]) <= 0.0
    upright_start = ~start_inverted
    arrays.update({
        "member_predicted_endpoint_inversion": member_score,
        "mean_predicted_endpoint_inversion": score,
        "start_inverted": start_inverted,
        "endpoint_inverted": endpoint_inverted,
    })
    save_artifact(args.artifact, arrays)
    primary = population_summary(
        score[upright_start],
        member_score[upright_start],
        endpoint_inverted[upright_start],
    )
    secondary = population_summary(score, member_score, endpoint_inverted)
    checks = {
        "all_250_episodes_replayed": arrays["episodes_replayed"] == 250,
        "all_1559_noncensored_commands_recovered": len(score) == 1559,
        "saved_observed_inversion_count_reproduced": bool(np.isclose(
            endpoint_inverted.sum(), marginal["observed_inversions"], atol=1e-5
        )),
        "saved_predicted_inversion_mean_reproduced": bool(np.isclose(
            score.mean(), marginal["predicted_inversion_rate"], atol=1e-6
        )),
        "both_AUC_populations_have_positive_and_negative_commands": (
            primary["rank_AUC"] is not None and secondary["rank_AUC"] is not None
        ),
        "artifact_exists": args.artifact.is_file(),
        "no_method_or_performance_revision": True,
    }
    payload = {
        "schema_version": 1,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": r39.sha256(args.protocol),
        "audit_revision": AUDIT_REVISION,
        "claim_level": contract["claim_level"],
        "prediction": contract["prediction"],
        "saved_episode_aggregate_crosscheck": marginal,
        "upright_start_primary": primary,
        "all_noncensored_commands_secondary": secondary,
        "already_inverted_start_commands": int(start_inverted.sum()),
        "artifact": str(args.artifact.resolve()),
        "artifact_sha256": r39.sha256(args.artifact),
        "checks": checks,
        "passed": all(checks.values()),
        "native_task_rows_already_opened": True,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
        "task_gradient_updates": 0,
        "oracle_inputs": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, payload)
    print(json.dumps({
        key: payload[key] for key in (
            "upright_start_primary",
            "all_noncensored_commands_secondary",
            "already_inverted_start_commands",
            "checks",
            "passed",
        )
    }, indent=2, sort_keys=True))
    if not payload["passed"]:
        raise RuntimeError(f"R52 flip audit failed: {checks}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--executor-freeze", type=Path, required=True)
    parser.add_argument("--train-dataset", type=Path, required=True)
    parser.add_argument("--validation-dataset", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
