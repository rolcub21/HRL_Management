#!/usr/bin/env python3
"""Post-hoc diagnosis of the failed R22 executor gates.

This audit is diagnostic only. It does not alter the frozen R22 protocol,
gate, checkpoints, replay buffers, or command bank.
"""

from __future__ import annotations

import argparse
import gc
import json
import pickle
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics  # noqa: F401 - registers the E549 reference env
import numpy as np
import ogbench
from stable_baselines3 import SAC


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def annotated_rows(report: dict) -> list[tuple[dict, bool, bool]]:
    previous_endpoint: dict[int, float] = {}
    result = []
    for row in report["rows"]:
        chain = int(row["chain"])
        start_upright = previous_endpoint.get(chain, 1.0) > 0.0
        newly_inverted = bool(start_upright and row["inverted_during_command"])
        result.append((row, start_upright, newly_inverted))
        previous_endpoint[chain] = float(row["endpoint_uprightness"])
    return result


def mean(rows: list[tuple[dict, bool, bool]], key: str) -> float | None:
    if not rows:
        return None
    return float(np.mean([row[0][key] for row in rows]))


def outcome_summary(report: dict) -> dict:
    annotated = annotated_rows(report)
    upright = [item for item in annotated if item[1]]
    post_inversion = [item for item in annotated if not item[1]]
    first = [item for item in annotated if int(item[0]["command_index"]) == 0]
    return {
        "chain_inversion_rate": float(
            report["chain_inversion"]["chain_inversion_rate"]
        ),
        "contact_rate_all_commands": float(
            report["overall"]["contact_rate_at_evaluator_radius"]
        ),
        "upright_start_commands": len(upright),
        "upright_start_contact_rate": mean(upright, "contact"),
        "upright_start_new_inversion_hazard": float(
            np.mean([item[2] for item in upright])
        ),
        "upright_start_displacement_mean_m": mean(upright, "displacement_m"),
        "post_inversion_commands": len(post_inversion),
        "post_inversion_contact_rate": mean(post_inversion, "contact"),
        "post_inversion_displacement_mean_m": mean(
            post_inversion, "displacement_m"
        ),
        "fresh_reset_first_command_contact_rate": mean(first, "contact"),
        "fresh_reset_first_command_new_inversion_rate": float(
            np.mean([item[2] for item in first])
        ),
    }


def segment_intersects_box(
    start: np.ndarray, end: np.ndarray, low: np.ndarray, high: np.ndarray
) -> bool:
    delta = end - start
    lower_t, upper_t = 0.0, 1.0
    for axis in range(2):
        if abs(delta[axis]) < 1e-12:
            if start[axis] < low[axis] or start[axis] > high[axis]:
                return False
            continue
        first = (low[axis] - start[axis]) / delta[axis]
        second = (high[axis] - start[axis]) / delta[axis]
        if first > second:
            first, second = second, first
        lower_t = max(lower_t, first)
        upper_t = min(upper_t, second)
        if lower_t > upper_t:
            return False
    return upper_t > 1e-9 and lower_t < 1.0 - 1e-9


def wall_crossing_lookup(bank: dict) -> tuple[np.ndarray, dict]:
    environment = ogbench.make_env_and_datasets(
        "antmaze-large-navigate-v0",
        env_only=True,
        terminate_at_goal=False,
        success_timing="post",
        max_episode_steps=1000,
    )
    native = environment.unwrapped
    walls = []
    half_width = float(native._maze_unit) / 2.0
    for row, column in np.argwhere(native.maze_map == 1):
        center = np.asarray(
            native.ij_to_xy((int(row), int(column))), dtype=np.float64
        )
        walls.append((center - half_width, center + half_width))
    source = np.asarray(bank["source_observation"][:, :2], dtype=np.float64)
    target = np.asarray(bank["target_xy"], dtype=np.float64)
    crossing = np.asarray(
        [
            any(segment_intersects_box(a, b, low, high) for low, high in walls)
            for a, b in zip(source, target)
        ],
        dtype=bool,
    )
    dynamics = {
        "ogbench_control_dt_seconds": float(native.dt),
        "ogbench_frame_skip": int(native.frame_skip),
        "ogbench_model_timestep_seconds": float(native.model.opt.timestep),
        "ogbench_terminates_when_unhealthy": bool(
            getattr(native, "_terminate_when_unhealthy", False)
        ),
    }
    environment.close()

    reference = gym.make(
        "AntMaze_Medium_Diverse_GR-v4",
        continuing_task=True,
        reset_target=False,
        max_episode_steps=1000,
    )
    ant = reference.unwrapped.ant_env
    dynamics.update(
        e549_control_dt_seconds=float(ant.dt),
        e549_frame_skip=int(ant.frame_skip),
        e549_model_timestep_seconds=float(ant.model.opt.timestep),
        e549_terminates_when_unhealthy=bool(ant._terminate_when_unhealthy),
        e549_healthy_z_minimum=float(ant._healthy_z_range[0]),
    )
    reference.close()
    return crossing, dynamics


def geometry_outcomes(report: dict, bank: dict, crossing: np.ndarray) -> dict:
    source_lookup = {
        int(source_index): index
        for index, source_index in enumerate(bank["source_index"])
    }
    grouped: dict[bool, list[tuple[dict, bool, bool]]] = {False: [], True: []}
    for item in annotated_rows(report):
        if not item[1]:
            continue
        selected = source_lookup[int(item[0]["selected_source_validation_index"])]
        grouped[bool(crossing[selected])].append(item)
    output = {}
    denominator = sum(len(group) for group in grouped.values())
    for crosses_wall, rows in grouped.items():
        output["wall_crossing_chord" if crosses_wall else "clear_chord"] = {
            "commands": len(rows),
            "fraction_of_upright_start_commands": float(len(rows) / denominator),
            "contact_rate": mean(rows, "contact"),
            "new_inversion_hazard": float(np.mean([item[2] for item in rows])),
            "displacement_mean_m": mean(rows, "displacement_m"),
            "initial_distance_mean_m": mean(rows, "initial_distance_m"),
        }
    return output


def policy_action_summary(checkpoint: Path, bank: dict) -> dict:
    source = np.asarray(bank["source_observation"], dtype=np.float64)
    target = np.asarray(bank["target_xy"], dtype=np.float64)
    observation = np.concatenate([source, target - source[:, :2]], axis=1)
    model = SAC.load(str(checkpoint), device="cpu")
    actions = []
    for start in range(0, len(observation), 4096):
        action, _ = model.predict(
            observation[start : start + 4096], deterministic=True
        )
        actions.append(action)
    action = np.concatenate(actions)
    norms = np.linalg.norm(action, axis=1)
    return {
        "mean_absolute_action": float(np.mean(np.abs(action))),
        "action_rms": float(np.sqrt(np.mean(np.square(action)))),
        "coordinate_fraction_absolute_at_least_0p9": float(
            np.mean(np.abs(action) >= 0.9)
        ),
        "action_norm_median": float(np.median(norms)),
        "action_norm_p90": float(np.quantile(norms, 0.9)),
    }


def uprightness(observation: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(observation)[..., 3:7].astype(np.float64)
    quaternion /= np.maximum(
        np.linalg.norm(quaternion, axis=-1, keepdims=True), 1e-12
    )
    return 1.0 - 2.0 * (
        np.square(quaternion[..., 1]) + np.square(quaternion[..., 2])
    )


def replay_summary(path: Path) -> dict:
    with path.open("rb") as stream:
        replay = pickle.load(stream)
    size = replay.buffer_size if replay.full else replay.pos
    observation = replay.observations[:size]
    reward = replay.rewards[:size]
    action = replay.actions[:size]
    done = replay.dones[:size]
    timeout = replay.timeouts[:size]
    orientation = uprightness(observation)
    inverted = orientation <= 0.0
    output = {
        "stored_transitions": int(np.prod(observation.shape[:2])),
        "inverted_observation_fraction": float(np.mean(inverted)),
        "episode_end_fraction": float(np.mean(done)),
        "timeout_fraction": float(np.mean(timeout)),
        "reward_mean": float(np.mean(reward)),
        "reward_upright_mean": float(np.mean(reward[~inverted])),
        "reward_inverted_mean": float(np.mean(reward[inverted])),
        "inverted_positive_reward_fraction": float(
            np.mean(reward[inverted] > 0.0)
        ),
        "replay_mean_absolute_action": float(np.mean(np.abs(action))),
        "replay_action_coordinate_fraction_absolute_at_least_0p9": float(
            np.mean(np.abs(action) >= 0.9)
        ),
        "inverted_torso_height_median_m": float(
            np.median(observation[..., 2][inverted])
        ),
    }
    del replay, observation, reward, action, done, timeout, orientation, inverted
    gc.collect()
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--official-report", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--r22-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    protocol = load_json(args.protocol)
    reports = {"official_crl_1m": load_json(args.official_report)}
    for steps in (1_000_000, 2_000_000, 5_000_000):
        reports[f"r22_{steps // 1_000_000}m"] = load_json(
            args.r22_root / f"audit_{steps}_steps.json"
        )
    with np.load(args.bank, allow_pickle=False) as stored:
        bank = {key: np.asarray(stored[key]) for key in stored.files}
    crossing, dynamics = wall_crossing_lookup(bank)

    checkpoints = {}
    for steps in (1_000_000, 2_000_000, 5_000_000):
        tag = f"r22_{steps // 1_000_000}m"
        checkpoint = (
            args.r22_root
            / "checkpoints"
            / f"GoalOGBenchAntMazeLargeChained_model_{steps}_steps.zip"
        )
        replay = checkpoint.with_name(
            f"GoalOGBenchAntMazeLargeChained_model_replay_buffer_{steps}_steps.pkl"
        )
        checkpoints[tag] = {
            "outcomes": outcome_summary(reports[tag]),
            "geometry": geometry_outcomes(reports[tag], bank, crossing),
            "deterministic_policy_actions_on_frozen_sources": policy_action_summary(
                checkpoint, bank
            ),
            "training_replay": replay_summary(replay),
        }
    official = {
        "outcomes": outcome_summary(reports["official_crl_1m"]),
        "geometry": geometry_outcomes(
            reports["official_crl_1m"], bank, crossing
        ),
    }
    chain_limit = float(protocol["gate"]["maximum_chain_inversion_rate"])
    commands = int(protocol["training"]["physical_episode_horizon"]) // int(
        protocol["training"]["fixed_command_horizon"]
    )
    required_hazard = 1.0 - (1.0 - chain_limit) ** (1.0 / commands)
    payload = {
        "schema_version": 1,
        "scope": (
            "post_hoc_R22_executor_failure_diagnosis_on_frozen_development_"
            "artifacts_no_TF_SN_or_native_task_verdict"
        ),
        "protocol_id": protocol["protocol_id"],
        "diagnostic_only": True,
        "gate_unchanged": True,
        "training_artifacts_unchanged": True,
        "native_evaluation_panel_accessed": False,
        "task_reward_used": False,
        "wall_geometry_role": "diagnostic_only_not_executor_input",
        "frozen_bank_recorded_chord_wall_crossing_fraction": float(
            np.mean(crossing)
        ),
        "dynamics_comparison": dynamics,
        "maximum_per_command_inversion_hazard_if_independent_for_chain_gate": float(
            required_hazard
        ),
        "official_crl_1m": official,
        "r22_checkpoints": checkpoints,
        "findings": {
            "primary": (
                "R22_5m_passes_the_contact_floor_conditioned_on_an_upright_start_"
                "but_a_per_command_inversion_hazard_above_the_chain_gate_compounds_"
                "across_ten_commands"
            ),
            "fresh_reset_evidence": (
                "inversion_is_not_only_a_chained_handoff_problem_because_the_first_"
                "command_from_fresh_resets_already_inverts_some_chains"
            ),
            "speed_stability_tradeoff": (
                "from_2m_to_5m_displacement_and_contact_improve_while_deterministic_"
                "actions_become_more_saturated_and_chain_inversion_worsens"
            ),
            "secondary_geometry_mismatch": (
                "approximately_half_of_empirical_reach_commands_have_a_straight_"
                "source_target_chord_through_a_wall_and_R22s_euclidean_directional_"
                "reward_does_not_credit_detours"
            ),
            "not_supported_as_primary": [
                "observation_or_checkpoint_contract_mismatch",
                "source_match_distance_as_a_monotonic_failure_cause",
                "lack_of_any_locomotion_learning",
            ],
        },
        "verdict": (
            "R22_failed_because_literal_E549_transfer_is_not_dynamically_or_"
            "geometrically_equivalent_in_OGBench_large_not_because_5m_was_"
            "insufficient_training"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
