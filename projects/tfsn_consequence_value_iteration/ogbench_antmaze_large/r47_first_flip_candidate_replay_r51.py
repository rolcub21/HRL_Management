#!/usr/bin/env python3
"""Replay R49 first flips and expose the candidate risk/value table."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    direct_crl_native_r32 as r32,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    native_r40_seed0_r42 as r42,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    native_r47_failure_audit_r50 as r50,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    native_r47_multiseed_r49 as r49,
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
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.executor import (
    OfficialCRLExecutor,
    RewardFreeLargeEnv,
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
PROTOCOL = HERE / "R47_FIRST_FLIP_CANDIDATE_PROTOCOL_R51.json"
REPLAY_REVISION = "tfsn_ogbench_antmaze_large_r47_first_flip_candidate_replay_r51"


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def fraction(numerator: int, denominator: int) -> float | None:
    return float(numerator / denominator) if denominator else None


def load_contract(path: Path = PROTOCOL) -> tuple[dict, dict, dict, list[dict]]:
    protocol = json.loads(Path(path).read_text())
    expected = {
        "protocol_id": REPLAY_REVISION,
        "method_revision_under_diagnosis": r40.METHOD_REVISION,
        "preparation_revision_under_diagnosis": bootstrap_stochastic.METHOD_REVISION,
        "evaluation_revision_under_diagnosis": r49.EVALUATION_REVISION,
        "preparation_seed": 0,
        "native_task_rows_already_opened": True,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
        "task_gradient_updates": 0,
        "oracle_inputs": [],
    }
    for key, item in expected.items():
        if protocol.get(key) != item:
            raise RuntimeError(f"R51 protocol has another {key}")
    reference = resolve(protocol["method_reference"])
    if r39.sha256(reference) != protocol["method_reference_sha256"]:
        raise RuntimeError("R51 method reference changed")
    loaded = {}
    for name, item in protocol["pinned_inputs"].items():
        source = resolve(item["path"])
        if r39.sha256(source) != item["sha256"]:
            raise RuntimeError(f"R51 pinned input changed: {name}")
        if source.suffix == ".json":
            loaded[name] = json.loads(source.read_text())
    r49_protocol = r49.load_protocol(resolve(
        protocol["pinned_inputs"]["R49_protocol"]["path"]
    ))
    r50.load_protocol(resolve(protocol["pinned_inputs"]["R50_protocol"]["path"]))
    selected = [
        row for row in loaded["R50_report"]["failure_episodes"]
        if row["failure_partition"] == "inversion_affected"
    ]
    direct_rows = [loaded[f"R32_task_{task}"] for task in range(1, 6)]
    direct_failures = [
        episode for task in direct_rows for episode in task["episodes"]
        if not bool(episode["success"])
    ]
    if len(selected) != 30:
        raise RuntimeError("R51 expected the 30 R50 inversion-affected failures")
    if len(direct_failures) != 55:
        raise RuntimeError("R51 expected the 55 R32 direct-CRL failures")
    return protocol, r49_protocol, loaded, selected


def candidate_decision(candidate: dict, selected_index: int) -> dict:
    """Apply the predeclared ensemble-separation and value-overlap rules."""
    q = np.asarray(candidate["pessimistic_q"], np.float64)
    member_q = np.asarray(candidate["member_q"], np.float64)
    member_risk = np.asarray(candidate["member_risk"], np.float64)
    selected_index = int(selected_index)
    selected_q = float(q[selected_index])
    selected_span = float(
        member_q[selected_index].max() - member_q[selected_index].min()
    )
    value_floor = selected_q - selected_span
    clearly_safer = (
        member_risk.max(axis=1) < member_risk[selected_index].min()
    )
    similar_value = q >= value_floor
    qualifying = clearly_safer & similar_value
    qualifying[selected_index] = False
    indices = np.flatnonzero(qualifying)
    best = None
    if len(indices):
        best_index = int(indices[np.argmax(q[indices])])
        best = {
            "candidate_index": best_index,
            "pessimistic_value": float(q[best_index]),
            "value_cost_from_selected": float(selected_q - q[best_index]),
            "inversion_risk_member_min": float(member_risk[best_index].min()),
            "inversion_risk_member_mean": float(member_risk[best_index].mean()),
            "inversion_risk_member_max": float(member_risk[best_index].max()),
        }
    return {
        "selected_candidate_index": selected_index,
        "selected_pessimistic_value": selected_q,
        "selected_member_value_min": float(member_q[selected_index].min()),
        "selected_member_value_max": float(member_q[selected_index].max()),
        "selected_member_value_span": selected_span,
        "similar_value_floor": value_floor,
        "selected_inversion_risk_member_min": float(
            member_risk[selected_index].min()
        ),
        "selected_inversion_risk_member_mean": float(
            member_risk[selected_index].mean()
        ),
        "selected_inversion_risk_member_max": float(
            member_risk[selected_index].max()
        ),
        "clearly_safer_similar_value_candidate_count": int(len(indices)),
        "clearly_safer_similar_value_candidate_available": bool(len(indices)),
        "best_clearly_safer_similar_value_candidate": best,
    }


def selected_candidate_index(
    candidate: dict, command: np.ndarray, selected_score: float
) -> int:
    """Recover R40's chosen row without relying on a presentation label."""
    selected_command = np.asarray(command, np.float32).reshape(2)
    commands = np.asarray(candidate["commands"], np.float32).reshape(-1, 2)
    q = np.asarray(candidate["pessimistic_q"], np.float32).reshape(-1)
    exact = np.flatnonzero(np.all(commands == selected_command[None], axis=1))
    if not len(exact):
        distance = np.linalg.norm(commands - selected_command[None], axis=1)
        nearest = np.argsort(distance)[:5]
        kinds = np.asarray(candidate["kind"])
        raise RuntimeError(
            "R51 selected command is absent from candidate table: "
            f"selected_command={selected_command.tolist()} nearest="
            f"{[(int(index), str(kinds[index]), float(distance[index]), commands[index].tolist()) for index in nearest]}"
        )
    return int(exact[np.argmin(np.abs(q[exact] - float(selected_score)))])


class CandidateRiskPlanner(r40.ExplicitUnsupportedPlanner):
    """R40 without changed choices, plus the full candidate risk table."""

    method_revision = r40.METHOD_REVISION
    planner_name = r40.ExplicitUnsupportedPlanner.planner_name

    @staticmethod
    def _candidate_kind(batch_index: int) -> str:
        kinds = (
            "model_bridge",
            "recorded_edge",
            "alias_advance",
            "online_positive_evidence",
        )
        if int(batch_index) < 0 or int(batch_index) >= len(kinds):
            raise RuntimeError("R51 encountered an undeclared candidate family")
        return kinds[int(batch_index)]

    def _candidate_value(
        self, state, commands, target_index, remaining, reliability, seed,
        return_members=False,
    ):
        result = super()._candidate_value(
            state,
            commands,
            target_index,
            remaining,
            reliability,
            seed,
            return_members=True,
        )
        if not self.acquisition_active:
            if not self._online_candidate_batches:
                raise RuntimeError("R51 routing candidate produced no outcome batch")
            batch = self._online_candidate_batches[-1]
            member_q = np.asarray(result[2], np.float32)
            member_live = np.asarray(result[3], np.float32)
            unsupported = np.asarray(
                batch["corrected_unsupported_mass_by_member"], np.float32
            )
            member_risk = np.clip(
                1.0 - member_live - unsupported, 0.0, 1.0
            ).astype(np.float32)
            batch_index = getattr(self, "_r51_batch_index", 0)
            kind = self._candidate_kind(batch_index)
            self._r51_batch_index = batch_index + 1
            batch.update({
                "candidate_kind": kind,
                "member_q": member_q,
                "member_risk": member_risk,
                "pessimistic_q": np.asarray(result[0], np.float32),
            })
        return result if return_members else result[:2]

    def choose(self, *args, **kwargs):
        self._r51_batch_index = 0
        self.last_candidate_snapshot = None
        command, diagnostic = super().choose(*args, **kwargs)
        if self.acquisition_active:
            return command, diagnostic
        batches = [
            row for row in self._online_candidate_batches
            if "member_risk" in row
        ]
        kinds = [row["candidate_kind"] for row in batches]
        if kinds not in (
            ["model_bridge", "recorded_edge", "alias_advance"],
            [
                "model_bridge",
                "recorded_edge",
                "alias_advance",
                "online_positive_evidence",
            ],
        ):
            raise RuntimeError(
                f"R51 encountered changed candidate families: {kinds}"
            )
        candidate = {
            "commands": np.concatenate([row["commands"] for row in batches]),
            "destinations": np.concatenate([
                row["destinations"] for row in batches
            ]),
            "kind": np.concatenate([
                np.repeat(row["candidate_kind"], len(row["commands"]))
                for row in batches
            ]),
            "pessimistic_q": np.concatenate([
                row["pessimistic_q"] for row in batches
            ]),
            "member_q": np.concatenate([row["member_q"] for row in batches]),
            "member_risk": np.concatenate([
                row["member_risk"] for row in batches
            ]),
        }
        selected_score = float(diagnostic["selected_score"])
        selected_index = selected_candidate_index(
            candidate, command, selected_score
        )
        decision = candidate_decision(candidate, selected_index)
        candidate["selected_index"] = selected_index
        candidate["selected_diagnostic_kind"] = str(diagnostic["selected_kind"])
        candidate["decision"] = decision
        self.last_candidate_snapshot = candidate
        diagnostic.update({
            "R51_candidate_table_recorded_without_choice_change": True,
            "R51_selected_predicted_inversion_risk_mean": decision[
                "selected_inversion_risk_member_mean"
            ],
            "R51_clearly_safer_similar_value_candidate_available": decision[
                "clearly_safer_similar_value_candidate_available"
            ],
        })
        return command, diagnostic


def load_r47_runtime(args, protocol: dict):
    runtime_args = argparse.Namespace(**vars(args))
    runtime_args.preparation = r49.preparation_path(protocol, 0)
    runtime_args.preparation_protocol = r49.preparation_protocol(protocol, 0)
    runtime_args.preparation_seed = 0
    planner, executor, env, summary = r42.r37.r36.r29.load_runtime(
        runtime_args,
        protocol,
        planner_class=CandidateRiskPlanner,
        method_revision=r40.METHOD_REVISION,
        planner_name=CandidateRiskPlanner.planner_name,
    )
    arrays = bootstrap_stochastic.load(
        runtime_args.preparation, planner.graph, "final"
    )
    bridge_index, bridge_mass, recorded_index, recorded_mass, alive, report = arrays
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
            planner.graph.nodes[:, :2], float(report["landing_alias_radius_m"])
        ),
        report,
    )
    return planner, executor, env, summary


def r49_episode_sources(protocol: dict) -> dict[tuple[int, int], dict]:
    r50_protocol = r50.load_protocol(resolve(
        protocol["pinned_inputs"]["R50_protocol"]["path"]
    ))
    sources = {}
    for task in range(1, 6):
        row = json.loads(resolve(
            r50_protocol["pinned_inputs"][f"R49_seed0_task_{task}"]["path"]
        ).read_text())
        for episode in row["episodes"]:
            sources[(task, int(episode["episode"]))] = episode
    return sources


def compact_candidate_rows(snapshot: dict, limit: int = 10) -> dict:
    q = np.asarray(snapshot["pessimistic_q"], np.float64)
    risk = np.asarray(snapshot["member_risk"], np.float64)
    selected = int(snapshot["selected_index"])
    decision = snapshot["decision"]
    value_floor = float(decision["similar_value_floor"])
    safest_similar = np.flatnonzero(q >= value_floor)
    safest_similar = safest_similar[np.argsort(risk[safest_similar].mean(axis=1))]
    top_value = np.argsort(q)[::-1]

    def row(index: int) -> dict:
        return {
            "candidate_index": int(index),
            "selected": bool(index == selected),
            "kind": str(snapshot["kind"][index]),
            "command_xy": snapshot["commands"][index].astype(float).tolist(),
            "destination_xy": snapshot["destinations"][index].astype(float).tolist(),
            "pessimistic_value": float(q[index]),
            "inversion_risk_member_min": float(risk[index].min()),
            "inversion_risk_member_mean": float(risk[index].mean()),
            "inversion_risk_member_max": float(risk[index].max()),
        }

    return {
        "candidates": int(len(q)),
        "decision": decision,
        "top_value_candidates": [row(int(i)) for i in top_value[:limit]],
        "safest_similar_value_candidates": [
            row(int(i)) for i in safest_similar[:limit]
        ],
        "full_table_role": "stored_in_the_pinned_npz_artifact",
    }


def replay_tfsn(args, protocol: dict, r49_protocol: dict, selected: list[dict]):
    source_by_key = r49_episode_sources(protocol)
    planner, executor, env, _summary = load_r47_runtime(args, r49_protocol)
    rows = []
    snapshots = []
    try:
        for selection in selected:
            task_id = int(selection["native_task_id"])
            episode_id = int(selection["episode"])
            task_index = r49_protocol["panel"]["task_ids"].index(task_id)
            source = source_by_key[(task_id, episode_id)]
            seed = int(source["reset_seed"])
            np.random.seed(seed)
            state, goal = env.reset_native_task(task_id, seed)
            planner.rng = np.random.default_rng(seed)
            planner.seed = seed
            planner.goal_key = None
            planner.reset_online_correction_task()
            executor.reset_seed(seed)
            field = r42.r37.r36.r29.r56.R56SuppliedGoalField(
                float(r42.r37.r36.r29.r48.SIGMA), goal
            )
            online_states: list[np.ndarray] = []
            memory = [state.copy()]
            command_rows = []
            first_flip = None
            for command_index in range(int(
                r49_protocol["environment"]["commands_per_episode"]
            )):
                command, diagnostic = planner.choose(
                    state, command_index, field, online_states, [memory]
                )
                snapshot = planner.last_candidate_snapshot
                if snapshot is None:
                    raise RuntimeError("R51 planner omitted the candidate snapshot")
                trajectory, contact_step = r42.execute_until_success(
                    env,
                    executor,
                    state,
                    command,
                    goal,
                    float(r49_protocol["environment"][
                        "success_radius_m_evaluator_only"
                    ]),
                    int(r49_protocol["environment"][
                        "command_duration_primitive_steps"
                    ]),
                )
                if contact_step is not None:
                    raise RuntimeError("R51 selected failed episode unexpectedly succeeded")
                uprightness = r39.quaternion_uprightness(trajectory[:, 3:7])
                inverted = np.flatnonzero(uprightness <= 0.0)
                if first_flip is None and len(inverted):
                    first_flip = {
                        "command_index": int(command_index),
                        "primitive_step_in_command": int(inverted[0]),
                        "minimum_uprightness_in_command": float(uprightness.min()),
                        "candidate_table": compact_candidate_rows(snapshot),
                    }
                    snapshots.append(snapshot)
                endpoint = trajectory[-1].copy()
                command_rows.append({
                    "command_index": int(command_index),
                    "command_xy": np.asarray(command, np.float32).astype(float).tolist(),
                    "endpoint_xy": endpoint[:2].astype(float).tolist(),
                    "selected_score": float(diagnostic["selected_score"]),
                })
                online_states.extend(row.copy() for row in trajectory[1:])
                memory.extend(row.copy() for row in trajectory[1:])
                state = endpoint
            planner._ingest_pending(online_states)
            saved = source["commands"]
            matches = len(saved) == len(command_rows) and all(
                np.array_equal(
                    np.asarray(old["command_xy"], np.float32),
                    np.asarray(new["command_xy"], np.float32),
                )
                and np.array_equal(
                    np.asarray(old["endpoint_xy"], np.float32),
                    np.asarray(new["endpoint_xy"], np.float32),
                )
                for old, new in zip(saved, command_rows)
            )
            if not matches:
                raise RuntimeError(
                    f"R51 replay changed R49 task {task_id} episode {episode_id}"
                )
            if first_flip is None:
                raise RuntimeError(
                    f"R51 replay found no inversion in task {task_id} episode {episode_id}"
                )
            decision = first_flip["candidate_table"]["decision"]
            rows.append({
                "native_task_id": task_id,
                "episode": episode_id,
                "reset_seed": seed,
                "replay_matches_R49_commands_and_endpoints": True,
                "first_flip": first_flip,
                "clearly_safer_similar_value_candidate_available": decision[
                    "clearly_safer_similar_value_candidate_available"
                ],
            })
            print(
                f"R51 TF-SN {len(rows)}/{len(selected)} task={task_id} "
                f"episode={episode_id} safer_similar="
                f"{decision['clearly_safer_similar_value_candidate_available']}",
                flush=True,
            )
    finally:
        env.close()
    return rows, snapshots


def replay_direct(args, protocol: dict, loaded: dict):
    freeze = loaded["executor_freeze"]
    record = resolve(freeze["executor_record"])
    executor = OfficialCRLExecutor(
        record,
        args.train_dataset,
        freeze["checkpoint_sha256"],
        seed=r32.reset_seed(0, 0),
    )
    env = RewardFreeLargeEnv(max_episode_steps=10_000_000)
    r32_protocol = loaded["R32_protocol"]
    radius = float(r32_protocol["success_radius_m_evaluator_only"])
    horizon = int(r32_protocol["primitive_steps_per_episode"])
    rows = []
    try:
        for task_index, task_id in enumerate(r32_protocol["task_ids"]):
            source_task = loaded[f"R32_task_{task_id}"]
            for source in source_task["episodes"]:
                if bool(source["success"]):
                    continue
                episode = int(source["episode"])
                seed = r32.reset_seed(task_index, episode)
                if seed != int(source["reset_seed"]):
                    raise RuntimeError("R51 direct seed changed")
                np.random.seed(seed)
                observation, info = env.env.reset(
                    seed=seed, options={"task_id": int(task_id)}
                )
                state = np.asarray(observation, np.float32)
                goal_observation = np.asarray(info["goal"], np.float32)
                goal_xy = np.asarray(env.native.cur_goal_xy, np.float32).reshape(2)
                executor.reset_seed(seed)
                executor.begin_native_goal(goal_observation)
                closest = float(np.linalg.norm(state[:2] - goal_xy))
                initial_uprightness = float(
                    r39.quaternion_uprightness(state[None, 3:7])[0]
                )
                first_flip_step = 0 if initial_uprightness <= 0.0 else None
                success = closest <= radius
                for step in range(horizon):
                    if success:
                        break
                    action = executor.action(state, goal_xy)
                    observation, _reward, terminated, truncated, _info = env.env.step(action)
                    state = np.asarray(observation, np.float32)
                    distance = float(np.linalg.norm(state[:2] - goal_xy))
                    closest = min(closest, distance)
                    success = distance <= radius
                    uprightness = float(
                        r39.quaternion_uprightness(state[None, 3:7])[0]
                    )
                    if first_flip_step is None and uprightness <= 0.0:
                        first_flip_step = step + 1
                    if terminated or truncated:
                        raise RuntimeError("R51 direct environment ended early")
                outcome_matches = not bool(success)
                minimum_matches = bool(np.isclose(
                    closest,
                    float(source["minimum_goal_distance_m"]),
                    rtol=0.0,
                    atol=1e-5,
                ))
                rows.append({
                    "native_task_id": int(task_id),
                    "episode": episode,
                    "reset_seed": seed,
                    "R32_recorded_success": False,
                    "R32_recorded_minimum_goal_distance_m": float(
                        source["minimum_goal_distance_m"]
                    ),
                    "current_replay_success": bool(success),
                    "current_replay_failure": not bool(success),
                    "current_replay_matches_R32_outcome": outcome_matches,
                    "current_replay_matches_R32_minimum_goal_distance": minimum_matches,
                    "inverted": first_flip_step is not None,
                    "first_flip_primitive_step": first_flip_step,
                    "minimum_goal_distance_m": closest,
                })
                print(
                    f"R51 direct {len(rows)}/55 task={task_id} "
                    f"episode={episode} success={success} "
                    f"inverted={first_flip_step is not None} "
                    f"matches_R32={outcome_matches}",
                    flush=True,
                )
    finally:
        env.close()
    if len(rows) != 55:
        raise RuntimeError("R51 did not replay all 55 direct failures")
    return rows


def save_candidate_artifact(path: Path, rows: list[dict], snapshots: list[dict]):
    offsets = [0]
    commands, destinations, kind, q, member_q, risk, selected = ([] for _ in range(7))
    for snapshot in snapshots:
        count = len(snapshot["commands"])
        offsets.append(offsets[-1] + count)
        commands.append(np.asarray(snapshot["commands"], np.float32))
        destinations.append(np.asarray(snapshot["destinations"], np.float32))
        kind.append((np.asarray(snapshot["kind"]) == "recorded_edge").astype(np.uint8))
        q.append(np.asarray(snapshot["pessimistic_q"], np.float32))
        member_q.append(np.asarray(snapshot["member_q"], np.float32))
        risk.append(np.asarray(snapshot["member_risk"], np.float32))
        mask = np.zeros(count, bool)
        mask[int(snapshot["selected_index"])] = True
        selected.append(mask)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        np.savez_compressed(
            stream,
            episode_offsets=np.asarray(offsets, np.int64),
            native_task_id=np.asarray([row["native_task_id"] for row in rows], np.int16),
            episode=np.asarray([row["episode"] for row in rows], np.int16),
            first_flip_command=np.asarray([
                row["first_flip"]["command_index"] for row in rows
            ], np.int16),
            command_xy=np.concatenate(commands),
            destination_xy=np.concatenate(destinations),
            kind_recorded_edge=np.concatenate(kind),
            pessimistic_value=np.concatenate(q),
            member_value=np.concatenate(member_q),
            member_inversion_risk=np.concatenate(risk),
            selected=np.concatenate(selected),
        )


def tfsn_phase_path(output: Path) -> Path:
    return output.parent / "tfsn_phase.json"


def save_tfsn_phase(
    path: Path,
    protocol_path: Path,
    candidates: Path,
    rows: list[dict],
) -> None:
    atomic_json(path, {
        "schema_version": 1,
        "replay_revision": REPLAY_REVISION,
        "protocol": str(protocol_path.resolve()),
        "protocol_sha256": r39.sha256(protocol_path),
        "candidate_table_artifact": str(candidates.resolve()),
        "candidate_table_artifact_sha256": r39.sha256(candidates),
        "episodes": len(rows),
        "all_commands_and_endpoints_match_R49": all(
            row["replay_matches_R49_commands_and_endpoints"] for row in rows
        ),
        "tfsn_rows": rows,
    })


def load_tfsn_phase(
    path: Path,
    protocol_path: Path,
    candidates: Path,
) -> list[dict] | None:
    if not path.is_file() or not candidates.is_file():
        return None
    phase = json.loads(path.read_text())
    expected = {
        "schema_version": 1,
        "replay_revision": REPLAY_REVISION,
        "protocol_sha256": r39.sha256(protocol_path),
        "candidate_table_artifact": str(candidates.resolve()),
        "candidate_table_artifact_sha256": r39.sha256(candidates),
        "episodes": 30,
        "all_commands_and_endpoints_match_R49": True,
    }
    for key, value in expected.items():
        if phase.get(key) != value:
            raise RuntimeError(f"R51 saved TF-SN phase has another {key}")
    rows = phase.get("tfsn_rows", [])
    if len(rows) != 30 or any(
        not row.get("replay_matches_R49_commands_and_endpoints", False)
        for row in rows
    ):
        raise RuntimeError("R51 saved TF-SN phase is incomplete")
    with np.load(candidates, allow_pickle=False) as artifact:
        if len(artifact["episode_offsets"]) != 31:
            raise RuntimeError("R51 saved candidate artifact is incomplete")
        if not np.array_equal(
            artifact["native_task_id"],
            np.asarray([row["native_task_id"] for row in rows], np.int16),
        ) or not np.array_equal(
            artifact["episode"],
            np.asarray([row["episode"] for row in rows], np.int16),
        ):
            raise RuntimeError("R51 saved candidate artifact changed episode identity")
    return rows


def summarize_direct_replay(rows: list[dict]) -> dict:
    current_failures = [row for row in rows if row["current_replay_failure"]]
    inverted_all = sum(bool(row["inverted"]) for row in rows)
    inverted_failures = sum(bool(row["inverted"]) for row in current_failures)
    outcome_disagreements = sum(
        not bool(row["current_replay_matches_R32_outcome"]) for row in rows
    )
    minimum_disagreements = sum(
        not bool(row["current_replay_matches_R32_minimum_goal_distance"])
        for row in rows
    )
    return {
        "historically_recorded_R32_failures_selected": len(rows),
        "current_replay_successes": len(rows) - len(current_failures),
        "current_replay_failures": len(current_failures),
        "current_outcome_disagreements_from_R32": int(outcome_disagreements),
        "current_minimum_distance_disagreements_from_R32": int(
            minimum_disagreements
        ),
        "episodes_with_inversion_before_goal_or_horizon": int(inverted_all),
        "inversion_fraction_over_historically_failed_episodes": fraction(
            inverted_all, len(rows)
        ),
        "currently_failed_episodes_with_inversion": int(inverted_failures),
        "inversion_fraction_conditional_on_current_replay_failure": fraction(
            inverted_failures, len(current_failures)
        ),
        "role": (
            "reproducibility_aware_replay_of_historical_failures_not_a_new_"
            "direct_CRL_performance_estimate"
        ),
    }


def evaluate(args: argparse.Namespace) -> dict:
    protocol, r49_protocol, loaded, selected = load_contract(args.protocol)
    phase_path = tfsn_phase_path(args.output)
    tfsn_rows = load_tfsn_phase(phase_path, args.protocol, args.candidates)
    if tfsn_rows is None:
        tfsn_rows, snapshots = replay_tfsn(
            args, protocol, r49_protocol, selected
        )
        save_candidate_artifact(args.candidates, tfsn_rows, snapshots)
        save_tfsn_phase(
            phase_path, args.protocol, args.candidates, tfsn_rows
        )
    else:
        print(
            f"R51 reused completed TF-SN phase: {phase_path}", flush=True
        )
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
    direct_rows = replay_direct(args, protocol, loaded)
    direct_by_key = {
        (row["native_task_id"], row["episode"]): row for row in direct_rows
    }
    direct_source = {
        (int(task["native_task_id"]), int(episode["episode"])): episode
        for task_id in range(1, 6)
        for task in [loaded[f"R32_task_{task_id}"]]
        for episode in task["episodes"]
    }
    paired = []
    for row in tfsn_rows:
        key = (row["native_task_id"], row["episode"])
        direct_saved = direct_source[key]
        direct_replay = direct_by_key.get(key)
        paired.append({
            "native_task_id": key[0],
            "episode": key[1],
            "tfsn_first_flip_had_safer_similar_candidate": row[
                "clearly_safer_similar_value_candidate_available"
            ],
            "direct_CRL_success": bool(direct_saved["success"]),
            "direct_CRL_failed": not bool(direct_saved["success"]),
            "direct_CRL_inverted_if_R32_recorded_failure": (
                bool(direct_replay["inverted"]) if direct_replay else None
            ),
            "direct_CRL_current_replay_success_if_R32_failed": (
                bool(direct_replay["current_replay_success"])
                if direct_replay else None
            ),
            "direct_CRL_current_replay_matches_R32_if_R32_failed": (
                bool(direct_replay["current_replay_matches_R32_outcome"])
                if direct_replay else None
            ),
        })
    alternative_count = sum(
        row["clearly_safer_similar_value_candidate_available"]
        for row in tfsn_rows
    )
    direct_summary = summarize_direct_replay(direct_rows)
    paired_R32_direct_failures = [
        row for row in paired if row["direct_CRL_failed"]
    ]
    paired_current_direct_failures = [
        row for row in paired_R32_direct_failures
        if not row["direct_CRL_current_replay_success_if_R32_failed"]
    ]
    paired_R32_failure_replay_inverted = sum(
        bool(row["direct_CRL_inverted_if_R32_recorded_failure"])
        for row in paired_R32_direct_failures
    )
    paired_current_failure_inverted = sum(
        bool(row["direct_CRL_inverted_if_R32_recorded_failure"])
        for row in paired_current_direct_failures
    )
    checks = {
        "thirty_TF_SN_first_flips_replayed": len(tfsn_rows) == 30,
        "all_TF_SN_commands_and_endpoints_match_R49": all(
            row["replay_matches_R49_commands_and_endpoints"] for row in tfsn_rows
        ),
        "fifty_five_direct_failures_replayed": len(direct_rows) == 55,
        "direct_replay_disagreements_are_measured_not_hidden": all(
            "current_replay_matches_R32_outcome" in row
            and "current_replay_matches_R32_minimum_goal_distance" in row
            for row in direct_rows
        ),
        "candidate_artifact_exists": args.candidates.is_file(),
        "TF_SN_phase_checkpoint_exists": phase_path.is_file(),
        "no_method_or_performance_revision": True,
    }
    payload = {
        "schema_version": 1,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": r39.sha256(args.protocol),
        "replay_revision": REPLAY_REVISION,
        "claim_level": protocol["claim_level"],
        "diagnostic_question": protocol["diagnostic_question"],
        "candidate_rule": {
            "risk": protocol["candidate_risk_definition"],
            "clearly_safer": protocol["clearly_safer_rule"],
            "similar_value": protocol["similar_value_rule"],
            "freeze_timing": protocol["rule_freeze_timing"],
        },
        "tfsn_R49_inversion_failures": {
            "episodes": len(tfsn_rows),
            "episodes_with_clearly_safer_similar_value_candidate": alternative_count,
            "fraction_with_clearly_safer_similar_value_candidate": fraction(
                alternative_count, len(tfsn_rows)
            ),
        },
        "direct_CRL_R32_historical_failures": direct_summary,
        "same_reset_seed_comparison_for_the_30_TF_SN_inversion_failures": {
            "direct_CRL_R32_recorded_successes": int(sum(
                row["direct_CRL_success"] for row in paired
            )),
            "direct_CRL_R32_recorded_failures": len(
                paired_R32_direct_failures
            ),
            "R32_recorded_failures_that_succeed_in_current_replay": int(sum(
                bool(row["direct_CRL_current_replay_success_if_R32_failed"])
                for row in paired_R32_direct_failures
            )),
            "R32_recorded_failures_inverted_before_current_goal_or_horizon": int(
                paired_R32_failure_replay_inverted
            ),
            "inversion_fraction_over_R32_recorded_failures": fraction(
                paired_R32_failure_replay_inverted,
                len(paired_R32_direct_failures),
            ),
            "current_replay_failures": len(paired_current_direct_failures),
            "current_replay_failures_with_inversion": int(
                paired_current_failure_inverted
            ),
            "inversion_fraction_conditional_on_current_replay_failure": fraction(
                paired_current_failure_inverted,
                len(paired_current_direct_failures),
            ),
        },
        "candidate_table_artifact": str(args.candidates.resolve()),
        "candidate_table_artifact_sha256": r39.sha256(args.candidates),
        "tfsn_phase_checkpoint": str(phase_path.resolve()),
        "tfsn_phase_checkpoint_sha256": r39.sha256(phase_path),
        "checks": checks,
        "passed": all(checks.values()),
        "tfsn_rows": tfsn_rows,
        "direct_failure_rows": direct_rows,
        "paired_rows": paired,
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
            "tfsn_R49_inversion_failures",
            "direct_CRL_R32_historical_failures",
            "same_reset_seed_comparison_for_the_30_TF_SN_inversion_failures",
            "candidate_table_artifact",
            "checks",
            "passed",
        )
    }, indent=2, sort_keys=True))
    if not payload["passed"]:
        raise RuntimeError(f"R51 replay failed: {checks}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--executor-freeze", type=Path, required=True)
    parser.add_argument("--train-dataset", type=Path, required=True)
    parser.add_argument("--validation-dataset", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
