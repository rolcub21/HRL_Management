#!/usr/bin/env python3
"""R55: add the exact current target as one R54 live candidate command."""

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
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_bootstrap import (
    atomic_json,
)
from projects.tfsn_consequence_value_iteration.shared.settings import (
    RECORDED_EVIDENCE_PRIOR_WEIGHT,
)
from projects.tfsn_consequence_value_iteration.shared.stochastic_landing_backup import (
    LandingAlias,
    TorchStochasticFirstArrival,
    endpoint_posterior_expectation,
    first_arrival_endpoint_value,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = HERE / "TARGET_CANDIDATE_ROUTER_PROTOCOL_R55.json"
REVISION = "tfsn_ogbench_antmaze_large_target_candidate_router_r55"


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_protocol(path: Path = PROTOCOL) -> dict:
    value = json.loads(Path(path).read_text())
    expected = {
        "protocol_id": REVISION,
        "method_revision": REVISION,
        "base_planner_revision": r54.REVISION,
        "preparation_revision": r54.r48.PREPARATION_REVISION,
        "model_parameters_changed": False,
        "training_performed": False,
        "native_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
    }
    for key, item in expected.items():
        if value.get(key) != item:
            raise RuntimeError(f"R55 protocol has another {key}")
    candidate = value["target_candidate"]
    candidate_expected = {
        "command": "exact_current_target_xy",
        "intended_destination": "exact_current_target_xy",
        "availability": "every_supplied_goal_decision",
        "distance_cutoff": None,
        "model_support_cutoff": None,
        "shortlist": None,
        "selection": "strictly_greater_score_than_the_R54_winner",
        "tie_behavior": "preserve_the_R54_winner",
        "success_radius_read_by_planner": False,
    }
    for key, item in candidate_expected.items():
        if candidate.get(key) != item:
            raise RuntimeError(f"R55 target candidate changed {key}")
    execution = value["execution"]
    if int(execution["commands_per_episode"]) != (
        int(execution["primitive_steps_per_episode"])
        // int(execution["fixed_command_duration"])
    ):
        raise RuntimeError("R55 horizon is not T/tau")
    for item in value["pinned_inputs"].values():
        pinned = resolve(item["path"])
        if r39.sha256(pinned) != item["sha256"]:
            raise RuntimeError(f"R55 pinned input changed: {pinned}")
    keys = [tuple(int(v) for v in row) for row in value[
        "prior_R54_direct_only_episode_keys"
    ]]
    if len(keys) != 13 or len(set(keys)) != 13:
        raise RuntimeError("R55 prior direct-only attribution keys changed")
    return value


class ExactTargetCandidatePlanner(r54.PostureDensityPlanner):
    """R54 plus one exact target candidate with identical outcome semantics."""

    method_revision = REVISION
    planner_name = "R55_R54_plus_exact_current_target_candidate"

    def reset_online_correction_task(self):
        super().reset_online_correction_task()
        self.target_candidate_rows = []

    def _exact_target_candidate_value(
        self,
        state: np.ndarray,
        target: np.ndarray,
        remaining: int,
    ) -> tuple[float, float, dict]:
        commands = np.asarray(target, np.float32).reshape(1, 2)
        destinations = commands.copy()
        source = np.asarray(state, np.float32).reshape(1, 29)
        member_q, member_live, member_unsupported = [], [], []
        for member in range(len(self.consequence.members)):
            outcome = self._model_member_outcomes(source, commands, member)
            endpoint = first_arrival_endpoint_value(
                self.node_field[outcome.node_index],
                self.values[int(remaining) - 1, outcome.node_index],
            )
            member_q.append((outcome.live_mass * endpoint).sum(axis=1))
            member_live.append(outcome.live_mass.sum(axis=1))
            member_unsupported.append(outcome.truncated_mass)
        prior_q = np.stack(member_q, axis=1).astype(np.float32)
        prior_live = np.stack(member_live, axis=1).astype(np.float32)
        prior_unsupported = np.stack(
            member_unsupported, axis=1
        ).astype(np.float32)
        similarity = self._online_similarity(state, commands, destinations)
        if len(similarity):
            endpoint_node, valid = self.landing_alias.query(
                np.asarray(self.online_endpoints, np.float32)[:, :2]
            )
            observed_value = first_arrival_endpoint_value(
                self.node_field[endpoint_node],
                self.values[int(remaining) - 1, endpoint_node],
            )
            observed_alive = (
                valid & np.asarray(self.online_endpoint_alive, bool)
            ).astype(np.float32)
            observed_unsupported = (
                (~valid) & np.asarray(self.online_endpoint_alive, bool)
            ).astype(np.float32)
            observed_value *= observed_alive
            corrected_q = endpoint_posterior_expectation(
                prior_q,
                similarity,
                observed_value,
                RECORDED_EVIDENCE_PRIOR_WEIGHT,
            )
            corrected_live = endpoint_posterior_expectation(
                prior_live,
                similarity,
                observed_alive,
                RECORDED_EVIDENCE_PRIOR_WEIGHT,
            )
            corrected_unsupported = endpoint_posterior_expectation(
                prior_unsupported,
                similarity,
                observed_unsupported,
                RECORDED_EVIDENCE_PRIOR_WEIGHT,
            )
            empirical_live = np.divide(
                (similarity * observed_alive[:, None]).sum(axis=0),
                similarity.sum(axis=0),
                out=np.zeros(1, np.float32),
                where=similarity.sum(axis=0) > 0.0,
            )
        else:
            corrected_q = prior_q
            corrected_live = prior_live
            corrected_unsupported = prior_unsupported
            empirical_live = np.zeros(1, np.float32)
        support = (
            similarity.sum(axis=0)
            if len(similarity)
            else np.zeros(1, np.float32)
        )
        batch = {
            "commands": commands.copy(),
            "destinations": destinations.copy(),
            "offline_connection": prior_live.min(axis=1),
            "corrected_connection": corrected_live.min(axis=1),
            "unsupported_mass_by_member": prior_unsupported,
            "corrected_unsupported_mass_by_member": corrected_unsupported,
            "support": support,
            "empirical": empirical_live,
        }
        self._online_candidate_batches.append(batch)
        return (
            float(corrected_q.min(axis=1)[0]),
            float(corrected_live.min(axis=1)[0]),
            batch,
        )

    @staticmethod
    def _unsupported_row(member: np.ndarray) -> dict:
        value = np.asarray(member, np.float32).reshape(-1)
        return {
            "unsupported_mass_by_member": value.astype(float).tolist(),
            "unsupported_mass_mean": float(value.mean()),
            "unsupported_mass_max": float(value.max(initial=0.0)),
        }

    def choose(self, state, command_index, fields, *args, **kwargs):
        command, diagnostic = super().choose(
            state, command_index, fields, *args, **kwargs
        )
        if self.acquisition_active or not hasattr(fields, "goal"):
            self.target_candidate_rows.append({
                "command_index": int(command_index),
                "available": False,
                "selected": False,
                "reason": "current_phase_does_not_expose_an_exact_target",
            })
            diagnostic.update({
                "target_candidate_available": False,
                "target_candidate_selected": False,
            })
            return command, diagnostic

        state = np.asarray(state, np.float32).reshape(29)
        target = np.asarray(fields.goal, np.float32).reshape(2)
        remaining = int(self.horizon) - int(command_index)
        base_command = np.asarray(command, np.float32).reshape(2).copy()
        base_score = float(diagnostic["selected_score"])
        score, live, batch = self._exact_target_candidate_value(
            state, target, remaining
        )
        selected = bool(score > base_score)
        executed = target.copy() if selected else base_command.copy()
        executed_equals_target = bool(np.array_equal(executed, target))
        unsupported = np.asarray(
            batch["corrected_unsupported_mass_by_member"][0], np.float32
        )
        row = {
            "command_index": int(command_index),
            "available": True,
            "selected": selected,
            "executed_command_equals_target": executed_equals_target,
            "target_xy": target.astype(float).tolist(),
            "target_command_distance_m": float(np.linalg.norm(target - state[:2])),
            "R54_winner_command_xy": base_command.astype(float).tolist(),
            "R54_winner_score": base_score,
            "target_candidate_score": score,
            "target_candidate_score_minus_R54": float(score - base_score),
            "target_candidate_live_mass": live,
            "target_candidate_online_support_mass": float(batch["support"][0]),
            "target_candidate_unsupported_mass_by_member": unsupported.astype(
                float
            ).tolist(),
            "target_candidate_unsupported_mass_mean": float(unsupported.mean()),
            "target_candidate_unsupported_mass_max": float(
                unsupported.max(initial=0.0)
            ),
        }
        self.target_candidate_rows.append(row)
        diagnostic.update({
            "target_candidate_available": True,
            "target_candidate_selected": selected,
            "executed_command_equals_target": executed_equals_target,
            "target_candidate_score": score,
            "target_candidate_score_minus_R54": float(score - base_score),
            "target_candidate_live_mass": live,
            "target_candidate_online_support_mass": float(batch["support"][0]),
            "target_candidate_unsupported_mass_mean": float(unsupported.mean()),
            "target_candidate_unsupported_mass_max": float(
                unsupported.max(initial=0.0)
            ),
        })
        if not selected:
            return command, diagnostic

        self.pending_command = target.copy()
        self.pending_destination = target.copy()
        diagnostic.update({
            "selected_score": score,
            "selected_kind": "exact_current_target_candidate",
            "selected_connection_weight": live,
            "selected_command_distance": float(np.linalg.norm(target - state[:2])),
            "selected_link_destination_xy": target.astype(float).tolist(),
        })
        top = list(diagnostic.get("top_scores", ())) + [score]
        diagnostic["top_scores"] = sorted(top, reverse=True)[:5]
        unsupported_row = self._unsupported_row(unsupported)
        if not self.selected_unsupported_rows:
            raise RuntimeError("R55 expected R54 selected unsupported diagnostic")
        self.selected_unsupported_rows[-1] = unsupported_row
        diagnostic.update({
            "selected_unsupported_mass_by_member": unsupported_row[
                "unsupported_mass_by_member"
            ],
            "selected_unsupported_mass_mean": unsupported_row[
                "unsupported_mass_mean"
            ],
            "selected_unsupported_mass_max": unsupported_row[
                "unsupported_mass_max"
            ],
        })
        return target.copy(), diagnostic


def load_runtime(args, protocol):
    planner, executor, env, summary = r44.r36.r29.load_runtime(
        args,
        protocol,
        planner_class=ExactTargetCandidatePlanner,
        method_revision=REVISION,
        planner_name=ExactTargetCandidatePlanner.planner_name,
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


def _distribution(values: list[float]) -> dict:
    array = np.asarray(values, np.float64)
    if not len(array):
        return {
            "count": 0,
            "mean": None,
            "q10": None,
            "q50": None,
            "q90": None,
            "maximum": None,
        }
    return {
        "count": int(len(array)),
        "mean": float(array.mean()),
        "q10": float(np.quantile(array, 0.10)),
        "q50": float(np.quantile(array, 0.50)),
        "q90": float(np.quantile(array, 0.90)),
        "maximum": float(array.max()),
    }


def _candidate_diagnostics(rows: list[dict], episode_count: int) -> dict:
    decisions = [
        decision
        for row in rows
        for decision in row.get("target_candidate_rows", ())
    ]
    available = [row for row in decisions if row.get("available")]
    selected = [row for row in available if row.get("selected")]
    executed_target = [
        row for row in available if row.get("executed_command_equals_target")
    ]
    selected_episodes = sum(
        any(item.get("selected") for item in row.get("target_candidate_rows", ()))
        for row in rows
    )
    return {
        "episodes": int(episode_count),
        "decisions": int(len(decisions)),
        "available_decisions": int(len(available)),
        "availability_rate": (
            float(len(available) / len(decisions)) if decisions else None
        ),
        "selected_decisions": int(len(selected)),
        "selection_rate_among_available": (
            float(len(selected) / len(available)) if available else None
        ),
        "episodes_with_at_least_one_selection": int(selected_episodes),
        "episode_selection_rate": (
            float(selected_episodes / episode_count) if episode_count else None
        ),
        "executed_command_equals_target_decisions": int(len(executed_target)),
        "executed_command_equals_target_rate": (
            float(len(executed_target) / len(available)) if available else None
        ),
        "candidate_score": _distribution([
            float(row["target_candidate_score"]) for row in available
        ]),
        "candidate_score_minus_R54": _distribution([
            float(row["target_candidate_score_minus_R54"])
            for row in available
        ]),
        "candidate_command_distance_m": _distribution([
            float(row["target_command_distance_m"]) for row in available
        ]),
        "candidate_live_mass": _distribution([
            float(row["target_candidate_live_mass"]) for row in available
        ]),
        "candidate_online_support_mass": _distribution([
            float(row["target_candidate_online_support_mass"])
            for row in available
        ]),
        "candidate_unsupported_mass_mean": _distribution([
            float(row["target_candidate_unsupported_mass_mean"])
            for row in available
        ]),
        "selected_candidate_unsupported_mass_mean": _distribution([
            float(row["target_candidate_unsupported_mass_mean"])
            for row in selected
        ]),
    }


def target_candidate_summary(
    rows: list[dict], prior_direct_only_keys: set[tuple[int, int]]
) -> dict:
    episodes = [
        (int(row["task_id"]), episode)
        for row in rows
        for episode in row["episodes"]
    ]
    prior = [
        (task_id, episode)
        for task_id, episode in episodes
        if (task_id, int(episode["episode"])) in prior_direct_only_keys
    ]
    prior_rows = [episode["R40"] for _, episode in prior]
    all_rows = [episode["R40"] for _, episode in episodes]
    prior_selected = [
        (task_id, int(episode["episode"]))
        for task_id, episode in prior
        if any(
            row.get("selected")
            for row in episode["R40"].get("target_candidate_rows", ())
        )
    ]
    prior_success = [
        (task_id, int(episode["episode"]))
        for task_id, episode in prior
        if episode["R40"]["success"]
    ]
    return {
        "overall": _candidate_diagnostics(all_rows, len(episodes)),
        "prior_R54_direct_only": {
            **_candidate_diagnostics(prior_rows, len(prior)),
            "episode_keys": [list(key) for key in sorted(prior_direct_only_keys)],
            "selected_episode_keys": [list(key) for key in prior_selected],
            "R55_successes": int(len(prior_success)),
            "R55_success_rate": (
                float(len(prior_success) / len(prior)) if prior else None
            ),
            "R55_success_episode_keys": [list(key) for key in prior_success],
        },
    }


def _R54_outcomes(summary: dict) -> dict[tuple[int, int], tuple[bool, bool]]:
    return {
        (int(row["task_id"]), int(episode["episode"])): (
            bool(episode["R40"]["success"]),
            bool(episode["direct_XY"]["success"]),
        )
        for row in summary["rows"]
        for episode in row["episodes"]
    }


def _R55_vs_R54(rows: list[dict], r54_outcomes: dict) -> dict:
    r55 = []
    old = []
    for row in rows:
        task_id = int(row["task_id"])
        for episode in row["episodes"]:
            key = (task_id, int(episode["episode"]))
            r55.append(bool(episode["R40"]["success"]))
            old.append(bool(r54_outcomes[key][0]))
    test = r41.exact_mcnemar(np.asarray(r55, bool), np.asarray(old, bool))
    return {
        "paired_episodes": int(len(r55)),
        "R55_success_rate": float(np.mean(r55)),
        "R54_success_rate": float(np.mean(old)),
        "R55_only": int(test["R40_only"]),
        "R54_only": int(test["direct_XY_only"]),
        "both_success": int(np.sum(np.asarray(r55) & np.asarray(old))),
        "both_fail": int(np.sum(~np.asarray(r55) & ~np.asarray(old))),
        "discordant_pairs": int(test["discordant_pairs"]),
        "exact_two_sided_p_value": float(test["exact_two_sided_p_value"]),
    }


def audit(args) -> dict:
    protocol = load_protocol(args.protocol)
    r44_protocol = r44.load_protocol(args.r44_protocol)
    panel_args = argparse.Namespace(**vars(args))
    panel_args.protocol = args.r44_protocol
    panel = r44.load_panel(panel_args, r44_protocol)
    transitions = json.loads(
        r54.transition_paths(args.preparation)["metadata"].read_text()
    )
    r54_summary = json.loads(
        resolve(protocol["pinned_inputs"]["R54_summary"]["path"]).read_text()
    )
    r54_outcomes = _R54_outcomes(r54_summary)
    computed_direct_only = sorted(
        key for key, (routed, direct) in r54_outcomes.items()
        if (not routed) and direct
    )
    frozen_direct_only = sorted(
        tuple(int(value) for value in row)
        for row in protocol["prior_R54_direct_only_episode_keys"]
    )
    checks = {
        "R54_gate_passed": r54_summary.get("development_gate_passed") is True,
        "R54_summary_passed": r54_summary.get("passed") is True,
        "R54_transitions_passed": transitions.get("passed") is True,
        "R54_transitions_use_32_points": transitions.get(
            "posture_density_quadrature_points"
        ) == int(r54.GAUSSIAN_CIRCLE_QUADRATURE_POINTS),
        "prior_thirteen_direct_only_keys_match_R54": (
            computed_direct_only == frozen_direct_only
        ),
        "forty_frozen_R44_tasks": len(panel["tasks"]) == 40,
        "four_episodes_per_task": protocol["panel"]["episodes_per_task"] == 4,
        "exact_target_has_no_distance_cutoff": protocol["target_candidate"][
            "distance_cutoff"
        ] is None,
        "exact_target_has_no_support_cutoff": protocol["target_candidate"][
            "model_support_cutoff"
        ] is None,
        "exact_target_has_no_shortlist": protocol["target_candidate"][
            "shortlist"
        ] is None,
        "ties_preserve_R54": protocol["target_candidate"]["tie_behavior"]
        == "preserve_the_R54_winner",
        "corrections_reset_per_episode": protocol["execution"][
            "online_correction_scope"
        ] == "reset_every_physical_episode",
        "model_parameters_unchanged": not protocol["model_parameters_changed"],
        "native_rows_absent": not protocol["native_task_rows_loaded"],
        "sealed_hidden_absent": not protocol["sealed_hidden_goal_panel_loaded"],
        "task_reward_absent": not protocol["task_reward_used"],
    }
    payload = {
        "schema_version": 1,
        "method_revision": REVISION,
        "claim_level": protocol["claim_level"],
        "declared_deviations": protocol["declared_deviations"],
        "oracle_inputs": protocol["oracle_inputs"],
        "panel": str(args.panel.resolve()),
        "panel_sha256": r39.sha256(args.panel),
        "computed_prior_R54_direct_only_episode_keys": [
            list(key) for key in computed_direct_only
        ],
        "checks": checks,
        "passed": all(checks.values()),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / "preflight.json", payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["passed"]:
        raise RuntimeError(f"R55 preflight failed: {checks}")
    return payload


def evaluate(args) -> dict:
    protocol = load_protocol(args.protocol)
    audit(args)
    r44_protocol = r44.load_protocol(args.r44_protocol)
    panel_args = argparse.Namespace(**vars(args))
    panel_args.protocol = args.r44_protocol
    panel = r44.load_panel(panel_args, r44_protocol)
    summary_path = args.output / "summary.json"
    if summary_path.is_file():
        saved = json.loads(summary_path.read_text())
        if saved.get("method_revision") != REVISION:
            raise RuntimeError("saved R55 summary has another revision")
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
                if row.get("method_revision") != REVISION:
                    raise RuntimeError("saved R55 task has another revision")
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
                routed["controller"] = ExactTargetCandidatePlanner.planner_name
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
                    raise RuntimeError("paired R55 controller starts differ")
                if not np.allclose(
                    routed_goal, direct_goal, rtol=0.0, atol=1e-7
                ):
                    raise RuntimeError("paired R55 noisy goals differ")
                episodes.append({
                    "episode": int(episode),
                    "reset_seed": int(seed),
                    "initial_states_match": True,
                    "noisy_goals_match": True,
                    "noisy_start_xy": routed_state[:2].tolist(),
                    "noisy_goal_xy": routed_goal.tolist(),
                    # R41's historical schema key is retained so its frozen
                    # exact paired-summary implementation remains reusable.
                    "R40": routed,
                    "direct_XY": direct,
                })
            row = {
                "schema_version": 1,
                "method_revision": REVISION,
                **task,
                "episodes": episodes,
                "paired_summary": r41.paired_summary(episodes),
            }
            atomic_json(task_path, row)
            rows.append(row)
            selected = sum(
                item.get("selected", False)
                for episode in episodes
                for item in episode["R40"]["target_candidate_rows"]
            )
            print(
                f"R55 task={task_id + 1}/40 "
                f"target={row['paired_summary']['R40_success_rate']:.3f} "
                f"direct={row['paired_summary']['direct_XY_success_rate']:.3f} "
                f"target_selected={selected}",
                flush=True,
            )
    finally:
        env.close()

    episodes = [item for row in rows for item in row["episodes"]]
    overall = r41.paired_summary(episodes)
    r54_summary = json.loads(
        resolve(protocol["pinned_inputs"]["R54_summary"]["path"]).read_text()
    )
    r54_outcomes = _R54_outcomes(r54_summary)
    prior_keys = {
        tuple(int(value) for value in row)
        for row in protocol["prior_R54_direct_only_episode_keys"]
    }
    candidate = target_candidate_summary(rows, prior_keys)
    R55_vs_R54 = _R55_vs_R54(rows, r54_outcomes)
    checks = {
        "forty_tasks": len(rows) == 40,
        "one_hundred_sixty_paired_episodes": len(episodes) == 160,
        "direct_replay_matches_R44": overall["direct_XY_success_rate"]
        == r54_summary["overall"]["direct_XY_success_rate"],
        "all_values_bounded": all(
            item["R40"]["value_table_maximum"] <= 1.0 + 1e-6
            and item["R40"]["value_table_minimum"] >= -1e-6
            for item in episodes
        ),
        "all_rows_use_R55_controller": all(
            item["R40"]["controller"]
            == ExactTargetCandidatePlanner.planner_name
            for item in episodes
        ),
        "candidate_available_at_every_executed_decision": (
            candidate["overall"]["available_decisions"]
            == candidate["overall"]["decisions"]
        ),
        "thirteen_prior_direct_only_episodes_present": candidate[
            "prior_R54_direct_only"
        ]["episodes"] == 13,
        "direct_succeeded_on_all_thirteen_prior_episodes": all(
            r54_outcomes[key] == (False, True) for key in prior_keys
        ),
        "native_rows_not_loaded": True,
        "sealed_hidden_not_loaded": True,
    }
    gate = int(overall["R40_only"]) >= int(overall["direct_XY_only"])
    payload = {
        "schema_version": 1,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": r39.sha256(args.protocol),
        "method_revision": REVISION,
        "claim_level": protocol["claim_level"],
        "tasks": len(rows),
        "episodes_per_task": int(protocol["panel"]["episodes_per_task"]),
        "paired_episodes": len(episodes),
        "overall": overall,
        "target_candidate_diagnostics": candidate,
        "R55_vs_R54_descriptive": R55_vs_R54,
        "R54_overall_descriptive": r54_summary["overall"],
        "development_gate_rule": protocol["inference"]["development_gate"],
        "development_gate_passed": bool(gate),
        "checks": checks,
        "passed": all(checks.values()),
        "native_ogbench_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
        "rows": rows,
    }
    atomic_json(summary_path, payload)
    print(json.dumps({
        "tasks": payload["tasks"],
        "paired_episodes": payload["paired_episodes"],
        "R55_overall": overall,
        "R55_vs_R54_descriptive": R55_vs_R54,
        "target_candidate_diagnostics": candidate,
        "development_gate_passed": gate,
        "passed": payload["passed"],
    }, indent=2, sort_keys=True))
    if not payload["passed"]:
        raise RuntimeError(f"R55 evaluation checks failed: {checks}")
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

