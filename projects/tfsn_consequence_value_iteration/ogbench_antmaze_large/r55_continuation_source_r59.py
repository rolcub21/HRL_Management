#!/usr/bin/env python3
"""R59: locate the continuation source in R55 first-flip decisions.

R58 established that continuation, rather than immediate target contact,
usually made the selected waypoint beat the exact target.  R59 keeps the R55
planner and its saved replay unchanged, then performs three diagnostic value
calculations at the recovered first-flip decisions:

* the deployed full graph table (an exact identity check),
* a recorded-edge-only continuation table, and
* a target-recursive table in which the exact target action is available at
  every Bellman layer, as it is after every live R55 replan.

These are post-selection diagnostics.  They never replace a value, command,
model parameter, or online observation used by the replayed planner.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    hard_topological_routing_r44 as r44,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    r55_score_decomposition_r58 as r58,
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
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.r59_value_tables import (
    compute_value_tables,
)
from projects.tfsn_consequence_value_iteration.shared.settings import (
    PAIR_INFERENCE_BATCH,
    RECORDED_EVIDENCE_PRIOR_WEIGHT,
)
from projects.tfsn_consequence_value_iteration.shared.stochastic_landing_backup import (
    AliasedOutcomes,
    endpoint_posterior_expectation,
    first_arrival_endpoint_value,
    quaternion_uprightness,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = HERE / "R55_CONTINUATION_SOURCE_PROTOCOL_R59.json"
AUDIT_REVISION = "tfsn_ogbench_antmaze_large_r55_continuation_source_r59"
TABLE_NAMES = ("full_graph", "recorded_only", "target_recursive")


@contextmanager
def _exclusive_output_lock(output: Path):
    """Serialize audit/replay publication and release automatically on death."""
    output.mkdir(parents=True, exist_ok=True)
    lock_path = output / ".r59-output.lock"
    with lock_path.open("a+") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                "another R59 audit or replay owns the output directory"
            ) from exc
        yield


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _distribution(values) -> dict:
    array = np.asarray(values, np.float64).reshape(-1)
    if not len(array):
        return {
            "count": 0,
            "mean": None,
            "minimum": None,
            "q50": None,
            "maximum": None,
        }
    return {
        "count": int(len(array)),
        "mean": float(array.mean()),
        "minimum": float(array.min()),
        "q50": float(np.quantile(array, 0.5)),
        "maximum": float(array.max()),
    }


def load_contract(path: Path = PROTOCOL):
    protocol = json.loads(Path(path).read_text())
    expected = {
        "protocol_id": AUDIT_REVISION,
        "audit_revision": AUDIT_REVISION,
        "method_revision_under_diagnosis": r55.REVISION,
        "preparation_revision_under_diagnosis": (
            "tfsn_ogbench_antmaze_large_r40_routing_aligned_preparation_r47"
        ),
        "preparation_seed": 0,
        "model_parameters_changed": False,
        "planner_choices_changed": False,
        "training_performed": False,
        "native_task_rows_loaded": False,
        "native_task_coordinates_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
        "environment_reward_consumed": False,
        "task_gradient_updates": 0,
        "acceptance_gate": None,
    }
    for key, value in expected.items():
        if protocol.get(key) != value:
            raise RuntimeError(f"R59 protocol has another {key}")
    if not (
        protocol["deployed_full_table"]["symbol"] == "V"
        and protocol["recorded_only_table"]["symbol"] == "R_rec"
        and protocol["target_recursive_table"]["symbol"] == "W"
    ):
        raise RuntimeError("R59 diagnostic value tables changed")
    selected = [
        tuple(int(item) for item in row)
        for row in protocol["selected_episode_keys"]
    ]
    primary = [
        tuple(int(item) for item in row)
        for row in protocol["primary_continuation_dominant_episode_keys"]
    ]
    negative_rows = protocol["negative_control_episode_keys"]
    if len(negative_rows) != 1:
        raise RuntimeError("R59 negative-control population changed")
    negative = tuple(int(item) for item in negative_rows[0])
    if len(selected) != 9 or len(set(selected)) != 9:
        raise RuntimeError("R59 selected population changed")
    if len(primary) != 8 or len(set(primary)) != 8:
        raise RuntimeError("R59 primary continuation population changed")
    if set(primary) | {negative} != set(selected) or negative in set(primary):
        raise RuntimeError("R59 primary/control population does not partition R58")

    reference = resolve(protocol["method_reference"])
    if r39.sha256(reference) != protocol["method_reference_sha256"]:
        raise RuntimeError("R59 method reference changed")
    pinned = {}
    for name, item in protocol["pinned_inputs"].items():
        source = resolve(item["path"])
        if not source.is_file() or r39.sha256(source) != item["sha256"]:
            raise RuntimeError(f"R59 pinned input changed: {name}")
        pinned[name] = source

    r58_protocol, r55_protocol, r58_loaded, r55_summary = r58.load_contract(
        pinned["R58_protocol"]
    )
    r58_report = json.loads(pinned["R58_report"].read_text())
    if not (
        r58_report.get("passed") is True
        and r58_report.get("replay_acceptance_passed") is True
        and int(r58_report.get("exactly_reproduced_episodes", -1)) == 9
        and int(r58_report.get("first_flip_decisions_attributed", -1)) == 9
        and int(r58_report.get(
            "continuation_dominant_first_flip_decisions", -1
        )) == 8
    ):
        raise RuntimeError("R59 pinned R58 report no longer establishes its premise")
    report_keys = {
        (int(row["task_id"]), int(row["episode"]))
        for row in r58_report["rows"]
    }
    if report_keys != set(selected):
        raise RuntimeError("R59 population differs from the pinned R58 report")
    return (
        protocol,
        r58_protocol,
        r55_protocol,
        r58_loaded,
        r55_summary,
        r58_report,
        pinned,
    )


def _validate_r58_artifact(path: Path, protocol: dict) -> dict:
    selected = {
        tuple(int(item) for item in row)
        for row in protocol["selected_episode_keys"]
    }
    primary = {
        tuple(int(item) for item in row)
        for row in protocol["primary_continuation_dominant_episode_keys"]
    }
    with np.load(path, allow_pickle=False) as stored:
        keys = set(stored.files)
        required = {
            "episode_offsets",
            "task_id",
            "episode",
            "candidate_member_Q",
            "candidate_selected",
            "candidate_exact_target",
            "continuation_dominant",
        }
        if not required.issubset(keys):
            raise RuntimeError("R59 pinned R58 artifact has another schema")
        task = stored["task_id"].astype(int)
        episode = stored["episode"].astype(int)
        offsets = stored["episode_offsets"].astype(np.int64)
        candidate_q = stored["candidate_member_Q"]
        selected_mask = stored["candidate_selected"].astype(bool)
        target_mask = stored["candidate_exact_target"].astype(bool)
        dominant = stored["continuation_dominant"].astype(bool)
    artifact_keys = set(zip(task.tolist(), episode.tolist()))
    segment_checks = []
    for index, key in enumerate(zip(task.tolist(), episode.tolist())):
        begin, stop = int(offsets[index]), int(offsets[index + 1])
        segment_checks.append({
            "key": [int(key[0]), int(key[1])],
            "candidates": stop - begin,
            "one_selected": int(selected_mask[begin:stop].sum()) == 1,
            "one_target": int(target_mask[begin:stop].sum()) == 1,
            "finite_member_Q": bool(np.isfinite(candidate_q[begin:stop]).all()),
            "continuation_dominant_matches_primary": bool(dominant[index])
            == (key in primary),
        })
    return {
        "nine_segments": len(task) == 9 and len(offsets) == 10,
        "population_matches": artifact_keys == selected,
        "segments_nonempty": bool(np.all(np.diff(offsets) > 0)),
        "segments_have_one_selected": all(row["one_selected"] for row in segment_checks),
        "segments_have_one_target": all(row["one_target"] for row in segment_checks),
        "member_Q_is_finite": all(row["finite_member_Q"] for row in segment_checks),
        "primary_flags_match": all(
            row["continuation_dominant_matches_primary"]
            for row in segment_checks
        ),
    }


def _audit_unlocked(args: argparse.Namespace) -> dict:
    (
        protocol,
        r58_protocol,
        _r55_protocol,
        r58_loaded,
        _summary,
        r58_report,
        pinned,
    ) = load_contract(args.protocol)
    report_path = args.output / protocol["outputs"]["report"]
    artifact_path = args.output / protocol["outputs"]["decision_artifact"]
    if report_path.exists() or artifact_path.exists():
        raise RuntimeError(
            "R59 final report/artifact already exists; preflight is immutable"
        )
    r58_cli = r58._validate_cli_inputs(args, r58_protocol, r58_loaded)
    explicit_r58_inputs = {
        "runner_R58_protocol_matches_pinned_input": (
            args.r58_protocol.resolve() == pinned["R58_protocol"].resolve()
        ),
        "runner_R58_report_matches_pinned_input": (
            args.r58_report.resolve() == pinned["R58_report"].resolve()
        ),
        "runner_R58_artifact_matches_pinned_input": (
            args.r58_artifact.resolve()
            == pinned["R58_decision_artifact"].resolve()
        ),
    }
    artifact_checks = _validate_r58_artifact(
        pinned["R58_decision_artifact"], protocol
    )
    checks = {
        "R58_exact_replay_passed": r58_report["replay_acceptance_passed"] is True,
        "R58_reproduced_all_nine_episodes": int(
            r58_report["exactly_reproduced_episodes"]
        ) == 9,
        "R58_attributed_all_nine_first_flips": int(
            r58_report["first_flip_decisions_attributed"]
        ) == 9,
        "R58_has_eight_continuation_dominant_cases": int(
            r58_report["continuation_dominant_first_flip_decisions"]
        ) == 8,
        "all_spatial_components_are_retained": (
            protocol["landing_component_source_trace"]["top_k"] is None
            and protocol["landing_component_source_trace"]["mass_cutoff"]
            is None
        ),
        "full_graph_is_identity_not_intervention": (
            "must_match_the_runtime_planner_values_table" in protocol[
                "deployed_full_table"
            ]["identity_requirement"]
        ),
        "future_online_evidence_is_not_invented": (
            protocol["target_recursive_table"][
                "online_evidence_in_future_table"
            ] is False
        ),
        "diagnostic_has_no_acceptance_gate": protocol["acceptance_gate"] is None,
        "planner_choices_unchanged": not protocol["planner_choices_changed"],
        "model_parameters_unchanged": not protocol["model_parameters_changed"],
        "native_rows_absent": not protocol["native_task_rows_loaded"],
        "sealed_hidden_panel_absent": not protocol[
            "sealed_hidden_goal_panel_loaded"
        ],
        "task_reward_absent": not protocol["task_reward_used"],
        **artifact_checks,
        **r58_cli,
        **explicit_r58_inputs,
    }
    payload = {
        "schema_version": 1,
        "audit_revision": AUDIT_REVISION,
        "claim_level": protocol["claim_level"],
        "declared_deviations": protocol["declared_deviations"],
        "oracle_inputs": protocol["oracle_inputs"],
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": r39.sha256(args.protocol),
        "checks": checks,
        "passed": all(checks.values()),
        "interpretive_report_written": False,
        "continuation_artifact_written": False,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / protocol["outputs"]["preflight"], payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["passed"]:
        raise RuntimeError(f"R59 preflight failed: {checks}")
    return payload


def audit(args: argparse.Namespace) -> dict:
    with _exclusive_output_lock(args.output):
        return _audit_unlocked(args)


def _posterior_components(
    planner,
    state: np.ndarray,
    commands: np.ndarray,
    destinations: np.ndarray,
    outcomes,
    value_tables: dict[str, np.ndarray],
    remaining: int,
) -> dict:
    """Rescore frozen candidates under declared continuation tables."""
    command = np.asarray(commands, np.float32).reshape(-1, 2)
    destination = np.asarray(destinations, np.float32).reshape(-1, 2)
    candidate_count = len(command)
    member_count = len(outcomes)
    immediate_members = []
    live_members = []
    dead_members = []
    unsupported_members = []
    prior_continuation = {name: [] for name in TABLE_NAMES}
    for member, outcome in enumerate(outcomes):
        del member
        contact = planner.node_field[outcome.node_index]
        live = np.asarray(outcome.live_mass, np.float32)
        immediate_members.append((live * contact).sum(axis=1))
        live_members.append(live.sum(axis=1))
        dead_members.append(np.asarray(outcome.dead_mass, np.float32))
        unsupported_members.append(
            np.asarray(outcome.truncated_mass, np.float32)
        )
        for name in TABLE_NAMES:
            continuation = value_tables[name][
                int(remaining) - 1, outcome.node_index
            ]
            prior_continuation[name].append(
                (live * (1.0 - contact) * continuation).sum(axis=1)
            )
    prior_immediate = np.stack(immediate_members, axis=1).astype(np.float32)
    prior_live = np.stack(live_members, axis=1).astype(np.float32)
    prior_dead = np.stack(dead_members, axis=1).astype(np.float32)
    prior_unsupported = np.stack(
        unsupported_members, axis=1
    ).astype(np.float32)
    prior_continuation = {
        name: np.stack(rows, axis=1).astype(np.float32)
        for name, rows in prior_continuation.items()
    }

    similarity = planner._online_similarity(state, command, destination)
    corrected_immediate = prior_immediate.copy()
    corrected_live = prior_live.copy()
    corrected_dead = prior_dead.copy()
    corrected_unsupported = prior_unsupported.copy()
    corrected_continuation = {
        name: value.copy() for name, value in prior_continuation.items()
    }
    online_trace = []
    if len(similarity):
        endpoint_xy = np.asarray(planner.online_endpoints, np.float32)[:, :2]
        endpoint_node, valid = planner.landing_alias.query(endpoint_xy)
        alive_bool = np.asarray(planner.online_endpoint_alive, bool)
        represented_alive = valid & alive_bool
        contact = planner.node_field[endpoint_node]
        observed_immediate = represented_alive.astype(np.float32) * contact
        observed_live = represented_alive.astype(np.float32)
        observed_dead = (~alive_bool).astype(np.float32)
        observed_unsupported = (alive_bool & (~valid)).astype(np.float32)
        corrected_immediate = endpoint_posterior_expectation(
            prior_immediate,
            similarity,
            observed_immediate,
            RECORDED_EVIDENCE_PRIOR_WEIGHT,
        )
        corrected_live = endpoint_posterior_expectation(
            prior_live,
            similarity,
            observed_live,
            RECORDED_EVIDENCE_PRIOR_WEIGHT,
        )
        corrected_dead = endpoint_posterior_expectation(
            prior_dead,
            similarity,
            observed_dead,
            RECORDED_EVIDENCE_PRIOR_WEIGHT,
        )
        corrected_unsupported = endpoint_posterior_expectation(
            prior_unsupported,
            similarity,
            observed_unsupported,
            RECORDED_EVIDENCE_PRIOR_WEIGHT,
        )
        observed_continuation = {}
        for name in TABLE_NAMES:
            observed = (
                represented_alive.astype(np.float32)
                * (1.0 - contact)
                * value_tables[name][int(remaining) - 1, endpoint_node]
            )
            observed_continuation[name] = observed
            corrected_continuation[name] = endpoint_posterior_expectation(
                prior_continuation[name],
                similarity,
                observed,
                RECORDED_EVIDENCE_PRIOR_WEIGHT,
            )
        for observation in range(len(similarity)):
            online_trace.append({
                "observation_index": int(observation),
                "endpoint_xy": endpoint_xy[observation].astype(float).tolist(),
                "aliased_node": int(endpoint_node[observation]),
                "represented": bool(valid[observation]),
                "alive": bool(alive_bool[observation]),
                "contact_field": float(contact[observation]),
                "similarity_by_candidate": similarity[
                    observation
                ].astype(float).tolist(),
                "continuation_value": {
                    name: float(value_tables[name][
                        int(remaining) - 1, endpoint_node[observation]
                    ])
                    for name in TABLE_NAMES
                },
            })

    corrected_q = {
        name: (corrected_immediate + corrected_continuation[name]).astype(
            np.float32
        )
        for name in TABLE_NAMES
    }
    pessimistic = {
        name: value.min(axis=1).astype(np.float32)
        for name, value in corrected_q.items()
    }
    if any(value.shape != (candidate_count, member_count)
           for value in corrected_q.values()):
        raise RuntimeError("R59 posterior rescore has another shape")
    mass_error = float(np.max(np.abs(
        corrected_live + corrected_dead + corrected_unsupported - 1.0
    )))
    if mass_error > 3e-6:
        raise RuntimeError(
            f"R59 posterior mass identity failed: {mass_error}"
        )
    return {
        "prior_immediate": prior_immediate,
        "prior_live": prior_live,
        "prior_dead": prior_dead,
        "prior_unsupported": prior_unsupported,
        "prior_continuation": prior_continuation,
        "corrected_immediate": corrected_immediate,
        "corrected_live": corrected_live,
        "corrected_dead": corrected_dead,
        "corrected_unsupported": corrected_unsupported,
        "corrected_continuation": corrected_continuation,
        "corrected_q": corrected_q,
        "pessimistic": pessimistic,
        "similarity": similarity,
        "online_trace": online_trace,
    }


def _candidate_component_trace(
    planner,
    snapshot: dict,
    candidate_index: int,
    outcomes,
    rescored: dict,
    tables: dict[str, np.ndarray],
) -> dict:
    remaining = int(snapshot["remaining"])
    rows = []
    for member, outcome in enumerate(outcomes):
        means = np.asarray(outcome.spatial_mean_xy[candidate_index], np.float32)
        node, valid = planner.landing_alias.query(means)
        expected_node = np.asarray(
            outcome.node_index[candidate_index], np.int32
        )
        if not np.array_equal(node, expected_node):
            raise RuntimeError("R59 alias trace changed model outcome nodes")
        contact = planner.node_field[node]
        live = np.asarray(outcome.live_mass[candidate_index], np.float32)
        components = []
        for component in range(len(node)):
            component_row = {
                "component": int(component),
                "landing_mean_xy": means[component].astype(float).tolist(),
                "alias_valid": bool(valid[component]),
                "aliased_node": int(node[component]),
                "aliased_node_xy": planner.graph.nodes[
                    node[component], :2
                ].astype(float).tolist(),
                "live_mass": float(live[component]),
                "contact_field": float(contact[component]),
                "continuation_value": {},
                "immediate_contribution": float(
                    live[component] * contact[component]
                ),
                "continuation_contribution": {},
            }
            for name in TABLE_NAMES:
                value = float(tables[name][
                    remaining - 1, node[component]
                ])
                component_row["continuation_value"][name] = value
                component_row["continuation_contribution"][name] = float(
                    live[component] * (1.0 - contact[component]) * value
                )
            components.append(component_row)
        contribution_error = max(
            abs(
                sum(
                    row["continuation_contribution"][name]
                    for row in components
                )
                - float(rescored["prior_continuation"][name][
                    candidate_index, member
                ])
            )
            for name in TABLE_NAMES
        )
        if contribution_error > 3e-6:
            raise RuntimeError(
                "R59 component continuation contributions do not recover "
                f"their prior term: {contribution_error}"
            )
        rows.append({
            "member": int(member),
            "dead_mass": float(outcome.dead_mass[candidate_index]),
            "unsupported_mass": float(outcome.truncated_mass[candidate_index]),
            "component_continuation_sum_max_abs_error": float(
                contribution_error
            ),
            "components": components,
            "prior_immediate": float(
                rescored["prior_immediate"][candidate_index, member]
            ),
            "corrected_immediate": float(
                rescored["corrected_immediate"][candidate_index, member]
            ),
            "prior_continuation": {
                name: float(rescored["prior_continuation"][name][
                    candidate_index, member
                ])
                for name in TABLE_NAMES
            },
            "corrected_continuation": {
                name: float(rescored["corrected_continuation"][name][
                    candidate_index, member
                ])
                for name in TABLE_NAMES
            },
            "corrected_conditional_continuation_value": {
                name: float(np.divide(
                    rescored["corrected_continuation"][name][
                        candidate_index, member
                    ],
                    (
                        rescored["corrected_live"][candidate_index, member]
                        - rescored["corrected_immediate"][
                            candidate_index, member
                        ]
                    ),
                    out=np.asarray(0.0, np.float32),
                    where=(
                        rescored["corrected_live"][candidate_index, member]
                        - rescored["corrected_immediate"][
                            candidate_index, member
                        ]
                    ) > 0.0,
                ))
                for name in TABLE_NAMES
            },
            "online_continuation_delta": {
                name: float(
                    rescored["corrected_continuation"][name][
                        candidate_index, member
                    ]
                    - rescored["prior_continuation"][name][
                        candidate_index, member
                    ]
                )
                for name in TABLE_NAMES
            },
            "corrected_total_Q": {
                name: float(rescored["corrected_q"][name][
                    candidate_index, member
                ])
                for name in TABLE_NAMES
            },
        })
    return {
        "candidate_index": int(candidate_index),
        "candidate_kind": str(snapshot["kind"][candidate_index]),
        "command_xy": snapshot["commands"][candidate_index].astype(float).tolist(),
        "destination_xy": snapshot["destinations"][candidate_index].astype(
            float
        ).tolist(),
        "members": rows,
    }


def _table_choice(snapshot: dict, scores: np.ndarray, name: str) -> dict:
    selected = int(snapshot["selected_index"])
    target = int(snapshot["target_index"])
    winner = int(np.argmax(scores))
    descending = np.sort(scores)[::-1]
    return {
        "table": name,
        "selected_score": float(scores[selected]),
        "target_score": float(scores[target]),
        "selected_minus_target_gap": float(scores[selected] - scores[target]),
        "target_rank": int(1 + np.sum(scores > scores[target])),
        "winner_index": winner,
        "winner_kind": str(snapshot["kind"][winner]),
        "winner_command_xy": snapshot["commands"][winner].astype(float).tolist(),
        "winner_is_exact_target": winner == target,
        "target_tied_for_maximum": bool(scores[target] == scores.max()),
        "top_two_gap": float(descending[0] - descending[1]),
    }


def _source_category(
    continuation_dominant: bool,
    full_gap: float,
    recorded_gap: float,
    recursive_gap: float,
) -> str:
    if not continuation_dominant:
        return "declared_negative_control_local_tie"
    bridge = recorded_gap <= 0.0
    target = recursive_gap <= 0.0
    if bridge and target:
        return "both_bridge_reliance_and_target_action_set_collapse"
    if target:
        return "target_action_set_continuation_collapse"
    if bridge:
        return "waypoint_continuation_depends_on_model_bridges"
    bridge_reduction = recorded_gap < full_gap
    target_reduction = recursive_gap < full_gap
    if bridge_reduction and target_reduction:
        return "both_structural_changes_reduce_gap_without_reversal"
    if target_reduction:
        return "target_recursion_reduces_gap_without_reversal"
    if bridge_reduction:
        return "bridge_removal_reduces_gap_without_reversal"
    return "neither_structural_change_reduces_gap"


class ContinuationSourcePlanner(r58.ScoreDecompositionPlanner):
    """R55/R58 unchanged, with post-selection continuation diagnostics."""

    method_revision = r55.REVISION
    planner_name = r55.ExactTargetCandidatePlanner.planner_name

    def _model_member_outcomes(self, states, commands, member):
        """Capture the exact family-batched R58 outcomes without altering them."""
        outcome = super()._model_member_outcomes(states, commands, member)
        if getattr(self, "_r59_capture_active", False):
            self._r59_captured_calls.append({
                "member": int(member),
                "states": np.asarray(states, np.float32).copy(),
                "commands": np.asarray(commands, np.float32).copy(),
                "node_index": np.asarray(outcome.node_index, np.int32).copy(),
                "live_mass": np.asarray(outcome.live_mass, np.float32).copy(),
                "dead_mass": np.asarray(outcome.dead_mass, np.float32).copy(),
                "truncated_mass": np.asarray(
                    outcome.truncated_mass, np.float32
                ).copy(),
                "spatial_mean_xy": np.asarray(
                    outcome.spatial_mean_xy, np.float32
                ).copy(),
            })
        return outcome

    def choose(self, state, command_index, fields, *args, **kwargs):
        """Run the unchanged R58 choice while retaining its exact model calls."""
        self._r59_captured_calls = []
        self._r59_capture_active = True
        try:
            result = super().choose(
                state, command_index, fields, *args, **kwargs
            )
        finally:
            self._r59_capture_active = False
        snapshot = self.last_decomposition_snapshot
        if snapshot is None:
            return result
        member_count = len(self.consequence.members)
        outcomes = []
        batch_lengths_by_member = []
        for member in range(member_count):
            calls = [
                row for row in self._r59_captured_calls
                if int(row["member"]) == member
            ]
            if not calls:
                raise RuntimeError(
                    "R59 did not capture an R58 model-outcome family"
                )
            batch_lengths_by_member.append(tuple(
                len(row["commands"]) for row in calls
            ))
            captured_commands = np.concatenate([
                row["commands"] for row in calls
            ], axis=0)
            captured_states = np.concatenate([
                row["states"] for row in calls
            ], axis=0)
            if not np.array_equal(captured_commands, snapshot["commands"]):
                raise RuntimeError(
                    "R59 captured commands differ from the R58 snapshot"
                )
            expected_states = np.repeat(
                np.asarray(snapshot["decision_state_29d"], np.float32)[None],
                len(captured_commands),
                axis=0,
            )
            if not np.array_equal(captured_states, expected_states):
                raise RuntimeError(
                    "R59 captured states differ from the R58 source state"
                )
            outcomes.append(AliasedOutcomes(
                node_index=np.concatenate([
                    row["node_index"] for row in calls
                ], axis=0),
                live_mass=np.concatenate([
                    row["live_mass"] for row in calls
                ], axis=0),
                dead_mass=np.concatenate([
                    row["dead_mass"] for row in calls
                ], axis=0),
                truncated_mass=np.concatenate([
                    row["truncated_mass"] for row in calls
                ], axis=0),
                spatial_mean_xy=np.concatenate([
                    row["spatial_mean_xy"] for row in calls
                ], axis=0),
            ))
        if (
            len(batch_lengths_by_member[0]) not in (4, 5)
            or any(
                lengths != batch_lengths_by_member[0]
                for lengths in batch_lengths_by_member[1:]
            )
        ):
            raise RuntimeError(
                "R59 captured member call boundaries changed across the ensemble"
            )
        snapshot["_r59_exact_family_batched_outcomes"] = outcomes
        self._r59_captured_calls = []
        return result

    def _r59_tables(self, goal: np.ndarray) -> dict:
        key = tuple(np.asarray(goal, np.float32).reshape(2).tolist())
        if getattr(self, "_r59_table_key", None) != key:
            self._r59_table_cache = compute_value_tables(
                self,
                np.asarray(goal, np.float32).reshape(2),
                batch_size=int(PAIR_INFERENCE_BATCH),
            )
            self._r59_table_key = key
        return self._r59_table_cache

    def continuation_source(self, snapshot: dict, goal: np.ndarray) -> dict:
        tables = self._r59_tables(goal)
        value_tables = {name: tables[name] for name in TABLE_NAMES}
        state = np.asarray(snapshot["decision_state_29d"], np.float32)
        commands = np.asarray(snapshot["commands"], np.float32)
        destinations = np.asarray(snapshot["destinations"], np.float32)
        outcomes = snapshot.get("_r59_exact_family_batched_outcomes")
        if outcomes is None or len(outcomes) != len(self.consequence.members):
            raise RuntimeError(
                "R59 exact family-batched outcome capture is absent"
            )
        rescored = _posterior_components(
            self,
            state,
            commands,
            destinations,
            outcomes,
            value_tables,
            int(snapshot["remaining"]),
        )
        original_error = float(np.max(np.abs(
            rescored["corrected_q"]["full_graph"]
            - np.asarray(snapshot["corrected_q"], np.float32)
        )))
        if original_error > 3e-6:
            raise RuntimeError(
                "R59 full-graph rescore changed R58 corrected Q: "
                f"{original_error}"
            )
        term_errors = {
            "immediate": float(np.max(np.abs(
                rescored["corrected_immediate"]
                - np.asarray(snapshot["corrected_immediate"], np.float32)
            ))),
            "continuation": float(np.max(np.abs(
                rescored["corrected_continuation"]["full_graph"]
                - np.asarray(snapshot["corrected_continuation"], np.float32)
            ))),
        }
        if max(term_errors.values()) > 3e-6:
            raise RuntimeError(
                "R59 current posterior decomposition changed R58: "
                f"{term_errors}"
            )
        mass_errors = {
            name: float(np.max(np.abs(
                rescored[f"corrected_{name}"]
                - np.asarray(snapshot[f"corrected_{name}"], np.float32)
            )))
            for name in ("live", "dead", "unsupported")
        }
        if max(mass_errors.values()) > 3e-6:
            raise RuntimeError(
                "R59 current posterior mass terms changed R58: "
                f"{mass_errors}"
            )
        selected = int(snapshot["selected_index"])
        target = int(snapshot["target_index"])
        choices = {
            name: _table_choice(snapshot, rescored["pessimistic"][name], name)
            for name in TABLE_NAMES
        }
        full_member_gap = (
            rescored["corrected_q"]["full_graph"][selected]
            - rescored["corrected_q"]["full_graph"][target]
        )
        target_limiter = int(snapshot["target_limiting_member"])
        keep = np.arange(len(full_member_gap)) != target_limiter
        leave_target_limiter_gap = float(
            np.min(rescored["corrected_q"]["full_graph"][selected, keep])
            - np.min(rescored["corrected_q"]["full_graph"][target, keep])
        )
        return {
            "full_graph_identity_max_abs_error": original_error,
            "current_posterior_term_max_abs_error": term_errors,
            "current_posterior_mass_max_abs_error": mass_errors,
            "value_table_full_identity_max_abs_error": float(
                tables["full_identity_max_abs_error"]
            ),
            "table_choices": choices,
            "source_category": _source_category(
                bool(snapshot["continuation_dominant"]),
                choices["full_graph"]["selected_minus_target_gap"],
                choices["recorded_only"]["selected_minus_target_gap"],
                choices["target_recursive"]["selected_minus_target_gap"],
            ),
            "selected": _candidate_component_trace(
                self, snapshot, selected, outcomes, rescored, value_tables
            ),
            "target": _candidate_component_trace(
                self, snapshot, target, outcomes, rescored, value_tables
            ),
            "common_member_selected_minus_target_Q": full_member_gap.astype(
                float
            ).tolist(),
            "ensemble_mean_selected_minus_target_Q": float(
                full_member_gap.mean()
            ),
            "all_members_prefer_selected": bool(np.all(full_member_gap > 0.0)),
            "target_limiting_member": target_limiter,
            "gap_after_removing_target_limiting_member": (
                leave_target_limiter_gap
            ),
            "target_limiter_causes_pairwise_reversal": (
                leave_target_limiter_gap <= 0.0
            ),
            "online_observations": int(len(rescored["similarity"])),
            "online_evidence": rescored["online_trace"],
            "_candidate_arrays": {
                "kind": np.asarray(snapshot["kind"], "U40"),
                "selected": np.arange(len(commands)) == selected,
                "exact_target": np.arange(len(commands)) == target,
                "prior_immediate": rescored["prior_immediate"],
                "corrected_immediate": rescored["corrected_immediate"],
                "prior_continuation": np.stack([
                    rescored["prior_continuation"][name]
                    for name in TABLE_NAMES
                ], axis=1),
                "corrected_continuation": np.stack([
                    rescored["corrected_continuation"][name]
                    for name in TABLE_NAMES
                ], axis=1),
                "corrected_Q": np.stack([
                    rescored["corrected_q"][name]
                    for name in TABLE_NAMES
                ], axis=1),
                "corrected_live": rescored["corrected_live"],
                "corrected_dead": rescored["corrected_dead"],
                "corrected_unsupported": rescored[
                    "corrected_unsupported"
                ],
            },
        }


def _runtime(args, r58_protocol, r55_protocol, loaded):
    planner, executor, env, summary = r58._runtime(
        args, r58_protocol, r55_protocol, loaded
    )
    planner.__class__ = ContinuationSourcePlanner
    return planner, executor, env, summary


def _save_artifact(path: Path, rows: list[dict]) -> None:
    source_rows = [row["first_flip"]["continuation_source"] for row in rows]
    arrays = [source["_candidate_arrays"] for source in source_rows]
    candidate_count = [len(row["kind"]) for row in arrays]
    offsets = np.concatenate((
        np.zeros(1, np.int64), np.cumsum(candidate_count, dtype=np.int64)
    ))
    table_score = np.asarray([
        [
            [
                source["table_choices"][name]["selected_score"],
                source["table_choices"][name]["target_score"],
            ]
            for name in TABLE_NAMES
        ]
        for source in source_rows
    ], np.float32)
    component_shape = (len(rows), 2, 3, 5)
    live = np.empty(component_shape, np.float32)
    contact = np.empty(component_shape, np.float32)
    node = np.empty(component_shape, np.int32)
    valid = np.empty(component_shape, bool)
    landing = np.empty(component_shape + (2,), np.float32)
    continuation = np.empty(component_shape + (len(TABLE_NAMES),), np.float32)
    for case, source in enumerate(source_rows):
        for role_index, role in enumerate(("selected", "target")):
            if len(source[role]["members"]) != 3:
                raise RuntimeError("R59 frozen ensemble member count changed")
            for member_row in source[role]["members"]:
                member = int(member_row["member"])
                if len(member_row["components"]) != 5:
                    raise RuntimeError(
                        "R59 frozen spatial component count changed"
                    )
                for component_row in member_row["components"]:
                    component = int(component_row["component"])
                    index = (case, role_index, member, component)
                    live[index] = component_row["live_mass"]
                    contact[index] = component_row["contact_field"]
                    node[index] = component_row["aliased_node"]
                    valid[index] = component_row["alias_valid"]
                    landing[index] = component_row["landing_mean_xy"]
                    continuation[index] = [
                        component_row["continuation_value"][name]
                        for name in TABLE_NAMES
                    ]
    r39.atomic_npz(
        path,
        task_id=np.asarray([row["task_id"] for row in rows], np.int16),
        episode=np.asarray([row["episode"] for row in rows], np.int16),
        first_flip_command=np.asarray([
            row["first_flip"]["command_index"] for row in rows
        ], np.int16),
        table_names=np.asarray(TABLE_NAMES, "U32"),
        candidate_offsets=offsets,
        candidate_kind=np.concatenate([
            row["kind"] for row in arrays
        ]).astype("U40"),
        candidate_selected=np.concatenate([
            row["selected"] for row in arrays
        ]).astype(bool),
        candidate_exact_target=np.concatenate([
            row["exact_target"] for row in arrays
        ]).astype(bool),
        candidate_prior_immediate=np.concatenate([
            row["prior_immediate"] for row in arrays
        ], axis=0).astype(np.float32),
        candidate_corrected_immediate=np.concatenate([
            row["corrected_immediate"] for row in arrays
        ], axis=0).astype(np.float32),
        candidate_prior_continuation=np.concatenate([
            row["prior_continuation"] for row in arrays
        ], axis=0).astype(np.float32),
        candidate_corrected_continuation=np.concatenate([
            row["corrected_continuation"] for row in arrays
        ], axis=0).astype(np.float32),
        candidate_corrected_Q=np.concatenate([
            row["corrected_Q"] for row in arrays
        ], axis=0).astype(np.float32),
        candidate_corrected_live=np.concatenate([
            row["corrected_live"] for row in arrays
        ], axis=0).astype(np.float32),
        candidate_corrected_dead=np.concatenate([
            row["corrected_dead"] for row in arrays
        ], axis=0).astype(np.float32),
        candidate_corrected_unsupported=np.concatenate([
            row["corrected_unsupported"] for row in arrays
        ], axis=0).astype(np.float32),
        table_selected_target_score=table_score,
        component_live_mass=live,
        component_contact_field=contact,
        component_alias_node=node,
        component_alias_valid=valid,
        component_landing_mean_xy=landing,
        component_continuation_value=continuation,
        source_category=np.asarray([
            source["source_category"] for source in source_rows
        ], "U80"),
        common_member_selected_minus_target_Q=np.asarray([
            source["common_member_selected_minus_target_Q"]
            for source in source_rows
        ], np.float32),
    )


def _drop_private_artifact_arrays(rows: list[dict]) -> None:
    for row in rows:
        source = row["first_flip"]["continuation_source"]
        if "_candidate_arrays" not in source:
            raise RuntimeError("R59 candidate artifact arrays are absent")
        del source["_candidate_arrays"]


def _replay_locked(args: argparse.Namespace) -> dict:
    initial_protocol = load_contract(args.protocol)[0]
    initial_report = args.output / initial_protocol["outputs"]["report"]
    initial_artifact = (
        args.output / initial_protocol["outputs"]["decision_artifact"]
    )
    transaction_path = args.output / ".r59-finalization-in-progress.json"
    if transaction_path.exists():
        # The exclusive flock proves no prior writer is still alive.  A marker
        # therefore denotes an interrupted two-file publication, which is safe
        # to roll back before repeating the exact replay.
        initial_report.unlink(missing_ok=True)
        initial_artifact.unlink(missing_ok=True)
        for pattern in (
            f".{initial_report.name}.*.r59-stage",
            f".{initial_artifact.name}.*.r59-stage",
            f".{initial_report.name}.*.tmp",
            f".{initial_artifact.name}.*.tmp",
        ):
            for partial in args.output.glob(pattern):
                partial.unlink()
        transaction_path.unlink()
    if initial_report.exists() or initial_artifact.exists():
        raise RuntimeError(
            "R59 report/artifact already exists; refuse to mutate its preflight"
        )
    preflight = _audit_unlocked(args)
    (
        protocol,
        r58_protocol,
        r55_protocol,
        loaded,
        summary,
        r58_report,
        _pinned,
    ) = load_contract(args.protocol)
    if args.device != "cuda":
        raise RuntimeError("R59 exact continuation replay requires --device cuda")
    try:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("R59 exact replay requires an available CUDA device")
    except ImportError as exc:
        raise RuntimeError("R59 could not import torch for the CUDA check") from exc

    report_path = args.output / protocol["outputs"]["report"]
    artifact_path = args.output / protocol["outputs"]["decision_artifact"]
    if report_path.exists() or artifact_path.exists():
        raise RuntimeError("R59 final outputs appeared during preflight")
    sources = r58._episode_sources(summary)
    selected_keys = [
        tuple(int(item) for item in row)
        for row in protocol["selected_episode_keys"]
    ]
    r58_rows = {
        (int(row["task_id"]), int(row["episode"])): row
        for row in r58_report["rows"]
    }
    planner, executor, env, _runtime_summary = _runtime(
        args, r58_protocol, r55_protocol, loaded
    )
    rows = []
    try:
        for key in selected_keys:
            task, source_episode = sources[key]
            saved = source_episode["R40"]
            seed = int(source_episode["reset_seed"])
            state, goal = r44.reset_self_drawn_task(env, task, seed)
            r58._assert_equal(
                r58._exact_float32(state[:2], source_episode["noisy_start_xy"]),
                key,
                "noisy_start_xy",
            )
            r58._assert_equal(
                r58._exact_float32(goal, source_episode["noisy_goal_xy"]),
                key,
                "noisy_goal_xy",
            )
            executor.reset_seed(seed)
            planner.rng = np.random.default_rng(seed)
            planner.seed = seed
            planner.goal_key = None
            planner.reset_online_correction_task()
            fields = r44.r36.r29.r56.R56SuppliedGoalField(
                float(r44.r36.r29.r48.SIGMA), goal
            )
            online_states: list[np.ndarray] = []
            memory = [state.copy()]
            success = bool(
                np.linalg.norm(state[:2] - goal)
                <= float(r55_protocol["execution"][
                    "success_radius_m_evaluator_only"
                ])
            )
            first_flip = None
            all_prior_states_upright = bool(
                quaternion_uprightness(state[None, 3:7])[0] > 0.0
            )
            replayed_commands = 0
            for command_index, saved_command in enumerate(saved["commands"]):
                r58._assert_equal(
                    not success, key, "saved command after episode success"
                )
                computed_command, diagnostic = planner.choose(
                    state, command_index, fields, online_states, [memory]
                )
                snapshot = planner.last_decomposition_snapshot
                if snapshot is None:
                    raise RuntimeError("R59 planner omitted R58 decomposition")
                saved_xy = np.asarray(saved_command["command_xy"], np.float32)
                r58._assert_equal(
                    r58._exact_float32(computed_command, saved_xy),
                    key,
                    f"command_{command_index}_xy",
                )
                r58._assert_equal(
                    r58._exact_float32(
                        diagnostic["selected_link_destination_xy"],
                        saved_command["selected_destination_xy"],
                    ),
                    key,
                    f"command_{command_index}_selected_destination_xy",
                )
                r58._assert_equal(
                    float(diagnostic["selected_score"])
                    == float(saved_command["selected_score"]),
                    key,
                    f"command_{command_index}_selected_score",
                )
                trajectory = env.execute(executor, state, saved_xy)
                distance = np.linalg.norm(trajectory[1:, :2] - goal[None], axis=1)
                contact = np.flatnonzero(
                    distance <= float(r55_protocol["execution"][
                        "success_radius_m_evaluator_only"
                    ])
                )
                local_steps = int(contact[0]) + 1 if len(contact) else 100
                endpoint = trajectory[local_steps] if len(contact) else trajectory[-1]
                r58._assert_equal(
                    r58._exact_float32(endpoint[:2], saved_command["endpoint_xy"]),
                    key,
                    f"command_{command_index}_endpoint_xy",
                )
                r58._assert_equal(
                    bool(len(contact)) == bool(saved_command["contact"]),
                    key,
                    f"command_{command_index}_contact_flag",
                )
                r58._assert_equal(
                    local_steps == int(saved_command["primitive_steps"]),
                    key,
                    f"command_{command_index}_primitive_steps",
                )
                uprightness = quaternion_uprightness(trajectory[:, 3:7])
                inverted = np.flatnonzero(uprightness[1:] <= 0.0)
                if (
                    first_flip is None
                    and all_prior_states_upright
                    and uprightness[0] > 0.0
                    and len(inverted)
                ):
                    source = planner.continuation_source(snapshot, goal)
                    endpoint_node, endpoint_valid = planner.landing_alias.query(
                        endpoint[None, :2]
                    )
                    endpoint_node = int(endpoint_node[0])
                    endpoint_valid = bool(endpoint_valid[0])
                    endpoint_inverted = bool(
                        quaternion_uprightness(endpoint[None, 3:7])[0] <= 0.0
                    )
                    represented_alive = endpoint_valid and not endpoint_inverted
                    contact_field = float(
                        planner.node_field[endpoint_node]
                    ) if represented_alive else 0.0
                    value_tables = planner._r59_tables(goal)
                    realized_value = {}
                    for name in TABLE_NAMES:
                        continuation = float(value_tables[name][
                            int(snapshot["remaining"]) - 1, endpoint_node
                        ]) if represented_alive else 0.0
                        realized_value[name] = float(
                            contact_field
                            + (1.0 - contact_field) * continuation
                        ) if represented_alive else 0.0
                    source["realized_selected_outcome"] = {
                        "endpoint_xy": endpoint[:2].astype(float).tolist(),
                        "endpoint_alias_valid": endpoint_valid,
                        "endpoint_node_index": (
                            endpoint_node if endpoint_valid else None
                        ),
                        "endpoint_inverted": endpoint_inverted,
                        "represented_alive": represented_alive,
                        "node_contact_field": contact_field,
                        "first_arrival_value": realized_value,
                    }
                    first_flip = {
                        "command_index": int(command_index),
                        "remaining_horizon_commands": int(snapshot["remaining"]),
                        "primitive_step_in_command": int(inverted[0]) + 1,
                        "minimum_uprightness_in_command": float(uprightness.min()),
                        "R58_decomposition": r58._compact_decomposition(snapshot),
                        "selected_observed_endpoint_xy": endpoint[:2].astype(
                            float
                        ).tolist(),
                        "selected_observed_command_inverted": True,
                        "continuation_source": source,
                    }
                all_prior_states_upright = bool(
                    all_prior_states_upright and np.all(uprightness[1:] > 0.0)
                )
                online_states.extend(row.copy() for row in trajectory[1:])
                memory.extend(row.copy() for row in trajectory[1:])
                state = trajectory[-1].copy()
                success = bool(len(contact))
                replayed_commands += 1
                if success:
                    break
            if not success:
                planner._ingest_pending(online_states)
            r58._assert_equal(
                replayed_commands == len(saved["commands"]),
                key,
                "executed_command_count",
            )
            r58._assert_equal(
                success == bool(saved["success"]), key, "episode_success"
            )
            if first_flip is None:
                raise RuntimeError(
                    f"R59 pinned R58 first flip disappeared for {key}"
                )
            pinned_flip = r58_rows[key]["first_flip"]
            r58._assert_equal(
                int(first_flip["command_index"])
                == int(pinned_flip["command_index"]),
                key,
                "first_flip_command_index",
            )
            r58._assert_equal(
                int(first_flip["primitive_step_in_command"])
                == int(pinned_flip["primitive_step_in_command"]),
                key,
                "first_flip_primitive_step",
            )
            r58._assert_equal(
                int(first_flip["remaining_horizon_commands"])
                == int(pinned_flip["remaining_horizon_commands"]),
                key,
                "first_flip_remaining_horizon",
            )
            r58._assert_equal(
                float(first_flip["minimum_uprightness_in_command"])
                == float(pinned_flip["minimum_uprightness_in_command"]),
                key,
                "first_flip_minimum_uprightness",
            )
            rows.append({
                "task_id": key[0],
                "episode": key[1],
                "reset_seed": seed,
                "all_saved_observables_match_exactly": True,
                "first_flip": first_flip,
            })
            print(
                f"R59 replay {len(rows)}/9 task={key[0]} episode={key[1]} "
                f"source={first_flip['continuation_source']['source_category']}",
                flush=True,
            )
    finally:
        env.close()

    if len(rows) != 9:
        raise RuntimeError("R59 exact replay population is incomplete")
    categories = [
        row["first_flip"]["continuation_source"]["source_category"]
        for row in rows
    ]
    recursive_gaps = [
        row["first_flip"]["continuation_source"]["table_choices"][
            "target_recursive"
        ]["selected_minus_target_gap"]
        for row in rows
    ]
    recorded_gaps = [
        row["first_flip"]["continuation_source"]["table_choices"][
            "recorded_only"
        ]["selected_minus_target_gap"]
        for row in rows
    ]
    full_gaps = [
        row["first_flip"]["continuation_source"]["table_choices"][
            "full_graph"
        ]["selected_minus_target_gap"]
        for row in rows
    ]
    primary_keys = {
        tuple(int(item) for item in key)
        for key in protocol["primary_continuation_dominant_episode_keys"]
    }
    primary_index = [
        index for index, row in enumerate(rows)
        if (int(row["task_id"]), int(row["episode"])) in primary_keys
    ]
    if len(primary_index) != 8:
        raise RuntimeError("R59 primary continuation population is incomplete")
    control_index = [
        index for index in range(len(rows)) if index not in primary_index
    ]
    if len(control_index) != 1:
        raise RuntimeError("R59 negative-control population is incomplete")

    def count(indices, condition):
        return int(sum(bool(condition(index)) for index in indices))

    all_index = list(range(len(rows)))
    structural_counts = {
        "all_nine": {
            "cases": len(all_index),
            "target_recursive_gap_reductions": count(
                all_index, lambda i: recursive_gaps[i] < full_gaps[i]
            ),
            "target_recursive_pairwise_reversals": count(
                all_index, lambda i: recursive_gaps[i] <= 0.0
            ),
            "recorded_only_gap_reductions": count(
                all_index, lambda i: recorded_gaps[i] < full_gaps[i]
            ),
            "recorded_only_pairwise_reversals": count(
                all_index, lambda i: recorded_gaps[i] <= 0.0
            ),
        },
        "eight_primary_continuation_dominant": {
            "cases": len(primary_index),
            "target_recursive_gap_reductions": count(
                primary_index, lambda i: recursive_gaps[i] < full_gaps[i]
            ),
            "target_recursive_pairwise_reversals": count(
                primary_index, lambda i: recursive_gaps[i] <= 0.0
            ),
            "recorded_only_gap_reductions": count(
                primary_index, lambda i: recorded_gaps[i] < full_gaps[i]
            ),
            "recorded_only_pairwise_reversals": count(
                primary_index, lambda i: recorded_gaps[i] <= 0.0
            ),
        },
        "one_predeclared_negative_control": {
            "cases": 1,
            "target_recursive_gap_reductions": count(
                control_index, lambda i: recursive_gaps[i] < full_gaps[i]
            ),
            "target_recursive_pairwise_reversals": count(
                control_index, lambda i: recursive_gaps[i] <= 0.0
            ),
            "recorded_only_gap_reductions": count(
                control_index, lambda i: recorded_gaps[i] < full_gaps[i]
            ),
            "recorded_only_pairwise_reversals": count(
                control_index, lambda i: recorded_gaps[i] <= 0.0
            ),
        },
    }
    acceptance_checks = {
        "R58_exact_replay_acceptance_repeated": all(
            row["all_saved_observables_match_exactly"] for row in rows
        ),
        "deployed_full_table_matches_runtime_values_bitwise": all(
            row["first_flip"]["continuation_source"][
                "value_table_full_identity_max_abs_error"
            ] == 0.0
            for row in rows
        ),
        "deployed_current_rescore_matches_R58": all(
            row["first_flip"]["continuation_source"][
                "full_graph_identity_max_abs_error"
            ] <= 3e-6
            for row in rows
        ),
        "deployed_current_terms_match_R58": all(
            max(row["first_flip"]["continuation_source"][
                "current_posterior_term_max_abs_error"
            ].values()) <= 3e-6
            for row in rows
        ),
        "component_contributions_recover_prior_terms": all(
            member["component_continuation_sum_max_abs_error"] <= 3e-6
            for row in rows
            for role in ("selected", "target")
            for member in row["first_flip"]["continuation_source"][role][
                "members"
            ]
        ),
        "current_posterior_mass_matches_R58": all(
            max(row["first_flip"]["continuation_source"][
                "current_posterior_mass_max_abs_error"
            ].values()) <= 3e-6
            for row in rows
        ),
        "tables_bounded_monotone_and_action_ordered": True,
        "all_candidate_member_terms_saved_in_artifact": True,
    }
    if not all(acceptance_checks.values()):
        raise RuntimeError(
            f"R59 final acceptance failed: {acceptance_checks}"
        )
    stage_artifact = artifact_path.with_name(
        f".{artifact_path.name}.{os.getpid()}.r59-stage"
    )
    stage_report = report_path.with_name(
        f".{report_path.name}.{os.getpid()}.r59-stage"
    )
    if stage_artifact.exists() or stage_report.exists():
        raise RuntimeError("R59 staging paths already exist")
    report = None
    publication_complete = False
    try:
        atomic_json(transaction_path, {
            "schema_version": 1,
            "pid": os.getpid(),
            "report": report_path.name,
            "artifact": artifact_path.name,
        })
        _save_artifact(stage_artifact, rows)
        _drop_private_artifact_arrays(rows)
        report = {
            "schema_version": 1,
            "audit_revision": AUDIT_REVISION,
            "claim_level": protocol["claim_level"],
            "declared_deviations": protocol["declared_deviations"],
            "oracle_inputs": protocol["oracle_inputs"],
            "protocol": str(args.protocol.resolve()),
            "protocol_sha256": r39.sha256(args.protocol),
            "preflight": str((
                args.output / protocol["outputs"]["preflight"]
            ).resolve()),
            "preflight_sha256": r39.sha256(
                args.output / protocol["outputs"]["preflight"]
            ),
            "preflight_passed": bool(preflight["passed"]),
            "replay_acceptance_passed": True,
            "acceptance_checks": acceptance_checks,
            "exactly_reproduced_episodes": len(rows),
            "first_flip_decisions_traced": len(rows),
            "decision_artifact": str(artifact_path.resolve()),
            "decision_artifact_sha256": r39.sha256(stage_artifact),
            "diagnostic_tables": list(TABLE_NAMES),
            "source_category_counts": {
                name: int(categories.count(name))
                for name in sorted(set(categories))
            },
            "structural_counterfactual_counts": structural_counts,
            "target_recursive_pairwise_reversals": int(sum(
                gap <= 0.0 for gap in recursive_gaps
            )),
            "recorded_only_pairwise_reversals": int(sum(
                gap <= 0.0 for gap in recorded_gaps
            )),
            "target_recursive_selected_minus_target_gap": _distribution(
                recursive_gaps
            ),
            "recorded_only_selected_minus_target_gap": _distribution(
                recorded_gaps
            ),
            "target_limiter_caused_pairwise_reversal": int(sum(
                row["first_flip"]["continuation_source"][
                    "target_limiter_causes_pairwise_reversal"
                ]
                for row in rows
            )),
            "counterfactual_scope": protocol["predeclared_readings"][
                "causal_limit"
            ],
            "rows": rows,
            "model_parameters_changed": False,
            "planner_choices_changed": False,
            "task_reward_used": False,
            "native_task_rows_loaded": False,
            "sealed_hidden_goal_panel_loaded": False,
            "passed": True,
        }
        # Prove JSON serializability before either final path becomes visible.
        json.dumps(report, indent=2, sort_keys=True)
        atomic_json(stage_report, report)
        os.replace(stage_artifact, artifact_path)
        os.replace(stage_report, report_path)
        publication_complete = True
    finally:
        if stage_artifact.exists():
            stage_artifact.unlink()
        if stage_report.exists():
            stage_report.unlink()
        if not publication_complete:
            artifact_path.unlink(missing_ok=True)
            report_path.unlink(missing_ok=True)
        transaction_path.unlink(missing_ok=True)
    if report is None:
        raise RuntimeError("R59 final report construction did not complete")
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def replay(args: argparse.Namespace) -> dict:
    with _exclusive_output_lock(args.output):
        return _replay_locked(args)


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser()
    value.add_argument("command", choices=("audit", "replay"))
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
    value.add_argument("--device", default="cuda")
    return value


def main() -> None:
    args = parser().parse_args()
    if args.command == "audit":
        audit(args)
    else:
        replay(args)


if __name__ == "__main__":
    main()
