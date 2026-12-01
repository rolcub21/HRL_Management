#!/usr/bin/env python3
"""R58: exact score decomposition at R55 first-flip decisions.

This is a post-hoc diagnostic.  It replays the commands already saved by R55
to recover the full 29-D command-start states.  The live planner is evaluated
at those states, but its newly computed command is never allowed to alter the
saved replay.  Any mismatch in an observable saved by R55 aborts the complete
diagnostic before either interpretive output is written.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    hard_topological_routing_r44 as r44,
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
from projects.tfsn_consequence_value_iteration.shared.settings import (
    RECORDED_EVIDENCE_PRIOR_WEIGHT,
)
from projects.tfsn_consequence_value_iteration.shared.stochastic_landing_backup import (
    endpoint_posterior_expectation,
    first_arrival_endpoint_value,
    quaternion_uprightness,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = HERE / "R55_SCORE_DECOMPOSITION_PROTOCOL_R58.json"
AUDIT_REVISION = "tfsn_ogbench_antmaze_large_r55_score_decomposition_r58"


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _exact_float32(left, right) -> bool:
    return bool(np.array_equal(
        np.asarray(left, np.float32), np.asarray(right, np.float32)
    ))


def _distribution(values) -> dict:
    array = np.asarray(values, np.float64).reshape(-1)
    if not len(array):
        return {"count": 0, "mean": None, "minimum": None, "q50": None,
                "maximum": None}
    return {
        "count": int(len(array)),
        "mean": float(array.mean()),
        "minimum": float(array.min()),
        "q50": float(np.quantile(array, 0.5)),
        "maximum": float(array.max()),
    }


def load_contract(path: Path = PROTOCOL) -> tuple[dict, dict, dict, dict]:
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
            raise RuntimeError(f"R58 protocol has another {key}")
    if protocol["state_recovery"]["device"] != (
        "cuda_matching_the_original_R55_evaluation"
    ):
        raise RuntimeError("R58 state recovery device changed")
    if "abort_the_entire_diagnostic" not in (
        protocol["replay_acceptance"]["mismatch_policy"]
    ):
        raise RuntimeError("R58 mismatch policy changed")
    selected = [tuple(int(v) for v in row)
                for row in protocol["selected_episode_keys"]]
    if len(selected) != 9 or len(set(selected)) != 9:
        raise RuntimeError("R58 selected population changed")

    reference = resolve(protocol["method_reference"])
    if r39.sha256(reference) != protocol["method_reference_sha256"]:
        raise RuntimeError("R58 method reference changed")
    loaded = {}
    for name, item in protocol["pinned_inputs"].items():
        source = resolve(item["path"])
        if not source.is_file() or r39.sha256(source) != item["sha256"]:
            raise RuntimeError(f"R58 pinned input changed: {name}")
        if source.suffix == ".json":
            loaded[name] = json.loads(source.read_text())

    r55_protocol = r55.load_protocol(resolve(
        protocol["pinned_inputs"]["R55_protocol"]["path"]
    ))
    summary = loaded["R55_summary"]
    final_audit = loaded["R47_final_specification_audit"]
    if summary.get("method_revision") != r55.REVISION:
        raise RuntimeError("R58 source summary has another revision")
    if not final_audit.get("passed") or final_audit.get(
        "method_revision"
    ) != protocol["preparation_revision_under_diagnosis"]:
        raise RuntimeError("R58 final preparation audit changed")
    if not loaded["R54_transition_metadata"].get("passed"):
        raise RuntimeError("R58 R54 transition metadata did not pass")
    return protocol, r55_protocol, loaded, summary


def _episode_sources(summary: dict) -> dict[tuple[int, int], tuple[dict, dict]]:
    sources = {}
    for task in summary["rows"]:
        task_id = int(task["task_id"])
        for episode in task["episodes"]:
            key = (task_id, int(episode["episode"]))
            if key in sources:
                raise RuntimeError(f"R58 duplicate source episode: {key}")
            sources[key] = (task, episode)
    return sources


def _validate_cli_inputs(
    args: argparse.Namespace, protocol: dict, loaded: dict
) -> dict:
    """Require the runner inputs to resolve to the protocol-pinned runtime."""
    pinned = protocol["pinned_inputs"]
    path_checks = {
        "R55_protocol": (args.r55_protocol, pinned["R55_protocol"]["path"]),
        "R44_protocol": (args.r44_protocol, pinned["R44_protocol"]["path"]),
        "R44_panel": (args.panel, pinned["R44_panel"]["path"]),
        "executor_freeze": (
            args.executor_freeze, pinned["executor_freeze"]["path"]
        ),
        "preparation": (
            args.preparation, loaded["R47_final_specification_audit"]["preparation"]
        ),
        "preparation_protocol": (
            args.preparation_protocol,
            loaded["R47_final_specification_audit"]["protocol"],
        ),
    }
    checks = {
        f"runner_{name}_matches_pinned_input": (
            Path(actual).resolve() == resolve(expected).resolve()
        )
        for name, (actual, expected) in path_checks.items()
    }
    checks.update({
        "runner_preparation_seed_is_frozen_zero": (
            int(args.preparation_seed) == int(protocol["preparation_seed"])
        ),
        "runner_train_dataset_exists": args.train_dataset.is_file(),
        "runner_validation_dataset_exists": args.validation_dataset.is_file(),
    })
    return checks


def audit(args: argparse.Namespace) -> dict:
    protocol, _r55_protocol, loaded, summary = load_contract(args.protocol)
    keys = [tuple(int(v) for v in row)
            for row in protocol["selected_episode_keys"]]
    sources = _episode_sources(summary)
    source_checks = []
    for key in keys:
        if key not in sources:
            raise RuntimeError(f"R58 source episode is absent: {key}")
        _task, episode = sources[key]
        source_checks.append({
            "task_id": key[0],
            "episode": key[1],
            "R55_failed": not bool(episode["R40"]["success"]),
            "direct_CRL_succeeded": bool(episode["direct_XY"]["success"]),
            "ten_saved_commands": len(episode["R40"]["commands"]) == 10,
        })
    final_audit = loaded["R47_final_specification_audit"]
    checks = {
        "nine_unique_frozen_episode_keys": len(keys) == 9 and len(set(keys)) == 9,
        "all_source_episodes_present": len(source_checks) == 9,
        "all_R55_source_episodes_failed": all(
            row["R55_failed"] for row in source_checks
        ),
        "direct_CRL_succeeded_on_all_same_resets": all(
            row["direct_CRL_succeeded"] for row in source_checks
        ),
        "all_source_episodes_have_ten_commands": all(
            row["ten_saved_commands"] for row in source_checks
        ),
        "R47_final_specification_passed": final_audit.get("passed") is True,
        "R54_transition_metadata_passed": loaded[
            "R54_transition_metadata"
        ].get("passed") is True,
        "report_is_withheld_until_exact_replay": protocol["outputs"][
            "report_written_only_after_replay_acceptance"
        ] is True,
        "diagnostic_has_no_acceptance_gate": protocol["acceptance_gate"] is None,
        "planner_choices_unchanged": not protocol["planner_choices_changed"],
        "model_parameters_unchanged": not protocol["model_parameters_changed"],
        "native_rows_absent": not protocol["native_task_rows_loaded"],
        "sealed_hidden_panel_absent": not protocol[
            "sealed_hidden_goal_panel_loaded"
        ],
        "task_reward_absent": not protocol["task_reward_used"],
        **_validate_cli_inputs(args, protocol, loaded),
    }
    payload = {
        "schema_version": 1,
        "audit_revision": AUDIT_REVISION,
        "claim_level": protocol["claim_level"],
        "declared_deviations": protocol["declared_deviations"],
        "oracle_inputs": protocol["oracle_inputs"],
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": r39.sha256(args.protocol),
        "source_episode_checks": source_checks,
        "checks": checks,
        "passed": all(checks.values()),
        "interpretive_report_written": False,
        "decision_artifact_written": False,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / protocol["outputs"]["preflight"], payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["passed"]:
        raise RuntimeError(f"R58 preflight failed: {checks}")
    return payload


class ScoreDecompositionPlanner(r55.ExactTargetCandidatePlanner):
    """R55 unchanged, with exact per-member additive score accounting."""

    method_revision = r55.REVISION
    planner_name = r55.ExactTargetCandidatePlanner.planner_name

    @staticmethod
    def _candidate_kind(batch_index: int) -> str:
        # Frozen by the earlier R51 full-candidate replay.  The first three are
        # always present in supplied-goal routing; positive evidence is the
        # only optional fourth family.
        kinds = (
            "model_bridge",
            "recorded_edge",
            "alias_advance",
            "online_positive_evidence",
        )
        if int(batch_index) < 0 or int(batch_index) >= len(kinds):
            raise RuntimeError("R58 encountered an undeclared candidate family")
        return kinds[int(batch_index)]

    def _family_value(self, state, commands, destinations, remaining) -> dict:
        """Run one R55 family inference and retain its additive accounting.

        The parent Q/live/unsupported arithmetic is kept in its original order.
        Decomposition-only posterior expectations are evaluated afterwards, so
        no extra consequence-model call is interleaved between R55 families.
        """
        state = np.asarray(state, np.float32).reshape(29)
        commands = np.asarray(commands, np.float32).reshape(-1, 2)
        destinations = np.asarray(destinations, np.float32).reshape(-1, 2)
        source = np.repeat(state[None], len(commands), axis=0)
        components = {
            name: [] for name in (
                "immediate", "noncontact", "continuation", "dead",
            )
        }
        member_q, member_live, member_unsupported = [], [], []
        for member in range(len(self.consequence.members)):
            outcome = self._model_member_outcomes(source, commands, member)
            contact = self.node_field[outcome.node_index]
            continuation_value = self.values[
                int(remaining) - 1, outcome.node_index
            ]
            live = np.asarray(outcome.live_mass, np.float32)
            endpoint = first_arrival_endpoint_value(
                contact, continuation_value
            )
            # These three lines are the unchanged R55/R54 parent arithmetic.
            member_q.append((live * endpoint).sum(axis=1))
            member_live.append(live.sum(axis=1))
            member_unsupported.append(outcome.truncated_mass)

            immediate = (live * contact).sum(axis=1)
            noncontact = (live * (1.0 - contact)).sum(axis=1)
            continuation = (
                live * (1.0 - contact) * continuation_value
            ).sum(axis=1)
            components["immediate"].append(immediate)
            components["noncontact"].append(noncontact)
            components["continuation"].append(continuation)
            components["dead"].append(outcome.dead_mass)

        prior_q = np.stack(member_q, axis=1).astype(np.float32)
        prior_live = np.stack(member_live, axis=1).astype(np.float32)
        prior_unsupported = np.stack(
            member_unsupported, axis=1
        ).astype(np.float32)
        prior_components = {
            key: np.stack(value, axis=1).astype(np.float32)
            for key, value in components.items()
        }

        similarity = self._online_similarity(state, commands, destinations)
        if len(similarity):
            endpoint_node, valid = self.landing_alias.query(
                np.asarray(self.online_endpoints, np.float32)[:, :2]
            )
            observed_alive_bool = np.asarray(self.online_endpoint_alive, bool)
            represented_alive = valid & observed_alive_bool
            observed_contact = self.node_field[endpoint_node]
            observed_continuation = self.values[
                int(remaining) - 1, endpoint_node
            ]
            observed_value = first_arrival_endpoint_value(
                observed_contact, observed_continuation
            )
            observed_alive = represented_alive.astype(np.float32)
            observed_unsupported = (
                (~valid) & observed_alive_bool
            ).astype(np.float32)
            observed_value *= observed_alive
            # Preserve the original parent posterior call order exactly.
            corrected_q = endpoint_posterior_expectation(
                prior_q, similarity, observed_value,
                RECORDED_EVIDENCE_PRIOR_WEIGHT,
            )
            corrected_live = endpoint_posterior_expectation(
                prior_live, similarity, observed_alive,
                RECORDED_EVIDENCE_PRIOR_WEIGHT,
            )
            corrected_unsupported = endpoint_posterior_expectation(
                prior_unsupported, similarity, observed_unsupported,
                RECORDED_EVIDENCE_PRIOR_WEIGHT,
            )
            empirical_live = np.divide(
                (similarity * observed_alive[:, None]).sum(axis=0),
                similarity.sum(axis=0),
                out=np.zeros(len(commands), np.float32),
                where=similarity.sum(axis=0) > 0.0,
            )
            observed_components = {
                "immediate": represented_alive.astype(np.float32)
                * observed_contact,
                "noncontact": represented_alive.astype(np.float32)
                * (1.0 - observed_contact),
                "continuation": represented_alive.astype(np.float32)
                * (1.0 - observed_contact) * observed_continuation,
                "dead": (~observed_alive_bool).astype(np.float32),
            }
            corrected_components = {
                key: endpoint_posterior_expectation(
                    prior_components[key], similarity,
                    observed_components[key],
                    RECORDED_EVIDENCE_PRIOR_WEIGHT,
                )
                for key in prior_components
            }
            support = similarity.sum(axis=0).astype(np.float32)
        else:
            corrected_q = prior_q
            corrected_live = prior_live
            corrected_unsupported = prior_unsupported
            corrected_components = {
                key: value.copy() for key, value in prior_components.items()
            }
            empirical_live = np.zeros(len(commands), np.float32)
            support = np.zeros(len(commands), np.float32)

        q_error = np.max(np.abs(
            corrected_q
            - (
                corrected_components["immediate"]
                + corrected_components["continuation"]
            )
        ), initial=0.0)
        mass_error = np.max(np.abs(
            corrected_live + corrected_components["dead"]
            + corrected_unsupported - 1.0
        ), initial=0.0)
        split_error = np.max(np.abs(
            corrected_live
            - (
                corrected_components["immediate"]
                + corrected_components["noncontact"]
            )
        ), initial=0.0)
        if q_error > 2e-6 or mass_error > 2e-6 or split_error > 2e-6:
            raise RuntimeError(
                "R58 decomposition identity failed: "
                f"q={q_error} mass={mass_error} live_split={split_error}"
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
        decomposition = {
            **{
                f"prior_{key}": value
                for key, value in prior_components.items()
            },
            **{
                f"corrected_{key}": value
                for key, value in corrected_components.items()
            },
            "prior_q": prior_q,
            "prior_live": prior_live,
            "prior_unsupported": prior_unsupported,
            "corrected_q": corrected_q,
            "corrected_live": corrected_live,
            "corrected_unsupported": corrected_unsupported,
            "support": support,
        }
        return {
            "score": corrected_q.min(axis=1),
            "connection": corrected_live.min(axis=1),
            "member_q": corrected_q,
            "member_live": corrected_live,
            "batch": batch,
            "decomposition": decomposition,
        }

    def _candidate_value(
        self, state, commands, target_index, remaining, reliability, seed,
        return_members=False,
    ):
        if self.acquisition_active:
            return super()._candidate_value(
                state, commands, target_index, remaining, reliability, seed,
                return_members=return_members,
            )
        del reliability, seed
        target = np.asarray(target_index, np.int32).reshape(-1)
        destinations = self.graph.nodes[target, :2].astype(
            np.float32, copy=True
        )
        family = self._candidate_kind(len(self._r58_batches))
        evaluated = self._family_value(
            state, commands, destinations, remaining
        )
        self._r58_batches.append({
            "commands": np.asarray(commands, np.float32).reshape(-1, 2).copy(),
            "destinations": destinations,
            "kind": np.full(len(target), family),
            "connection": np.asarray(evaluated["connection"], np.float32),
            "target_index": target.copy(),
            **evaluated["decomposition"],
        })
        result = (
            evaluated["score"], evaluated["connection"],
            evaluated["member_q"], evaluated["member_live"],
        )
        return result if return_members else result[:2]

    def _exact_target_candidate_value(self, state, target, remaining):
        evaluated = self._family_value(
            state,
            np.asarray(target, np.float32).reshape(1, 2),
            np.asarray(target, np.float32).reshape(1, 2),
            remaining,
        )
        self._r58_target = {
            "commands": np.asarray(target, np.float32).reshape(1, 2).copy(),
            "destinations": np.asarray(target, np.float32).reshape(1, 2).copy(),
            "kind": np.asarray(["exact_current_target_candidate"]),
            "connection": np.asarray(evaluated["connection"], np.float32),
            **evaluated["decomposition"],
        }
        return (
            float(evaluated["score"][0]),
            float(evaluated["connection"][0]),
            evaluated["batch"],
        )

    @staticmethod
    def _flatten(batches: list[dict]) -> dict:
        keys = (
            "commands", "destinations", "kind", "connection",
            "corrected_immediate",
            "corrected_noncontact", "corrected_continuation", "corrected_q",
            "corrected_live", "corrected_dead", "corrected_unsupported",
            "support",
        )
        return {key: np.concatenate([row[key] for row in batches], axis=0)
                for key in keys}

    def choose(self, state, command_index, fields, *args, **kwargs):
        self._r58_batches = []
        self._r58_target = None
        command, diagnostic = super().choose(
            state, command_index, fields, *args, **kwargs
        )
        if self.acquisition_active:
            self.last_decomposition_snapshot = None
            return command, diagnostic
        if not self._r58_batches or self._r58_target is None:
            raise RuntimeError("R58 did not observe both R55 candidate families")
        families = [str(row["kind"][0]) for row in self._r58_batches]
        if families not in (
            ["model_bridge", "recorded_edge", "alias_advance"],
            [
                "model_bridge", "recorded_edge", "alias_advance",
                "online_positive_evidence",
            ],
        ):
            raise RuntimeError(
                f"R58 encountered changed R55 candidate families: {families}"
            )
        base = self._flatten(self._r58_batches)
        target = self._r58_target
        row = self.target_candidate_rows[-1]
        target_q = target["corrected_q"].min(axis=1)
        candidate = {
            key: np.concatenate((base[key], target[key]), axis=0)
            for key in base
        }
        candidate_q = candidate["corrected_q"].min(axis=1)
        target_index = len(base["commands"])

        expected_command = np.asarray(command, np.float32).reshape(2)
        expected_destination = np.asarray(
            diagnostic["selected_link_destination_xy"], np.float32
        ).reshape(2)
        expected_connection = float(diagnostic["selected_connection_weight"])
        expected_score = float(diagnostic["selected_score"])
        command_match = np.flatnonzero(np.all(
            candidate["commands"] == expected_command[None], axis=1
        ))
        if not len(command_match):
            raise RuntimeError("R58 selected command is absent from candidate rows")
        score_error = np.abs(
            candidate_q[command_match].astype(np.float64) - expected_score
        )
        best_error = float(score_error.min())
        exact = command_match[score_error == best_error]
        if best_error != 0.0:
            raise RuntimeError(
                "R58 selected command has no row with the exact saved score"
            )

        # R51 established that diagnostic kind is a presentation label and is
        # not a stable row identity.  Destination and connection resolve only
        # same-command/same-score duplicates; they never exclude a row before
        # the frozen command-plus-score identity has been established.
        if len(exact) > 1:
            resolved = exact[
                np.all(
                    candidate["destinations"][exact]
                    == expected_destination[None], axis=1
                )
                & (
                    candidate["connection"][exact].astype(np.float64)
                    == expected_connection
                )
            ]
            if len(resolved):
                exact = resolved
        selected_index = int(exact[0])
        if len(exact) > 1:
            compared = (
                "corrected_immediate", "corrected_continuation", "corrected_q",
                "corrected_live", "corrected_dead", "corrected_unsupported",
            )
            identical = all(
                all(np.array_equal(candidate[key][exact[0]], candidate[key][index])
                    for index in exact[1:])
                for key in compared
            )
            if not identical:
                raise RuntimeError(
                    "R58 selected row matches multiple candidates with differing "
                    "outcome decompositions"
                )
        if not np.array_equal(
            candidate["destinations"][selected_index], expected_destination
        ) or float(candidate["connection"][selected_index]) != expected_connection:
            raise RuntimeError(
                "R58 command-plus-score row does not reproduce its selected "
                "destination and connection"
            )
        selected_q = float(candidate_q[selected_index])
        if selected_q != expected_score:
            raise RuntimeError("R58 selected decomposition changed R55 score")
        if not np.array_equal(
            candidate["commands"][selected_index],
            expected_command,
        ):
            raise RuntimeError("R58 selected decomposition changed R55 command")

        selected_member = int(np.argmin(
            candidate["corrected_q"][selected_index]
        ))
        target_member = int(np.argmin(
            candidate["corrected_q"][target_index]
        ))
        selected_immediate = candidate["corrected_immediate"][selected_index]
        selected_continuation = candidate[
            "corrected_continuation"
        ][selected_index]
        target_immediate = candidate["corrected_immediate"][target_index]
        target_continuation = candidate[
            "corrected_continuation"
        ][target_index]

        def value(immediate, continuation) -> float:
            return float(np.min(immediate + continuation))

        immediate_shapley = 0.5 * (
            value(selected_immediate, target_continuation)
            - value(target_immediate, target_continuation)
            + value(selected_immediate, selected_continuation)
            - value(target_immediate, selected_continuation)
        )
        continuation_shapley = 0.5 * (
            value(target_immediate, selected_continuation)
            - value(target_immediate, target_continuation)
            + value(selected_immediate, selected_continuation)
            - value(selected_immediate, target_continuation)
        )
        score_gap = selected_q - float(target_q[0])
        if not np.isclose(
            immediate_shapley + continuation_shapley, score_gap,
            rtol=0.0, atol=3e-6,
        ):
            raise RuntimeError("R58 Shapley terms do not recover score gap")
        selected_span = float(np.ptp(
            candidate["corrected_q"][selected_index]
        ))
        target_span = float(np.ptp(candidate["corrected_q"][target_index]))
        descending = np.sort(candidate_q)[::-1]
        top_two_gap = float(descending[0] - descending[1])
        target_rank = int(1 + np.sum(candidate_q > candidate_q[target_index]))
        near_tie = abs(score_gap) <= max(selected_span, target_span)
        continuation_dominant = (
            continuation_shapley > 0.0
            and abs(continuation_shapley) > abs(immediate_shapley)
        )
        predicted_safety_advantage = bool(
            candidate["corrected_dead"][selected_index, selected_member]
            < candidate["corrected_dead"][target_index, selected_member]
        )
        self.last_decomposition_snapshot = {
            **candidate,
            "decision_state_29d": np.asarray(state, np.float32).copy(),
            "command_index": int(command_index),
            "remaining": int(diagnostic["remaining"]),
            "candidate_q": candidate_q.astype(np.float32),
            "target_index": target_index,
            "selected_index": selected_index,
            "selected_limiting_member": selected_member,
            "target_limiting_member": target_member,
            "score_gap": float(score_gap),
            "immediate_shapley": float(immediate_shapley),
            "continuation_shapley": float(continuation_shapley),
            "selected_q_span": selected_span,
            "target_q_span": target_span,
            "candidate_count": int(len(candidate_q)),
            "top_two_gap": top_two_gap,
            "target_rank": target_rank,
            "near_tie": bool(near_tie),
            "continuation_dominant": bool(continuation_dominant),
            "predicted_safety_advantage": predicted_safety_advantage,
        }
        return command, diagnostic


def _runtime(args, protocol: dict, r55_protocol: dict, loaded: dict):
    del protocol, loaded
    runtime_args = argparse.Namespace(**vars(args))
    # Construct the exact R55 runtime first, including its normal validation
    # dataset and frozen transition loader.  The diagnostic subclass adds no
    # instance fields or constructor behavior, so changing only the Python
    # method dispatch preserves every loaded object and numerical artifact.
    planner, executor, env, summary = r55.load_runtime(
        runtime_args, r55_protocol
    )
    planner.__class__ = ScoreDecompositionPlanner
    return planner, executor, env, summary


def _assert_equal(condition: bool, key: tuple[int, int], observable: str):
    if not condition:
        raise RuntimeError(
            f"R58 exact replay mismatch for task {key[0]} episode {key[1]}: "
            f"{observable}; attribution aborted and no report/artifact was written"
        )


def _compact_decomposition(snapshot: dict) -> dict:
    selected = int(snapshot["selected_index"])
    target = int(snapshot["target_index"])
    selected_member = int(snapshot["selected_limiting_member"])
    target_member = int(snapshot["target_limiting_member"])

    def candidate(index: int, limiting: int) -> dict:
        continuation = snapshot["corrected_continuation"][index]
        noncontact = snapshot["corrected_noncontact"][index]
        conditional = np.divide(
            continuation,
            noncontact,
            out=np.zeros_like(continuation),
            where=noncontact > 0.0,
        )
        return {
            "candidate_index": index,
            "candidate_kind": str(snapshot["kind"][index]),
            "command_xy": snapshot["commands"][index].astype(float).tolist(),
            "destination_xy": snapshot["destinations"][index].astype(float).tolist(),
            "pessimistic_live_connection": float(
                snapshot["connection"][index]
            ),
            "limiting_member": limiting,
            "pessimistic_score": float(snapshot["candidate_q"][index]),
            "member_immediate_first_arrival_term": snapshot[
                "corrected_immediate"
            ][index].astype(float).tolist(),
            "member_alive_noncontact_mass": noncontact.astype(float).tolist(),
            "member_conditional_continuation_value": conditional.astype(float).tolist(),
            "member_continuation_term": continuation.astype(float).tolist(),
            "member_total_Q": snapshot["corrected_q"][index].astype(float).tolist(),
            "member_live_mass": snapshot["corrected_live"][index].astype(float).tolist(),
            "member_dead_mass": snapshot["corrected_dead"][index].astype(float).tolist(),
            "member_unsupported_mass": snapshot[
                "corrected_unsupported"
            ][index].astype(float).tolist(),
            "member_Q_span": float(np.ptp(snapshot["corrected_q"][index])),
        }

    return {
        "candidate_count": int(snapshot["candidate_count"]),
        "selected": candidate(selected, selected_member),
        "target": candidate(target, target_member),
        "selected_minus_target_pessimistic_score_gap": float(
            snapshot["score_gap"]
        ),
        "immediate_shapley": float(snapshot["immediate_shapley"]),
        "continuation_shapley": float(snapshot["continuation_shapley"]),
        "top_two_pessimistic_score_gap": float(snapshot["top_two_gap"]),
        "target_rank": int(snapshot["target_rank"]),
        "near_tie": bool(snapshot["near_tie"]),
        "continuation_dominant_advantage": bool(
            snapshot["continuation_dominant"]
        ),
        "predicted_safety_advantage": bool(
            snapshot["predicted_safety_advantage"]
        ),
    }


def replay(args: argparse.Namespace) -> dict:
    preflight = audit(args)
    protocol, r55_protocol, loaded, summary = load_contract(args.protocol)
    if args.device != "cuda":
        raise RuntimeError("R58 exact attribution requires --device cuda")
    try:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("R58 exact attribution requires an available CUDA device")
    except ImportError as exc:
        raise RuntimeError("R58 could not import torch for the CUDA check") from exc

    report_path = args.output / protocol["outputs"]["report"]
    artifact_path = args.output / protocol["outputs"]["decision_artifact"]
    if report_path.exists() or artifact_path.exists():
        raise RuntimeError(
            "R58 report/artifact already exists; refuse to mix another replay"
        )
    sources = _episode_sources(summary)
    selected_keys = [tuple(int(v) for v in row)
                     for row in protocol["selected_episode_keys"]]
    planner, executor, env, _runtime_summary = _runtime(
        args, protocol, r55_protocol, loaded
    )
    rows = []
    first_flip_snapshots = []
    try:
        for key in selected_keys:
            task, source_episode = sources[key]
            saved = source_episode["R40"]
            seed = int(source_episode["reset_seed"])
            state, goal = r44.reset_self_drawn_task(env, task, seed)
            _assert_equal(
                _exact_float32(state[:2], source_episode["noisy_start_xy"]),
                key, "noisy_start_xy",
            )
            _assert_equal(
                _exact_float32(goal, source_episode["noisy_goal_xy"]),
                key, "noisy_goal_xy",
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
            _assert_equal(
                all_prior_states_upright, key, "reset_uprightness_positive"
            )
            replayed_commands = 0
            for command_index, saved_command in enumerate(saved["commands"]):
                _assert_equal(not success, key, "saved command after episode success")
                computed_command, diagnostic = planner.choose(
                    state, command_index, fields, online_states, [memory]
                )
                snapshot = planner.last_decomposition_snapshot
                if snapshot is None:
                    raise RuntimeError("R58 planner omitted decomposition snapshot")
                saved_xy = np.asarray(saved_command["command_xy"], np.float32)
                _assert_equal(
                    _exact_float32(computed_command, saved_xy),
                    key, f"command_{command_index}_xy",
                )
                _assert_equal(
                    _exact_float32(
                        diagnostic["selected_link_destination_xy"],
                        saved_command["selected_destination_xy"],
                    ),
                    key, f"command_{command_index}_selected_destination_xy",
                )
                _assert_equal(
                    float(diagnostic["selected_score"])
                    == float(saved_command["selected_score"]),
                    key, f"command_{command_index}_selected_score",
                )
                trajectory = env.execute(executor, state, saved_xy)
                distance = np.linalg.norm(
                    trajectory[1:, :2] - goal[None], axis=1
                )
                contact = np.flatnonzero(
                    distance <= float(r55_protocol["execution"][
                        "success_radius_m_evaluator_only"
                    ])
                )
                local_steps = int(contact[0]) + 1 if len(contact) else 100
                endpoint = trajectory[local_steps] if len(contact) else trajectory[-1]
                _assert_equal(
                    _exact_float32(endpoint[:2], saved_command["endpoint_xy"]),
                    key, f"command_{command_index}_endpoint_xy",
                )
                _assert_equal(
                    bool(len(contact)) == bool(saved_command["contact"]),
                    key, f"command_{command_index}_contact_flag",
                )
                _assert_equal(
                    local_steps == int(saved_command["primitive_steps"]),
                    key, f"command_{command_index}_primitive_steps",
                )
                uprightness = quaternion_uprightness(trajectory[:, 3:7])
                inverted = np.flatnonzero(uprightness[1:] <= 0.0)
                if (
                    first_flip is None
                    and all_prior_states_upright
                    and uprightness[0] > 0.0
                    and len(inverted)
                ):
                    first_flip = {
                        "command_index": int(command_index),
                        "remaining_horizon_commands": int(snapshot["remaining"]),
                        "primitive_step_in_command": int(inverted[0]) + 1,
                        "minimum_uprightness_in_command": float(uprightness.min()),
                        "decomposition": _compact_decomposition(snapshot),
                    }
                    first_flip_snapshots.append(snapshot)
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
            _assert_equal(
                replayed_commands == len(saved["commands"]), key,
                "executed_command_count",
            )
            _assert_equal(
                success == bool(saved["success"]), key, "episode_success",
            )
            rows.append({
                "task_id": key[0],
                "episode": key[1],
                "reset_seed": seed,
                "all_saved_observables_match_exactly": True,
                "observed_first_flip": first_flip is not None,
                "first_flip": first_flip,
            })
            print(
                f"R58 replay {len(rows)}/9 task={key[0]} episode={key[1]} "
                f"first_flip={first_flip is not None}",
                flush=True,
            )
    finally:
        env.close()

    if len(rows) != 9 or not all(
        row["all_saved_observables_match_exactly"] for row in rows
    ):
        raise RuntimeError("R58 exact replay population is incomplete")
    _save_artifact(
        artifact_path, rows, first_flip_snapshots,
        len(planner.consequence.members),
    )
    artifact_hash = r39.sha256(artifact_path)
    attributed = [row for row in rows if row["first_flip"] is not None]
    decompositions = [row["first_flip"]["decomposition"] for row in attributed]
    continuation_pattern = sum(
        row["near_tie"] and row["continuation_dominant_advantage"]
        for row in decompositions
    )
    report = {
        "schema_version": 1,
        "audit_revision": AUDIT_REVISION,
        "claim_level": protocol["claim_level"],
        "declared_deviations": protocol["declared_deviations"],
        "oracle_inputs": protocol["oracle_inputs"],
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": r39.sha256(args.protocol),
        "preflight": str((args.output / protocol["outputs"]["preflight"]).resolve()),
        "preflight_passed": bool(preflight["passed"]),
        "replay_acceptance_passed": True,
        "exactly_reproduced_episodes": len(rows),
        "first_flip_decisions_attributed": len(attributed),
        "no_observed_flip_episode_keys": [
            [row["task_id"], row["episode"]] for row in rows
            if not row["observed_first_flip"]
        ],
        "decision_artifact": str(artifact_path.resolve()),
        "decision_artifact_sha256": artifact_hash,
        "selected_minus_target_score_gap": _distribution([
            row["selected_minus_target_pessimistic_score_gap"]
            for row in decompositions
        ]),
        "immediate_shapley": _distribution([
            row["immediate_shapley"] for row in decompositions
        ]),
        "continuation_shapley": _distribution([
            row["continuation_shapley"] for row in decompositions
        ]),
        "near_tie_first_flip_decisions": int(sum(
            row["near_tie"] for row in decompositions
        )),
        "continuation_dominant_first_flip_decisions": int(sum(
            row["continuation_dominant_advantage"]
            for row in decompositions
        )),
        "near_tie_and_continuation_dominant_first_flip_decisions": int(
            continuation_pattern
        ),
        "predicted_safety_advantage_first_flip_decisions": int(sum(
            row["predicted_safety_advantage"] for row in decompositions
        )),
        "population_role": protocol["population_role"],
        "winner_selection_caveat": protocol["predeclared_readings"][
            "winner_selection_caveat"
        ],
        "model_parameters_changed": False,
        "planner_choices_changed": False,
        "task_reward_used": False,
        "native_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "rows": rows,
        "passed": True,
    }
    atomic_json(report_path, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def _save_artifact(
    path: Path,
    rows: list[dict],
    snapshots: list[dict],
    ensemble_members: int,
) -> None:
    attributed_rows = [row for row in rows if row["first_flip"] is not None]
    if len(attributed_rows) != len(snapshots):
        raise RuntimeError("R58 first-flip rows and snapshots do not align")
    offsets = [0]
    commands, destinations, kinds, connections = [], [], [], []
    member_q, pessimistic_q = [], []
    selected_mask, target_mask = [], []
    selected_immediate, selected_continuation = [], []
    target_immediate, target_continuation = [], []
    selected_live, selected_dead, selected_unsupported = [], [], []
    target_live, target_dead, target_unsupported = [], [], []
    decision_states, remaining_horizon = [], []
    for snapshot in snapshots:
        count = int(snapshot["candidate_count"])
        offsets.append(offsets[-1] + count)
        commands.append(np.asarray(snapshot["commands"], np.float32))
        destinations.append(np.asarray(snapshot["destinations"], np.float32))
        kinds.append(np.asarray(snapshot["kind"], "U40"))
        connections.append(np.asarray(snapshot["connection"], np.float32))
        member_q.append(np.asarray(snapshot["corrected_q"], np.float32))
        pessimistic_q.append(np.asarray(snapshot["candidate_q"], np.float32))
        selected = np.zeros(count, bool)
        target = np.zeros(count, bool)
        selected[int(snapshot["selected_index"])] = True
        target[int(snapshot["target_index"])] = True
        selected_mask.append(selected)
        target_mask.append(target)
        s = int(snapshot["selected_index"])
        t = int(snapshot["target_index"])
        selected_immediate.append(snapshot["corrected_immediate"][s])
        selected_continuation.append(snapshot["corrected_continuation"][s])
        target_immediate.append(snapshot["corrected_immediate"][t])
        target_continuation.append(snapshot["corrected_continuation"][t])
        selected_live.append(snapshot["corrected_live"][s])
        selected_dead.append(snapshot["corrected_dead"][s])
        selected_unsupported.append(snapshot["corrected_unsupported"][s])
        target_live.append(snapshot["corrected_live"][t])
        target_dead.append(snapshot["corrected_dead"][t])
        target_unsupported.append(snapshot["corrected_unsupported"][t])
        decision_states.append(snapshot["decision_state_29d"])
        remaining_horizon.append(snapshot["remaining"])

    # Missing flips are an allowed exact-replay result.  Keep the NPZ schema
    # valid rather than inventing an attribution or failing on concatenate([]).
    members = int(ensemble_members)
    if members <= 0:
        raise RuntimeError("R58 consequence ensemble has no members")
    candidate_command_xy = (
        np.concatenate(commands, axis=0)
        if commands else np.empty((0, 2), np.float32)
    )
    candidate_destination_xy = (
        np.concatenate(destinations, axis=0)
        if destinations else np.empty((0, 2), np.float32)
    )
    candidate_kind = (
        np.concatenate(kinds, axis=0)
        if kinds else np.empty(0, "U40")
    )
    candidate_connection = (
        np.concatenate(connections, axis=0)
        if connections else np.empty(0, np.float32)
    )
    candidate_member_q = (
        np.concatenate(member_q, axis=0)
        if member_q else np.empty((0, members), np.float32)
    )
    candidate_pessimistic_q = (
        np.concatenate(pessimistic_q, axis=0)
        if pessimistic_q else np.empty(0, np.float32)
    )
    candidate_selected = (
        np.concatenate(selected_mask, axis=0)
        if selected_mask else np.empty(0, bool)
    )
    candidate_exact_target = (
        np.concatenate(target_mask, axis=0)
        if target_mask else np.empty(0, bool)
    )
    def member_rows(values) -> np.ndarray:
        return np.asarray(values, np.float32).reshape(-1, members)

    r39.atomic_npz(
        path,
        episode_offsets=np.asarray(offsets, np.int64),
        task_id=np.asarray([row["task_id"] for row in attributed_rows], np.int16),
        episode=np.asarray([row["episode"] for row in attributed_rows], np.int16),
        reset_seed=np.asarray([row["reset_seed"] for row in attributed_rows], np.int64),
        first_flip_command=np.asarray([
            row["first_flip"]["command_index"] for row in attributed_rows
        ], np.int16),
        first_flip_primitive_step=np.asarray([
            row["first_flip"]["primitive_step_in_command"]
            for row in attributed_rows
        ], np.int16),
        decision_state_29d=np.asarray(
            decision_states, np.float32
        ).reshape(-1, 29),
        remaining_horizon_commands=np.asarray(remaining_horizon, np.int16),
        candidate_command_xy=candidate_command_xy,
        candidate_destination_xy=candidate_destination_xy,
        candidate_kind=candidate_kind,
        candidate_pessimistic_live_connection=candidate_connection,
        candidate_member_Q=candidate_member_q,
        candidate_pessimistic_Q=candidate_pessimistic_q,
        candidate_selected=candidate_selected,
        candidate_exact_target=candidate_exact_target,
        selected_member_immediate=member_rows(selected_immediate),
        selected_member_continuation=member_rows(selected_continuation),
        selected_member_live=member_rows(selected_live),
        selected_member_dead=member_rows(selected_dead),
        selected_member_unsupported=member_rows(selected_unsupported),
        target_member_immediate=member_rows(target_immediate),
        target_member_continuation=member_rows(target_continuation),
        target_member_live=member_rows(target_live),
        target_member_dead=member_rows(target_dead),
        target_member_unsupported=member_rows(target_unsupported),
        selected_limiting_member=np.asarray([
            snapshot["selected_limiting_member"] for snapshot in snapshots
        ], np.int8),
        target_limiting_member=np.asarray([
            snapshot["target_limiting_member"] for snapshot in snapshots
        ], np.int8),
        score_gap=np.asarray([
            snapshot["score_gap"] for snapshot in snapshots
        ], np.float32),
        immediate_shapley=np.asarray([
            snapshot["immediate_shapley"] for snapshot in snapshots
        ], np.float32),
        continuation_shapley=np.asarray([
            snapshot["continuation_shapley"] for snapshot in snapshots
        ], np.float32),
        target_rank=np.asarray([
            snapshot["target_rank"] for snapshot in snapshots
        ], np.int32),
        top_two_pessimistic_score_gap=np.asarray([
            snapshot["top_two_gap"] for snapshot in snapshots
        ], np.float32),
        near_tie=np.asarray([
            snapshot["near_tie"] for snapshot in snapshots
        ], bool),
        continuation_dominant=np.asarray([
            snapshot["continuation_dominant"] for snapshot in snapshots
        ], bool),
        predicted_safety_advantage=np.asarray([
            snapshot["predicted_safety_advantage"] for snapshot in snapshots
        ], bool),
    )


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser()
    value.add_argument("command", choices=("audit", "replay"))
    value.add_argument("--protocol", type=Path, default=PROTOCOL)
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
