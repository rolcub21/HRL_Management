#!/usr/bin/env python3
"""R39: full stochastic landing-distribution first-arrival routing.

R36 reduced every command to ``arrive at the nominated node`` versus ``stay at
the source``.  R39 instead propagates every spatial mixture mode to the
roadmap state where the model predicts it will land.  Predicted inverted
posture modes flow to an absorbing zero-value state.  Online observations add
point masses at their realized endpoint, with the model counting as the one
prior observation declared by the shared method.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    first_arrival_router_r36 as r36,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    long_route_paired_r37 as r37,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_bootstrap import (
    atomic_json,
)
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.prepare_stage import (
    configure_runtime,
    paths,
)
from projects.tfsn_consequence_value_iteration.shared.settings import (
    PAIR_INFERENCE_BATCH,
    RECORDED_EVIDENCE_PRIOR_WEIGHT,
    SITUATION_DENSITY_TRUNCATION_SIGMAS,
)
from projects.tfsn_consequence_value_iteration.shared.stochastic_landing_backup import (
    LandingAlias,
    TorchStochasticFirstArrival,
    endpoint_posterior_expectation,
    first_arrival_endpoint_value,
    model_member_outcomes,
    quaternion_uprightness,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = HERE / "STOCHASTIC_LANDING_ROUTER_PROTOCOL_R39.json"
REFERENCE = HERE / "STOCHASTIC_LANDING_ROUTER_REFERENCE_R39.md"
METHOD_REVISION = "tfsn_ogbench_antmaze_large_stochastic_landing_router_r39"
SPATIAL_COMPONENTS = 5


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def load_protocol(path: Path = PROTOCOL) -> dict:
    value = json.loads(Path(path).read_text())
    expected = {
        "protocol_id": METHOD_REVISION,
        "method_revision": METHOD_REVISION,
        "base_method_revision": r36.METHOD_REVISION,
        "base_preparation_revision": (
            "tfsn_frozen_r74_ogbench_antmaze_large_preparation_r23"
        ),
        "transition_semantics": (
            "pessimistic_ensemble_full_mixture_landing_first_arrival"
        ),
        "inverted_landing_semantics": "absorbing_dead_state_value_zero",
        "online_correction": (
            "model_distribution_prior_weight_one_plus_similar_realized_"
            "endpoint_point_masses"
        ),
        "landing_alias_truncation_sigmas": float(
            SITUATION_DENSITY_TRUNCATION_SIGMAS
        ),
        "truncated_mass_negligibility_rule": (
            "mean_dropped_mass_no_larger_than_float32_machine_epsilon"
        ),
        "native_task_rows_loaded_by_r39": False,
        "sealed_hidden_goal_panel_loaded_by_r39": False,
    }
    for key, item in expected.items():
        if value.get(key) != item:
            raise RuntimeError(f"R39 protocol has another {key}")
    reference = ROOT / value["method_reference"]
    if sha256(reference) != value["method_reference_sha256"]:
        raise RuntimeError("R39 method reference changed")
    if float(value["model_prior_weight"]) != float(
        RECORDED_EVIDENCE_PRIOR_WEIGHT
    ):
        raise RuntimeError("R39 online model prior changed")
    execution = value["execution"]
    if int(execution["commands_per_episode"]) != (
        int(execution["primitive_steps_per_episode"])
        // int(execution["fixed_command_duration"])
    ):
        raise RuntimeError("R39 horizon is not T/tau")
    return value


def transition_paths(output: Path) -> dict[str, Path]:
    root = Path(output).resolve()
    return {
        "root": root,
        "shards": root / "bridge_shards",
        "recorded": root / "recorded_transitions.npz",
        "metadata": root / "metadata.json",
    }


def _runtime_artifacts(args):
    protocol = load_protocol(args.protocol)
    configure_runtime(
        args.preparation,
        "final",
        args.preparation_protocol,
        int(args.preparation_seed),
    )
    artifact = paths(args.preparation, "final")
    runtime_args = SimpleNamespace(
        graph=artifact["graph"],
        device=args.device,
        seed=int(protocol["execution"]["evaluation_seed"]),
        root=args.preparation,
    )
    graph, planner_artifact, _landmark, targets, _weight = (
        r36.r29.r48._load_bridges(runtime_args)
    )
    consequence = r36.r29.r48.AntConsequenceAdapter(
        artifact["consequence"], args.device
    )
    summary = json.loads(artifact["consequence_summary"].read_text())
    return protocol, artifact, graph, targets, consequence, summary, planner_artifact


def _evaluate_outcome_batch(model, alias, states, commands):
    member_index, member_mass, dead, truncated = [], [], [], []
    for member in range(len(model.members)):
        outcome = model_member_outcomes(
            model, alias, states, commands, member
        )
        member_index.append(outcome.node_index)
        member_mass.append(outcome.live_mass)
        dead.append(outcome.dead_mass)
        truncated.append(outcome.truncated_mass)
    return (
        np.stack(member_index).astype(np.int32),
        np.stack(member_mass).astype(np.float32),
        np.stack(dead).astype(np.float32),
        np.stack(truncated).astype(np.float32),
    )


def prepare_transitions(args) -> dict:
    protocol, artifact, graph, targets, model, summary, _planner = (
        _runtime_artifacts(args)
    )
    output = transition_paths(args.transitions)
    output["shards"].mkdir(parents=True, exist_ok=True)
    sigma = float(summary["landing_sigma_m"])
    radius = float(protocol["landing_alias_truncation_sigmas"]) * sigma
    alias = LandingAlias(graph.nodes[:, :2], radius)
    shard_nodes = int(protocol["computational"]["artifact_node_shard"])
    members = len(model.members)
    components = int(model.spatial_members[0].config.components)
    if components != SPATIAL_COMPONENTS:
        raise RuntimeError("R39 consequence mixture component count changed")

    for begin in range(0, graph.node_count, shard_nodes):
        stop = min(begin + shard_nodes, graph.node_count)
        path = output["shards"] / f"nodes_{begin:06d}_{stop:06d}.npz"
        if path.is_file():
            with np.load(path, allow_pickle=False) as stored:
                expected = (members, stop - begin, targets.shape[1], components)
                if stored["node_index"].shape != expected:
                    raise RuntimeError(f"R39 stale transition shard: {path}")
            continue
        local_target = targets[begin:stop]
        states = np.repeat(
            graph.nodes[begin:stop, None], local_target.shape[1], axis=1
        ).reshape(-1, graph.nodes.shape[1])
        commands = graph.nodes[local_target, :2].reshape(-1, 2)
        index_rows, mass_rows, dead_rows, truncated_rows = [], [], [], []
        for pair_begin in range(0, len(states), PAIR_INFERENCE_BATCH):
            pair_stop = min(pair_begin + PAIR_INFERENCE_BATCH, len(states))
            index, mass, dead, truncated = _evaluate_outcome_batch(
                model,
                alias,
                states[pair_begin:pair_stop],
                commands[pair_begin:pair_stop],
            )
            index_rows.append(index)
            mass_rows.append(mass)
            dead_rows.append(dead)
            truncated_rows.append(truncated)
        shape = (members, stop - begin, targets.shape[1], components)
        scalar_shape = (members, stop - begin, targets.shape[1])
        atomic_npz(
            path,
            node_index=np.concatenate(index_rows, axis=1).reshape(shape),
            live_mass=np.concatenate(mass_rows, axis=1).reshape(shape),
            dead_mass=np.concatenate(dead_rows, axis=1).reshape(scalar_shape),
            truncated_mass=np.concatenate(
                truncated_rows, axis=1
            ).reshape(scalar_shape),
        )
        print(f"R39 stochastic transitions nodes={stop}/{graph.node_count}", flush=True)

    if not output["recorded"].is_file():
        states = graph.nodes[graph.source_index]
        commands = graph.commands
        index_rows, mass_rows, dead_rows, truncated_rows = [], [], [], []
        for pair_begin in range(0, len(states), PAIR_INFERENCE_BATCH):
            pair_stop = min(pair_begin + PAIR_INFERENCE_BATCH, len(states))
            index, mass, dead, truncated = _evaluate_outcome_batch(
                model,
                alias,
                states[pair_begin:pair_stop],
                commands[pair_begin:pair_stop],
            )
            index_rows.append(index)
            mass_rows.append(mass)
            dead_rows.append(dead)
            truncated_rows.append(truncated)
        atomic_npz(
            output["recorded"],
            node_index=np.concatenate(index_rows, axis=1),
            live_mass=np.concatenate(mass_rows, axis=1),
            dead_mass=np.concatenate(dead_rows, axis=1),
            truncated_mass=np.concatenate(truncated_rows, axis=1),
        )

    bridge_dead, bridge_truncated, bridge_live = [], [], []
    shard_records = []
    for begin in range(0, graph.node_count, shard_nodes):
        stop = min(begin + shard_nodes, graph.node_count)
        path = output["shards"] / f"nodes_{begin:06d}_{stop:06d}.npz"
        with np.load(path, allow_pickle=False) as stored:
            bridge_dead.append(stored["dead_mass"])
            bridge_truncated.append(stored["truncated_mass"])
            bridge_live.append(stored["live_mass"].sum(axis=-1))
        shard_records.append({
            "begin": begin,
            "stop": stop,
            "file": path.name,
            "sha256": sha256(path),
        })
    with np.load(output["recorded"], allow_pickle=False) as stored:
        recorded_dead = stored["dead_mass"]
        recorded_truncated = stored["truncated_mass"]
        recorded_live = stored["live_mass"].sum(axis=-1)
    bridge_dead = np.concatenate(bridge_dead, axis=1)
    bridge_truncated = np.concatenate(bridge_truncated, axis=1)
    bridge_live = np.concatenate(bridge_live, axis=1)
    all_total = np.concatenate((
        bridge_live.reshape(members, -1)
        + bridge_dead.reshape(members, -1)
        + bridge_truncated.reshape(members, -1),
        recorded_live.reshape(members, -1)
        + recorded_dead.reshape(members, -1)
        + recorded_truncated.reshape(members, -1),
    ), axis=1)
    combined_truncated_mean = float(np.mean(np.concatenate((
        bridge_truncated.reshape(-1), recorded_truncated.reshape(-1)
    ))))
    checks = {
        "all_probability_mass_accounted": bool(
            np.allclose(all_total, 1.0, rtol=1e-5, atol=1e-5)
        ),
        "truncated_mass_is_measured": True,
        "inverted_mass_is_separate_from_computational_truncation": True,
        "computationally_truncated_mass_is_negligible": bool(
            combined_truncated_mean <= np.finfo(np.float32).eps
        ),
        "native_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
    }
    report = {
        "schema_version": 1,
        "method_revision": METHOD_REVISION,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256(args.protocol),
        "preparation": str(args.preparation.resolve()),
        "recorded_graph_sha256": sha256(artifact["graph"]),
        "factorized_consequence_sha256": sha256(artifact["consequence"]),
        "landing_sigma_m": sigma,
        "landing_alias_radius_m": radius,
        "landing_alias_truncation_sigmas": float(
            protocol["landing_alias_truncation_sigmas"]
        ),
        "landing_alias_rule": (
            "each_spatial_component_mean_to_nearest_roadmap_node_inside_radius"
        ),
        "bridge_actions": int(targets.size),
        "recorded_actions": int(graph.edge_count),
        "ensemble_members": int(members),
        "spatial_components_per_member": int(components),
        "bridge_absorbing_dead_mass_mean": float(bridge_dead.mean()),
        "bridge_computational_truncated_mass_mean": float(
            bridge_truncated.mean()
        ),
        "bridge_computational_truncated_mass_max": float(
            bridge_truncated.max(initial=0.0)
        ),
        "recorded_absorbing_dead_mass_mean": float(recorded_dead.mean()),
        "recorded_computational_truncated_mass_mean": float(
            recorded_truncated.mean()
        ),
        "combined_computational_truncated_mass_mean": (
            combined_truncated_mean
        ),
        "computational_truncation_negligibility_threshold": float(
            np.finfo(np.float32).eps
        ),
        "computational_truncation_negligibility_rule": protocol[
            "truncated_mass_negligibility_rule"
        ],
        "recorded_transitions": str(output["recorded"]),
        "recorded_transitions_sha256": sha256(output["recorded"]),
        "bridge_shards": shard_records,
        "checks": checks,
        "passed": all(checks.values()),
        "task_reward_used": False,
        "native_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
    }
    atomic_json(output["metadata"], report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        raise RuntimeError(f"R39 transition preparation failed: {checks}")
    return report


def load_transitions(args, graph):
    output = transition_paths(args.transitions)
    if not output["metadata"].is_file():
        raise FileNotFoundError("prepare the R39 stochastic transitions first")
    report = json.loads(output["metadata"].read_text())
    if report.get("method_revision") != METHOD_REVISION or not report.get("passed"):
        raise RuntimeError("R39 transition metadata has another contract")
    bridge_index, bridge_mass = [], []
    for record in report["bridge_shards"]:
        path = output["shards"] / record["file"]
        if sha256(path) != record["sha256"]:
            raise RuntimeError(f"R39 transition shard changed: {path}")
        with np.load(path, allow_pickle=False) as stored:
            bridge_index.append(stored["node_index"])
            bridge_mass.append(stored["live_mass"])
    with np.load(output["recorded"], allow_pickle=False) as stored:
        recorded_index = stored["node_index"].astype(np.int32)
        recorded_mass = stored["live_mass"].astype(np.float32)
    recorded_alive = (
        quaternion_uprightness(graph.nodes[graph.endpoint_index, 3:7]) > 0.0
    ).astype(np.float32)
    return (
        np.concatenate(bridge_index, axis=1),
        np.concatenate(bridge_mass, axis=1),
        recorded_index,
        recorded_mass,
        recorded_alive,
        report,
    )


class StochasticLandingPlanner(r36.FirstArrivalDestinationPlanner):
    """One endpoint-distribution semantics for supplied and return targets."""

    method_revision = METHOD_REVISION
    planner_name = "R39_full_stochastic_landing_first_arrival_router"

    def configure_stochastic_solver(self, solver, alias, transition_report):
        self.stochastic_solver = solver
        self.landing_alias = alias
        self.transition_report = transition_report

    def _model_member_outcomes(self, states, commands, member):
        """Deployment readout hook; R39/R40 retain component-mean semantics."""
        return model_member_outcomes(
            self.consequence,
            self.landing_alias,
            states,
            commands,
            member,
        )

    def reset_online_correction_task(self):
        super().reset_online_correction_task()
        self.online_endpoints = []
        self.online_endpoint_alive = []

    def _ingest_pending(self, online_states):
        new_endpoint_observation = None
        if (
            self.pending_start is not None
            and len(online_states) > int(self.pending_online_length)
        ):
            if self.pending_destination is None:
                raise RuntimeError("R39 selected destination was not recorded")
            endpoint = np.asarray(online_states[-1], np.float32).reshape(29)
            alive = bool(quaternion_uprightness(endpoint[3:7]) > 0.0)
            arrived = float(
                np.linalg.norm(endpoint[:2] - self.pending_destination)
                <= float(r36.r29.r48.SIGMA)
            )
            self.online_starts.append(self.pending_start.copy())
            self.online_commands.append(self.pending_command.copy())
            self.online_destinations.append(self.pending_destination.copy())
            self.online_outcomes.append(arrived)
            self.online_endpoints.append(endpoint.copy())
            self.online_endpoint_alive.append(alive)
            new_endpoint_observation = arrived
        self.pending_start = None
        self.pending_command = None
        self.pending_destination = None
        return new_endpoint_observation

    def _set_goal(self, fields):
        if not fields.contacted:
            # Acquisition uses the same target router once its hub scorer has
            # chosen a hub.  Raw acquisition gain remains the hub layer's job.
            return super()._set_goal(fields)
        self.acquisition_active = False
        if hasattr(fields, "goal"):
            key = ("stochastic_supplied", *np.asarray(fields.goal, np.float32))
        else:
            rewards = np.asarray(getattr(fields, "rewards", ()), np.float32)
            key = (
                "stochastic_return",
                len(getattr(fields, "coords", ())),
                int(np.sum(rewards > 0.0)),
            )
        if key == self.goal_key:
            return
        self.node_field = np.clip(
            fields.field(self.graph.nodes[:, :2]), 0.0, 1.0
        ).astype(np.float32)
        self.values = self.stochastic_solver.solve(
            self.node_field, int(self.horizon)
        )
        self.coverage = [
            {
                "remaining": remaining,
                "positive_nodes": int(np.sum(self.values[remaining] > 0.0)),
                "positive_fraction": float(np.mean(self.values[remaining] > 0.0)),
                "meaningful_nodes": int(np.sum(self.values[remaining] > 1e-6)),
                "meaningful_fraction": float(np.mean(self.values[remaining] > 1e-6)),
                "minimum": float(self.values[remaining].min(initial=0.0)),
                "maximum": float(self.values[remaining].max(initial=0.0)),
            }
            for remaining in range(1, int(self.horizon) + 1)
        ]
        self.goal_key = key

    def _online_similarity(self, state, commands, destinations):
        commands = np.asarray(commands, np.float32).reshape(-1, 2)
        destinations = np.asarray(destinations, np.float32).reshape(-1, 2)
        if not self.online_starts:
            return np.empty((0, len(commands)), np.float32)
        sigma = float(r36.r29.r48.SIGMA)
        sources = np.asarray(self.online_starts, np.float32)[:, :2]
        observed_commands = np.asarray(self.online_commands, np.float32)
        observed_destinations = np.asarray(
            self.online_destinations, np.float32
        )
        source_distance = np.square(
            (sources - np.asarray(state, np.float32)[None, :2]) / sigma
        ).sum(axis=1)
        command_distance = np.square(
            (observed_commands[:, None] - commands[None]) / sigma
        ).sum(axis=2)
        destination_distance = np.square(
            (observed_destinations[:, None] - destinations[None]) / sigma
        ).sum(axis=2)
        return np.exp(-0.5 * (
            source_distance[:, None] + command_distance + destination_distance
        )).astype(np.float32)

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
        commands = np.asarray(commands, np.float32).reshape(-1, 2)
        target = np.asarray(target_index, np.int32).reshape(-1)
        destinations = self.graph.nodes[target, :2].astype(np.float32, copy=True)
        source = np.repeat(
            np.asarray(state, np.float32).reshape(1, 29), len(commands), axis=0
        )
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
            empirical_live_mass = np.divide(
                (similarity * observed_alive[:, None]).sum(axis=0),
                similarity.sum(axis=0),
                out=np.zeros(len(commands), np.float32),
                where=similarity.sum(axis=0) > 0.0,
            )
        else:
            corrected_q = prior_q
            corrected_live = prior_live
            corrected_unsupported = prior_unsupported
            empirical_live_mass = np.zeros(len(commands), np.float32)
        support = similarity.sum(axis=0) if len(similarity) else np.zeros(
            len(commands), np.float32
        )
        self._online_candidate_batches.append({
            "commands": commands.copy(),
            "destinations": destinations,
            "offline_connection": prior_live.min(axis=1),
            "corrected_connection": corrected_live.min(axis=1),
            "unsupported_mass_by_member": prior_unsupported,
            "corrected_unsupported_mass_by_member": corrected_unsupported,
            "support": support,
            "empirical": empirical_live_mass,
        })
        if return_members:
            return (
                corrected_q.min(axis=1),
                corrected_live.min(axis=1),
                corrected_q,
                corrected_live,
            )
        return corrected_q.min(axis=1), corrected_live.min(axis=1)

    def _positive_evidence_value(self, state, commands, fields, remaining, seed):
        nearest = self.node_xy_tree.query(commands, k=1, workers=-1)[1]
        return self._candidate_value(
            state,
            commands,
            nearest,
            remaining,
            np.ones(len(commands), np.float32),
            seed,
        )

    def choose(self, *args, **kwargs):
        command, diagnostic = super().choose(*args, **kwargs)
        if not self.acquisition_active:
            diagnostic.update({
                "routing_value_semantics": (
                    "probability_of_first_arrival_under_full_landing_distribution"
                ),
                "routing_backup": "sum_j_P_j_times_V_j",
                "routing_failure_continuation": None,
                "inverted_landing_semantics": "absorbing_dead_state_value_zero",
                "online_outcome_definition": "realized_endpoint_point_mass",
                "model_prior_weight": float(RECORDED_EVIDENCE_PRIOR_WEIGHT),
                "legacy_binary_arrival_correction_used": False,
                "legacy_scalar_reliability_multiplier_used_for_live_model": False,
            })
        return command, diagnostic


class StochasticHubReachability:
    """On-demand hub columns using the exact same R39 Bellman solver."""

    # The scalar wrapper bounds memory; it does not shortlist or approximate
    # the target set.  Callers still evaluate the exact global hub argmax.
    target_batch = 1

    def __init__(self, solver, node_xy, landing_sigma):
        self.solver = solver
        self.node_xy = np.asarray(node_xy, np.float32).reshape(-1, 2)
        self.landing_sigma = float(landing_sigma)
        if self.landing_sigma <= 0.0:
            raise ValueError("hub landing scale must be positive")

    def set_bridge_weight(self, _legacy_binary_weight):
        """Reject the old arrive/stay correction as a transition model.

        R39 online endpoint evidence is consumed by the receding-horizon live
        action evaluator.  It is never converted back into a scalar bridge
        arrival probability for this solver.
        """
        return None

    def solve(self, targets, horizon, current_node):
        target = np.asarray(targets, np.int64).reshape(-1)
        fields = np.exp(
            -np.square(
                self.node_xy[None]
                - self.node_xy[target, None]
            ).sum(axis=2)
            / (2.0 * self.landing_sigma**2)
        ).astype(np.float32)
        return self.solver.solve_target_fields(
            fields, int(horizon), int(current_node)
        )


def load_runtime(args, protocol):
    planner, executor, env, summary = r36.r29.load_runtime(
        args,
        protocol,
        planner_class=StochasticLandingPlanner,
        method_revision=METHOD_REVISION,
        planner_name=StochasticLandingPlanner.planner_name,
    )
    transitions = load_transitions(args, planner.graph)
    bridge_index, bridge_mass, recorded_index, recorded_mass, alive, report = transitions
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
    radius = float(report["landing_alias_radius_m"])
    planner.configure_stochastic_solver(
        solver, LandingAlias(planner.graph.nodes[:, :2], radius), report
    )
    return planner, executor, env, summary


def selected_command_landing_calibration(planner) -> dict:
    """Score the frozen model on commands selected by R39 itself.

    The last command of a successful episode is censored because the paired
    evaluator stops at first benchmark contact before the planner ingests that
    endpoint.  Nothing here changes a value or a selected command.
    """
    observations = len(planner.online_starts)
    if not observations:
        return {
            "observations": 0,
            "censored_last_success_command": True,
            "role": "post_selection_diagnostic_only",
        }
    states = np.asarray(planner.online_starts, np.float32)
    commands = np.asarray(planner.online_commands, np.float32)
    destinations = np.asarray(planner.online_destinations, np.float32)
    endpoints = np.asarray(planner.online_endpoints, np.float32)
    actual_alive = np.asarray(planner.online_endpoint_alive, bool)
    sigma = float(r36.r29.r48.SIGMA)
    member_arrival, member_near_actual = [], []
    member_dead, member_error = [], []
    for member in range(len(planner.consequence.members)):
        outcome = planner._model_member_outcomes(states, commands, member)
        endpoint_distance = np.linalg.norm(
            outcome.spatial_mean_xy - endpoints[:, None, :2], axis=2
        )
        destination_distance = np.linalg.norm(
            outcome.spatial_mean_xy - destinations[:, None], axis=2
        )
        live_total = outcome.live_mass.sum(axis=1)
        member_arrival.append((
            outcome.live_mass * (destination_distance <= sigma)
        ).sum(axis=1))
        member_near_actual.append((
            outcome.live_mass * (endpoint_distance <= sigma)
        ).sum(axis=1))
        member_dead.append(outcome.dead_mass)
        member_error.append(np.divide(
            (outcome.live_mass * endpoint_distance).sum(axis=1),
            live_total,
            out=np.zeros(observations, np.float32),
            where=live_total > 0.0,
        ))
    member_arrival = np.stack(member_arrival, axis=1)
    member_near_actual = np.stack(member_near_actual, axis=1)
    member_dead = np.stack(member_dead, axis=1)
    member_error = np.stack(member_error, axis=1)
    actual_arrival = (
        actual_alive
        & (np.linalg.norm(endpoints[:, :2] - destinations, axis=1) <= sigma)
    ).astype(np.float32)
    actual_dead = (~actual_alive).astype(np.float32)
    pessimistic_arrival = member_arrival.min(axis=1)
    mean_dead = member_dead.mean(axis=1)
    return {
        "observations": int(observations),
        "censored_last_success_command": True,
        "role": "post_selection_diagnostic_only",
        "component_quadrature": (
            "frozen_weighted_spatial_component_means_with_posture_live_mass"
        ),
        "observed_destination_arrival_rate": float(actual_arrival.mean()),
        "pessimistic_predicted_destination_arrival_mean": float(
            pessimistic_arrival.mean()
        ),
        "pessimistic_destination_arrival_brier": float(np.mean(np.square(
            pessimistic_arrival - actual_arrival
        ))),
        "predicted_live_mass_near_actual_endpoint_mean_by_member": (
            member_near_actual.mean(axis=0).astype(float).tolist()
        ),
        "live_conditional_endpoint_error_m_mean_by_member": (
            member_error.mean(axis=0).astype(float).tolist()
        ),
        "observed_inversion_rate": float(actual_dead.mean()),
        "predicted_inversion_rate_mean": float(mean_dead.mean()),
        "inversion_brier": float(np.mean(np.square(
            mean_dead - actual_dead
        ))),
    }


def audit(args) -> dict:
    protocol = load_protocol(args.protocol)
    panel = r37.load_panel(args, r37.load_protocol(args.r37_protocol))
    transitions = transition_paths(args.transitions)
    required = {
        "reference": REFERENCE,
        "protocol": args.protocol,
        "R37_panel": args.panel,
        "transition_metadata": transitions["metadata"],
    }
    checks = {
        "required_files_exist": all(path.is_file() for path in required.values()),
        "uses_exact_frozen_R37_panel": sha256(args.panel)
        == protocol["gate"]["panel_sha256"],
        "five_gate_tasks": len(panel["tasks"]) == 5,
        "native_task_rows_not_loaded": not protocol[
            "native_task_rows_loaded_by_r39"
        ],
        "hidden_panel_not_loaded": not protocol[
            "sealed_hidden_goal_panel_loaded_by_r39"
        ],
        "success_radius_evaluator_only": not protocol["execution"][
            "success_radius_read_by_planner"
        ],
        "same_backup_declared_for_all_target_routing": protocol[
            "same_backup_scope"
        ] == ["supplied_goal", "return", "hub_reachability"],
    }
    report = {
        "schema_version": 1,
        "method_revision": METHOD_REVISION,
        "claim_level": protocol["claim_level"],
        "declared_deviations": protocol["declared_deviations"],
        "oracle_inputs": protocol["oracle_inputs"],
        "checks": checks,
        "required_files": {name: str(path) for name, path in required.items()},
        "passed": all(checks.values()),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / "preflight.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        raise RuntimeError(f"R39 preflight failed: {checks}")
    return report


def evaluate_gate(args) -> dict:
    protocol = load_protocol(args.protocol)
    audit(args)
    panel = json.loads(args.panel.read_text())
    summary_path = args.output / "summary.json"
    if summary_path.is_file():
        saved = json.loads(summary_path.read_text())
        if saved.get("method_revision") != METHOD_REVISION:
            raise RuntimeError("saved R39 gate has another method revision")
        print(json.dumps(saved, indent=2, sort_keys=True))
        return saved
    planner, executor, env, _summary = load_runtime(args, protocol)
    geodesic = r37.r34.MazeVisibilityGeodesic(env.native)
    with np.load(args.validation_dataset, allow_pickle=False) as stored:
        observations = np.asarray(stored["observations"], np.float32)
    rows = []
    try:
        for task in panel["tasks"]:
            task_rows = []
            start = np.asarray(task["start_xy"], np.float32)
            goal = np.asarray(task["goal_xy"], np.float32)
            goal_observation = observations[
                int(task["goal_validation_index"])
            ]
            for episode in range(int(protocol["gate"]["episodes_per_task"])):
                seed = r37.reset_seed(
                    int(protocol["execution"]["evaluation_seed"]),
                    int(task["task_id"]),
                    episode,
                )
                routed, routed_initial = r37.evaluate_r36_episode(
                    protocol,
                    planner,
                    executor,
                    env,
                    geodesic,
                    start,
                    goal,
                    seed,
                )
                routed["controller"] = "R39_stochastic_landing_router"
                routed["selected_command_landing_calibration"] = (
                    selected_command_landing_calibration(planner)
                )
                direct, direct_initial = r37.evaluate_direct_episode(
                    protocol,
                    executor,
                    env,
                    geodesic,
                    start,
                    goal,
                    goal_observation,
                    seed,
                )
                if not np.array_equal(routed_initial, direct_initial):
                    raise RuntimeError("R39 paired resets produced different starts")
                task_rows.append({
                    "episode": episode,
                    "reset_seed": seed,
                    "R39": routed,
                    "direct_CRL": direct,
                })
            rows.append({**task, "episodes": task_rows})
            print(
                f"R39 task={int(task['task_id']) + 1}/5 "
                f"R39={np.mean([x['R39']['success'] for x in task_rows]):.3f} "
                f"direct={np.mean([x['direct_CRL']['success'] for x in task_rows]):.3f}",
                flush=True,
            )
    finally:
        env.close()
    pairs = [episode for task in rows for episode in task["episodes"]]
    routed_success = np.asarray([row["R39"]["success"] for row in pairs], bool)
    direct_success = np.asarray([row["direct_CRL"]["success"] for row in pairs], bool)
    routed_progress = np.asarray([
        row["R39"]["geodesic_progress_per_100_steps_m"] for row in pairs
    ], np.float64)
    direct_progress = np.asarray([
        row["direct_CRL"]["geodesic_progress_per_100_steps_m"] for row in pairs
    ], np.float64)
    start_scores = np.asarray([
        row["R39"]["commands"][0]["selected_score"]
        for row in pairs if row["R39"]["commands"]
    ], np.float64)
    score_outcomes = np.asarray([
        row["R39"]["success"]
        for row in pairs if row["R39"]["commands"]
    ], np.float64)
    calibration_rows = [
        {
            "task_id": int(task["task_id"]),
            "episode": int(episode["episode"]),
            "predicted_first_arrival_probability": float(
                episode["R39"]["commands"][0]["selected_score"]
            ),
            "observed_success": bool(episode["R39"]["success"]),
        }
        for task in rows
        for episode in task["episodes"]
        if episode["R39"]["commands"]
    ]
    start_value_brier = float(np.mean(np.square(
        start_scores - score_outcomes
    )))
    landing_rows = [
        row["R39"]["selected_command_landing_calibration"]
        for row in pairs
        if row["R39"]["selected_command_landing_calibration"]["observations"]
        > 0
    ]
    landing_observations = int(sum(
        row["observations"] for row in landing_rows
    ))

    def landing_weighted_mean(key):
        if not landing_observations:
            return None
        return float(sum(
            row["observations"] * float(row[key]) for row in landing_rows
        ) / landing_observations)

    landing_calibration = {
        "observations": landing_observations,
        "episodes_with_observations": len(landing_rows),
        "last_success_commands_censored": True,
        "role": "post_selection_diagnostic_only_not_a_gate_or_planner_input",
        "observed_destination_arrival_rate": landing_weighted_mean(
            "observed_destination_arrival_rate"
        ),
        "pessimistic_predicted_destination_arrival_mean": landing_weighted_mean(
            "pessimistic_predicted_destination_arrival_mean"
        ),
        "pessimistic_destination_arrival_brier": landing_weighted_mean(
            "pessimistic_destination_arrival_brier"
        ),
        "observed_inversion_rate": landing_weighted_mean(
            "observed_inversion_rate"
        ),
        "predicted_inversion_rate_mean": landing_weighted_mean(
            "predicted_inversion_rate_mean"
        ),
        "inversion_brier": landing_weighted_mean("inversion_brier"),
        "episode_rows": landing_rows,
    }
    checks = {
        "R39_matches_or_exceeds_direct_CRL_success": float(routed_success.mean())
        >= float(direct_success.mean()),
        "R39_meets_frozen_direct_CRL_gate_0p88": float(routed_success.mean())
        >= float(protocol["gate"]["direct_CRL_success_rate"]),
        "R39_progress_matches_or_exceeds_direct_CRL": float(routed_progress.mean())
        >= float(direct_progress.mean()),
        "values_are_bounded": bool(
            np.all((start_scores >= 0.0) & (start_scores <= 1.0 + 1e-6))
        ),
        "starting_value_calibration_reported": bool(
            len(calibration_rows) == len(pairs)
            and np.isfinite(start_value_brier)
        ),
    }
    payload = {
        "schema_version": 1,
        "method_revision": METHOD_REVISION,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256(args.protocol),
        "panel": str(args.panel.resolve()),
        "panel_sha256": sha256(args.panel),
        "tasks": len(rows),
        "episodes_per_task": int(protocol["gate"]["episodes_per_task"]),
        "R39_success_rate": float(routed_success.mean()),
        "direct_CRL_success_rate": float(direct_success.mean()),
        "R39_progress_per_100_steps_m": float(routed_progress.mean()),
        "direct_CRL_progress_per_100_steps_m": float(direct_progress.mean()),
        "start_selected_score_mean": float(start_scores.mean()),
        "start_value_observed_success_rate": float(score_outcomes.mean()),
        "start_value_brier_score": start_value_brier,
        "start_value_calibration_rows": calibration_rows,
        "selected_command_landing_distribution_calibration": (
            landing_calibration
        ),
        "start_selected_score_mean_success": float(
            start_scores[score_outcomes > 0.5].mean()
        ) if np.any(score_outcomes > 0.5) else None,
        "start_selected_score_mean_failure": float(
            start_scores[score_outcomes <= 0.5].mean()
        ) if np.any(score_outcomes <= 0.5) else None,
        "paired_outcomes": {
            "both_success": int(np.sum(routed_success & direct_success)),
            "R39_only": int(np.sum(routed_success & ~direct_success)),
            "direct_only": int(np.sum(~routed_success & direct_success)),
            "both_fail": int(np.sum(~routed_success & ~direct_success)),
        },
        "checks": checks,
        "passed": all(checks.values()),
        "task_reward_used": False,
        "native_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "rows": rows,
    }
    atomic_json(summary_path, payload)
    print(json.dumps({
        key: payload[key] for key in (
            "R39_success_rate",
            "direct_CRL_success_rate",
            "R39_progress_per_100_steps_m",
            "direct_CRL_progress_per_100_steps_m",
            "start_selected_score_mean",
            "start_value_observed_success_rate",
            "start_value_brier_score",
            "paired_outcomes",
            "checks",
            "passed",
        )
    }, indent=2, sort_keys=True))
    return payload


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser()
    value.add_argument(
        "command", choices=("prepare-transitions", "audit", "evaluate-gate")
    )
    value.add_argument("--protocol", type=Path, default=PROTOCOL)
    value.add_argument("--r37-protocol", type=Path, default=r37.PROTOCOL)
    value.add_argument("--preparation", type=Path, required=True)
    value.add_argument("--preparation-protocol", type=Path, required=True)
    value.add_argument("--preparation-seed", type=int, default=0)
    value.add_argument("--executor-freeze", type=Path, required=True)
    value.add_argument("--train-dataset", type=Path, required=True)
    value.add_argument("--validation-dataset", type=Path, required=True)
    value.add_argument("--panel", type=Path, required=True)
    value.add_argument("--transitions", type=Path, required=True)
    value.add_argument("--output", type=Path, required=True)
    value.add_argument("--device", default="cuda")
    return value


def main() -> None:
    args = parser().parse_args()
    if args.command == "prepare-transitions":
        prepare_transitions(args)
    elif args.command == "audit":
        audit(args)
    else:
        evaluate_gate(args)


if __name__ == "__main__":
    main()
