"""R65: decompose R55 waypoint continuation into local and recursive bridge error.

R59 showed that deleting model bridges reverses seven of eight selected versus
target comparisons.  R64 showed that correcting dead-risk scale reverses none.
R65 keeps the exact R60 maximizing-action lineage fixed and asks a narrower
question with independent seed-1 endpoints: does correcting the next bridge
landing suffice, or does the error have to compound through later Bellman
layers?  This is an offline policy-value diagnostic, not a planner revision.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    r55_bridge_lineage_r60 as r60,
)


ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = Path(__file__).with_name(
    "R55_BRIDGE_VALUE_DECOMPOSITION_PROTOCOL_R65.json"
)
REVISION = "tfsn_ogbench_antmaze_large_r55_bridge_value_decomposition_r65"
PRIMARY_KEYS = {
    (7, 2), (12, 1), (14, 2), (15, 0),
    (20, 2), (22, 3), (30, 2), (33, 3),
}


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def atomic_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def load_protocol(path: Path = PROTOCOL) -> tuple[dict, dict[str, Path]]:
    protocol = json.loads(path.read_text())
    expected = {
        "protocol_id": REVISION,
        "schema_version": 1,
        "model_parameters_changed": False,
        "planner_choices_changed": False,
        "training_performed": False,
        "rollouts_performed": False,
        "native_task_rows_loaded": False,
        "native_task_coordinates_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
    }
    for key, value in expected.items():
        if protocol.get(key) != value:
            raise RuntimeError(f"R65 protocol has another {key}")
    if protocol.get("acceptance_gate", "missing") is not None:
        raise RuntimeError("R65 must remain a no-performance-gate diagnostic")
    pinned = {}
    for key, record in protocol["pinned_inputs"].items():
        target = resolve(record["path"])
        if not target.exists() or sha256(target) != record["sha256"]:
            raise RuntimeError(f"R65 pinned input changed: {key}")
        pinned[key] = target
    return protocol, pinned


def stable_kernel_posterior_batch(
    source_xy: np.ndarray,
    command_xy: np.ndarray,
    evidence_start_xy: np.ndarray,
    evidence_command_xy: np.ndarray,
    evidence_outcome: np.ndarray,
    model_member_q: np.ndarray,
    sigma: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """R60's no-cutoff kernel and prior-one posterior in a context batch."""
    source = np.asarray(source_xy, np.float64).reshape(-1, 2)
    command = np.asarray(command_xy, np.float64).reshape(-1, 2)
    start = np.asarray(evidence_start_xy, np.float64).reshape(-1, 2)
    executed = np.asarray(evidence_command_xy, np.float64).reshape(-1, 2)
    outcome = np.asarray(evidence_outcome, np.float64).reshape(-1)
    prior = np.asarray(model_member_q, np.float64)
    if len(source) != len(command) or prior.shape[0] != len(source):
        raise ValueError("R65 context arrays do not align")
    if not (len(start) == len(executed) == len(outcome)) or len(start) == 0:
        raise ValueError("R65 evidence arrays do not align")
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise ValueError("R65 sigma must be positive and finite")
    squared = np.square(
        (source[:, None] - start[None]) / float(sigma)
    ).sum(axis=2)
    squared += np.square(
        (command[:, None] - executed[None]) / float(sigma)
    ).sum(axis=2)
    log_weight = -0.5 * squared
    maximum = log_weight.max(axis=1)
    scaled = np.exp(log_weight - maximum[:, None])
    scaled_sum = scaled.sum(axis=1)
    support = np.exp(maximum) * scaled_sum
    empirical = (scaled @ outcome) / scaled_sum
    posterior = (
        prior + support[:, None] * empirical[:, None]
    ) / (1.0 + support[:, None])
    return (
        posterior.min(axis=1), empirical, support
    )


def recorded_action_q(
    edge: int,
    previous: np.ndarray,
    contact: np.ndarray,
    graph,
    recorded_index: np.ndarray,
    recorded_mass: np.ndarray,
    recorded_alive: np.ndarray,
) -> float:
    endpoint = int(graph.endpoint_index[int(edge)])
    endpoint_value = float(contact[endpoint]) + (
        1.0 - float(contact[endpoint])
    ) * float(previous[endpoint])
    empirical = float(recorded_alive[int(edge)]) * endpoint_value
    index = recorded_index[:, int(edge)]
    field = contact[index] + (1.0 - contact[index]) * previous[index]
    model = (recorded_mass[:, int(edge)] * field).sum(axis=1)
    reliability = float(graph.edge_reliability[int(edge)])
    return float(np.min(
        reliability * empirical + (1.0 - reliability) * model
    ))


def candidate_score(
    case: int,
    candidate_slot: int,
    local_candidate_index: int,
    global_candidate_index: int,
    node_values: dict[int, float],
    artifact: dict[str, np.ndarray],
    report_row: dict,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Rescore one saved R59 selected/target candidate with a sparse table."""
    live = artifact["component_live_mass"][case, candidate_slot]
    contact = artifact["component_contact_field"][case, candidate_slot]
    nodes = artifact["component_alias_node"][case, candidate_slot]
    original = artifact["component_continuation_value"][
        case, candidate_slot, ..., 0
    ]
    corrected = original.copy()
    represented = np.zeros_like(corrected, bool)
    for member in range(corrected.shape[0]):
        for component in range(corrected.shape[1]):
            node = int(nodes[member, component])
            if node in node_values:
                corrected[member, component] = node_values[node]
                represented[member, component] = True
    weight = live * (1.0 - contact)
    prior = (weight * corrected).sum(axis=1)
    denominator = np.ones(len(prior), np.float64)
    numerator = prior.astype(np.float64)
    source = report_row["first_flip"]["continuation_source"]
    for evidence in source["online_evidence"]:
        similarity = float(
            evidence["similarity_by_candidate"][local_candidate_index]
        )
        denominator += similarity
        node = int(evidence["aliased_node"])
        value = node_values.get(
            node, float(evidence["continuation_value"]["full_graph"])
        )
        observed = float(
            evidence["represented"] and evidence["alive"]
        ) * (1.0 - float(evidence["contact_field"])) * float(value)
        numerator += similarity * observed
    continuation = numerator / denominator
    immediate = artifact["candidate_corrected_immediate"][
        global_candidate_index
    ].astype(np.float64)
    member_q = immediate + continuation
    total_weight = weight.sum(axis=1)
    covered_weight = (weight * represented).sum(axis=1)
    coverage = np.divide(
        covered_weight,
        total_weight,
        out=np.zeros_like(covered_weight, dtype=np.float64),
        where=total_weight > 0.0,
    )
    return float(member_q.min()), member_q, coverage


def diagnostic_reading(local: int, recursive: int) -> str:
    if local >= 7:
        return "first_continuation_action_landing_error_is_sufficient"
    if recursive >= 7:
        return "bridge_landing_error_is_sufficient_only_after_recursive_compounding"
    if recursive > 0:
        return "bridge_landing_error_contributes_but_is_not_sufficient"
    return "bridge_landing_correction_does_not_explain_waypoint_preference"


def distribution(values: list[float] | np.ndarray) -> dict:
    row = np.asarray(values, np.float64).reshape(-1)
    if not len(row):
        return {"count": 0}
    return {
        "count": int(len(row)),
        "minimum": float(row.min()),
        "q10": float(np.quantile(row, 0.1)),
        "q50": float(np.quantile(row, 0.5)),
        "q90": float(np.quantile(row, 0.9)),
        "maximum": float(row.max()),
        "mean": float(row.mean()),
    }


def preflight(args: argparse.Namespace) -> dict:
    protocol, pinned = load_protocol(args.protocol)
    r59_report = json.loads(pinned["R59_report"].read_text())
    r60_report = json.loads(pinned["R60_report"].read_text())
    with np.load(pinned["R59_artifact"], allow_pickle=False) as stored:
        r59_cases = len(stored["task_id"])
    with np.load(pinned["R60_artifact"], allow_pickle=False) as stored:
        r60_cases = len(stored["case_task_id"])
        phases = stored["external_phase_names"].tolist()
    checks = {
        "all_pins_match": True,
        "R59_and_R60_passed": bool(
            r59_report.get("passed") and r60_report.get("passed")
        ),
        "same_nine_cases": r59_cases == r60_cases == 9,
        "pooled_external_phase_is_saved": "pooled" in phases,
        "reference_is_seven_of_eight": protocol[
            "reference_reversal_count"
        ] == {"R59_recorded_only_primary_reversals": 7, "primary_roots": 8},
        "no_acceptance_gate": protocol["acceptance_gate"] is None,
        "no_rollout_training_or_planner_change": not any((
            protocol["rollouts_performed"], protocol["training_performed"],
            protocol["planner_choices_changed"],
            protocol["model_parameters_changed"],
        )),
        "native_and_sealed_rows_absent": not any((
            protocol["native_task_rows_loaded"],
            protocol["native_task_coordinates_loaded"],
            protocol["sealed_hidden_goal_panel_loaded"],
        )),
        "task_reward_absent": not protocol["task_reward_used"],
    }
    payload = {
        "schema_version": 1,
        "audit_revision": REVISION,
        "claim_level": protocol["claim_level"],
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256(args.protocol),
        "checks": checks,
        "passed": all(checks.values()),
        "native_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / protocol["outputs"]["preflight"], payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["passed"]:
        raise RuntimeError(f"R65 preflight failed: {checks}")
    return payload


def run(args: argparse.Namespace) -> dict:
    preflight_report = preflight(args)
    protocol, pinned = load_protocol(args.protocol)
    r59_report = json.loads(pinned["R59_report"].read_text())
    r60_protocol, r60_pinned = r60.load_contract(pinned["R60_protocol"])
    evidence = r60.load_external_evidence(r60_pinned)
    with np.load(pinned["R59_artifact"], allow_pickle=False) as stored:
        r59_artifact = {key: stored[key] for key in stored.files}
    with np.load(pinned["R60_artifact"], allow_pickle=False) as stored:
        lineage = {key: stored[key] for key in stored.files}
    pooled = int(np.flatnonzero(
        lineage["external_phase_names"] == "pooled"
    )[0])

    from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
        posture_density_router_r54 as r54,
    )
    from projects.tfsn_consequence_value_iteration.shared.stochastic_landing_backup import (
        LandingAlias,
        TorchStochasticFirstArrival,
        quaternion_uprightness,
    )

    runtime_args = SimpleNamespace(
        preparation=args.preparation,
        preparation_protocol=args.preparation_protocol,
        preparation_seed=0,
        device="cpu",
    )
    _runtime, graph, _targets, unused_model, summary = r54.runtime_artifacts(
        runtime_args
    )
    del unused_model
    (
        bridge_index, bridge_mass, recorded_index, recorded_mass,
        recorded_alive, transition_report,
    ) = r54.load_transitions(args.preparation, graph)
    solver = TorchStochasticFirstArrival(
        bridge_index, bridge_mass, recorded_index, recorded_mass,
        graph.source_index, graph.endpoint_index, recorded_alive,
        graph.edge_reliability, args.device,
    )
    alias = LandingAlias(
        graph.nodes[:, :2], float(transition_report["landing_alias_radius_m"])
    )
    r60.prepare_external_outcomes(evidence, alias, quaternion_uprightness)
    external = evidence["pooled"]
    sigma = float(summary["landing_sigma_m"])
    import torch

    torch_device = solver.device
    external_start_t = torch.as_tensor(
        external["starts"][:, :2], dtype=torch.float64, device=torch_device
    )
    external_command_t = torch.as_tensor(
        external["commands"], dtype=torch.float64, device=torch_device
    )
    node_xy_t = torch.as_tensor(
        graph.nodes[:, :2], dtype=torch.float64, device=torch_device
    )

    action_groups: dict[tuple[int, int, int], list[int]] = {}
    for action in range(len(lineage["action_case"])):
        key = (
            int(lineage["action_case"][action]),
            int(lineage["action_layer"][action]),
            int(lineage["action_source_node"][action]),
        )
        action_groups.setdefault(key, []).append(action)
    context_index = {}
    for context in range(len(lineage["context_case"])):
        key = (
            int(lineage["context_case"][context]),
            int(lineage["context_layer"][context]),
            int(lineage["context_source_node"][context]),
            r60.command_key(lineage["context_command_xy"][context]),
        )
        context_index[key] = context

    rows = []
    support_errors = []
    original_score_errors = []
    all_recursive_values: list[dict[int, float]] = []
    all_local_values: list[dict[int, float]] = []
    for case, report_row in enumerate(r59_report["rows"]):
        first_flip = report_row["first_flip"]
        remaining = int(first_flip["remaining_horizon_commands"])
        root_layer = remaining - 1
        horizon = int(first_flip["command_index"]) + remaining
        goal = np.asarray(
            first_flip["continuation_source"]["target"]["command_xy"],
            np.float32,
        )
        contact = r60.node_field(graph.nodes[:, :2], goal, sigma)
        original_values = solver.solve(contact, horizon)

        # A local correction changes only the first continuation action at the
        # selected candidate's root nodes.  R60 already saved those posteriors.
        local_values: dict[int, float] = {}
        for (c, layer, node), actions in action_groups.items():
            if c != case or layer != root_layer:
                continue
            values = []
            for action in actions:
                kind = str(lineage["action_kind"][action])
                if kind == "bridge":
                    key = (
                        case, layer, node,
                        r60.command_key(lineage["action_command_xy"][action]),
                    )
                    context = context_index[key]
                    values.append(float(
                        lineage["external_posterior_pessimistic_Q"][
                            context, pooled
                        ]
                    ))
                else:
                    values.append(float(lineage["action_Q"][action]))
            local_values[node] = max(values)

        # Recursively revalue the frozen original maximizer lineage.  Nodes
        # outside the exact R60 limiting-member lineage retain original value.
        recursive_layers: dict[int, dict[int, float]] = {0: {}}
        for layer in range(1, root_layer + 1):
            previous = original_values[layer - 1].copy()
            for node, value in recursive_layers[layer - 1].items():
                previous[int(node)] = np.float32(value)
            state_actions = {
                node: actions for (c, local_layer, node), actions
                in action_groups.items()
                if c == case and local_layer == layer
            }
            bridge_actions = [
                action for actions in state_actions.values()
                for action in actions
                if str(lineage["action_kind"][action]) == "bridge"
            ]
            bridge_q: dict[int, float] = {}
            represented_alive = (
                external["endpoint_valid"] & external["endpoint_alive"]
            )
            endpoint = external["endpoint_node"]
            outcome = np.zeros(len(endpoint), np.float32)
            carried = contact[endpoint] + (
                1.0 - contact[endpoint]
            ) * previous[endpoint]
            outcome[represented_alive] = carried[represented_alive]
            outcome_t = torch.as_tensor(
                outcome, dtype=torch.float64, device=torch_device
            )
            previous_t = torch.as_tensor(
                previous, dtype=torch.float32, device=torch_device
            )
            contact_t = torch.as_tensor(
                contact, dtype=torch.float32, device=torch_device
            )
            for begin in range(0, len(bridge_actions), args.kernel_batch):
                chosen = np.asarray(
                    bridge_actions[begin:begin + args.kernel_batch], np.int64
                )
                nodes = lineage["action_source_node"][chosen].astype(np.int64)
                columns = lineage["action_index"][chosen].astype(np.int64)
                nodes_t = torch.as_tensor(
                    nodes, dtype=torch.long, device=torch_device
                )
                columns_t = torch.as_tensor(
                    columns, dtype=torch.long, device=torch_device
                )
                index_t = solver.bridge_index[:, nodes_t, columns_t, :]
                field_t = contact_t[index_t] + (
                    1.0 - contact_t[index_t]
                ) * previous_t[index_t]
                member_q_t = (
                    solver.bridge_mass[:, nodes_t, columns_t, :] * field_t
                ).sum(dim=-1).T.to(torch.float64)
                source_t = node_xy_t[nodes_t]
                command_t = torch.as_tensor(
                    lineage["action_command_xy"][chosen],
                    dtype=torch.float64,
                    device=torch_device,
                )
                squared_t = torch.square(
                    (source_t[:, None] - external_start_t[None]) / sigma
                ).sum(dim=2)
                squared_t += torch.square(
                    (command_t[:, None] - external_command_t[None]) / sigma
                ).sum(dim=2)
                log_weight_t = -0.5 * squared_t
                maximum_t = log_weight_t.amax(dim=1)
                scaled_t = torch.exp(log_weight_t - maximum_t[:, None])
                scaled_sum_t = scaled_t.sum(dim=1)
                support_t = torch.exp(maximum_t) * scaled_sum_t
                empirical_t = (scaled_t @ outcome_t) / scaled_sum_t
                posterior_t = (
                    member_q_t
                    + support_t[:, None] * empirical_t[:, None]
                ) / (1.0 + support_t[:, None])
                posterior = posterior_t.amin(dim=1).detach().cpu().numpy()
                support = support_t.detach().cpu().numpy()
                for offset, action in enumerate(chosen):
                    key = (
                        case, layer, int(nodes[offset]),
                        r60.command_key(lineage["action_command_xy"][action]),
                    )
                    context = context_index[key]
                    saved_support = float(
                        lineage["external_support"][context, pooled]
                    )
                    support_errors.append(abs(
                        float(support[offset]) - saved_support
                    ) / max(1.0, saved_support))
                    bridge_q[int(action)] = float(posterior[offset])
            corrected = {}
            for node, actions in state_actions.items():
                values = []
                for action in actions:
                    if str(lineage["action_kind"][action]) == "bridge":
                        values.append(bridge_q[int(action)])
                    else:
                        values.append(recorded_action_q(
                            int(lineage["action_index"][action]), previous,
                            contact, graph, recorded_index, recorded_mass,
                            recorded_alive,
                        ))
                corrected[int(node)] = max(values)
            recursive_layers[layer] = corrected
            print(
                f"R65 case={case + 1}/9 layer={layer}/{root_layer} "
                f"states={len(corrected)} bridges={len(bridge_actions)}",
                flush=True,
            )
        recursive_values = recursive_layers[root_layer]
        all_local_values.append(local_values)
        all_recursive_values.append(recursive_values)

        begin = int(r59_artifact["candidate_offsets"][case])
        stop = int(r59_artifact["candidate_offsets"][case + 1])
        selected_local = int(np.flatnonzero(
            r59_artifact["candidate_selected"][begin:stop]
        )[0])
        target_local = int(np.flatnonzero(
            r59_artifact["candidate_exact_target"][begin:stop]
        )[0])
        selected_global = begin + selected_local
        target_global = begin + target_local
        original_selected = float(np.min(
            r59_artifact["candidate_corrected_Q"][selected_global, 0]
        ))
        original_target = float(np.min(
            r59_artifact["candidate_corrected_Q"][target_global, 0]
        ))
        expected_gap = float(
            first_flip["continuation_source"]["table_choices"][
                "full_graph"
            ]["selected_minus_target_gap"]
        )
        original_score_errors.append(abs(
            (original_selected - original_target) - expected_gap
        ))
        local_selected, local_member, local_coverage = candidate_score(
            case, 0, selected_local, selected_global, local_values,
            r59_artifact, report_row,
        )
        recursive_selected, recursive_member, recursive_coverage = (
            candidate_score(
                case, 0, selected_local, selected_global, recursive_values,
                r59_artifact, report_row,
            )
        )
        local_target_shared, _, local_target_coverage = candidate_score(
            case, 1, target_local, target_global, local_values,
            r59_artifact, report_row,
        )
        recursive_target_shared, _, recursive_target_coverage = candidate_score(
            case, 1, target_local, target_global, recursive_values,
            r59_artifact, report_row,
        )
        key = (int(report_row["task_id"]), int(report_row["episode"]))
        rows.append({
            "case": int(case),
            "task_id": key[0],
            "episode": key[1],
            "primary_continuation_dominant": key in PRIMARY_KEYS,
            "remaining_horizon_commands": remaining,
            "root_continuation_layer": root_layer,
            "original_selected_score": original_selected,
            "original_target_score": original_target,
            "original_selected_minus_target_gap": (
                original_selected - original_target
            ),
            "local_selected_score": local_selected,
            "local_selected_minus_fixed_target_gap": (
                local_selected - original_target
            ),
            "local_pairwise_reversal": local_selected <= original_target,
            "recursive_selected_score": recursive_selected,
            "recursive_selected_minus_fixed_target_gap": (
                recursive_selected - original_target
            ),
            "recursive_pairwise_reversal": (
                recursive_selected <= original_target
            ),
            "local_shared_target_score": local_target_shared,
            "local_shared_selected_minus_target_gap": (
                local_selected - local_target_shared
            ),
            "recursive_shared_target_score": recursive_target_shared,
            "recursive_shared_selected_minus_target_gap": (
                recursive_selected - recursive_target_shared
            ),
            "local_selected_member_Q": local_member.astype(float).tolist(),
            "recursive_selected_member_Q": recursive_member.astype(float).tolist(),
            "local_selected_continuation_mass_coverage_by_member": (
                local_coverage.astype(float).tolist()
            ),
            "recursive_selected_continuation_mass_coverage_by_member": (
                recursive_coverage.astype(float).tolist()
            ),
            "local_target_continuation_mass_coverage_by_member": (
                local_target_coverage.astype(float).tolist()
            ),
            "recursive_target_continuation_mass_coverage_by_member": (
                recursive_target_coverage.astype(float).tolist()
            ),
        })

    primary = [row for row in rows if row["primary_continuation_dominant"]]
    local_reversals = int(sum(
        row["local_pairwise_reversal"] for row in primary
    ))
    recursive_reversals = int(sum(
        row["recursive_pairwise_reversal"] for row in primary
    ))

    context_primary = np.isin(
        lineage["context_case"],
        [row["case"] for row in rows if row["primary_continuation_dominant"]],
    )
    model_q = lineage["context_member_Q"].min(axis=1)
    posterior_q = lineage["external_posterior_pessimistic_Q"][:, pooled]
    depth = {}
    for layer in sorted(np.unique(lineage["context_layer"][context_primary])):
        mask = context_primary & (lineage["context_layer"] == layer)
        gap = model_q[mask] - posterior_q[mask]
        depth[str(int(layer))] = {
            "bridge_contexts": int(mask.sum()),
            "model_minus_external_posterior_Q": distribution(gap),
            "model_more_optimistic_fraction": float(np.mean(gap > 0.0)),
        }

    checks = {
        "preflight_passed": preflight_report["passed"],
        "nine_cases_and_eight_primary_roots": (
            len(rows) == 9 and len(primary) == 8
        ),
        "original_R59_pairwise_scores_recovered": max(
            original_score_errors, default=0.0
        ) <= 2e-6,
        "R60_kernel_support_recovered": max(
            support_errors, default=0.0
        ) <= 1e-8,
        "all_scores_are_finite": all(np.isfinite([
            row["local_selected_score"], row["recursive_selected_score"],
            row["original_target_score"],
            row["local_shared_target_score"],
            row["recursive_shared_target_score"],
        ]).all() for row in rows),
        "all_scores_are_probabilities": all(
            0.0 <= value <= 1.0 for row in rows for value in (
                row["local_selected_score"],
                row["recursive_selected_score"],
                row["original_target_score"],
                row["local_shared_target_score"],
                row["recursive_shared_target_score"],
            )
        ),
        "recursive_counterfactual_does_not_claim_reoptimization": (
            "original maximizing-action lineage" in " ".join(
                protocol["interpretation_limits"]
            )
        ),
        "no_performance_gate": protocol["acceptance_gate"] is None,
        "no_rollout_training_model_or_planner_change": True,
        "native_and_sealed_rows_absent": True,
        "task_reward_absent": True,
    }
    artifact_path = args.output / protocol["outputs"]["artifact"]
    atomic_npz(
        artifact_path,
        task_id=np.asarray([row["task_id"] for row in rows], np.int16),
        episode=np.asarray([row["episode"] for row in rows], np.int16),
        primary=np.asarray([
            row["primary_continuation_dominant"] for row in rows
        ], bool),
        original_gap=np.asarray([
            row["original_selected_minus_target_gap"] for row in rows
        ], np.float32),
        local_gap=np.asarray([
            row["local_selected_minus_fixed_target_gap"] for row in rows
        ], np.float32),
        recursive_gap=np.asarray([
            row["recursive_selected_minus_fixed_target_gap"] for row in rows
        ], np.float32),
        local_reversal=np.asarray([
            row["local_pairwise_reversal"] for row in rows
        ], bool),
        recursive_reversal=np.asarray([
            row["recursive_pairwise_reversal"] for row in rows
        ], bool),
    )
    report = {
        "schema_version": 1,
        "audit_revision": REVISION,
        "claim_level": protocol["claim_level"],
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256(args.protocol),
        "preflight": str((
            args.output / protocol["outputs"]["preflight"]
        ).resolve()),
        "preflight_sha256": sha256(
            args.output / protocol["outputs"]["preflight"]
        ),
        "external_evidence": {
            "preparation_seed": 1,
            "phase": "pooled",
            "rows": int(len(external["commands"])),
            "sigma_m": sigma,
            "kernel": r60_protocol["external_evidence"][
                "calibration_kernel"
            ],
            "model_prior_weight": 1.0,
            "support_cutoff": None,
            "maximum_relative_support_recovery_error": float(max(
                support_errors, default=0.0
            )),
        },
        "rows": rows,
        "primary_summary": {
            "roots": len(primary),
            "R59_recorded_only_reference_reversals": 7,
            "local_one_step_pairwise_reversals": local_reversals,
            "recursive_lineage_pairwise_reversals": recursive_reversals,
            "diagnostic_reading": diagnostic_reading(
                local_reversals, recursive_reversals
            ),
            "local_gap_change": distribution([
                row["local_selected_minus_fixed_target_gap"]
                - row["original_selected_minus_target_gap"]
                for row in primary
            ]),
            "recursive_gap_change": distribution([
                row["recursive_selected_minus_fixed_target_gap"]
                - row["original_selected_minus_target_gap"]
                for row in primary
            ]),
        },
        "bridge_posterior_gap_by_remaining_layer": depth,
        "interpretation_limits": protocol["interpretation_limits"],
        "artifact": str(artifact_path.resolve()),
        "artifact_sha256": sha256(artifact_path),
        "checks": checks,
        "passed": all(checks.values()),
        "acceptance_gate": None,
        "model_parameters_changed": False,
        "planner_choices_changed": False,
        "training_performed": False,
        "rollouts_performed": False,
        "native_task_rows_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
    }
    atomic_json(args.output / protocol["outputs"]["report"], report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        raise RuntimeError(f"R65 diagnostic failed: {checks}")
    return report


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("phase", choices=("preflight", "run"))
    value.add_argument("--protocol", type=Path, default=PROTOCOL)
    value.add_argument("--preparation", type=Path, required=True)
    value.add_argument("--preparation-protocol", type=Path, required=True)
    value.add_argument("--output", type=Path, required=True)
    value.add_argument("--device", default="cuda")
    value.add_argument("--kernel-batch", type=int, default=128)
    return value


def main() -> None:
    args = parser().parse_args()
    if args.kernel_batch <= 0:
        raise ValueError("R65 kernel batch must be positive")
    if args.phase == "preflight":
        preflight(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
