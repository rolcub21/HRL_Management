"""R68: correct every bridge with independent endpoints and reoptimize.

R65 corrected only the exact bridge lineage selected by the original R55
value table.  That cannot distinguish a local error from a population of
other optimistic actions waiting behind the original maximizer.  R68 applies
the same seed-1, no-cutoff, prior-one endpoint posterior to all 128 model
bridges at every roadmap node and repeats the first-arrival Bellman maximum at
every layer.  It is deliberately an expensive offline diagnostic; none of its
external outcomes are available to the deployed planner.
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
from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large import (
    r55_bridge_value_decomposition_r65 as r65,
)


ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = Path(__file__).with_name(
    "R55_ALL_BRIDGE_RESELECTION_PROTOCOL_R68.json"
)
REVISION = "tfsn_ogbench_antmaze_large_r55_all_bridge_reselection_r68"
PRIMARY_KEYS = {
    (7, 2), (12, 1), (14, 2), (15, 0),
    (20, 2), (22, 3), (30, 2), (33, 3),
}


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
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


def distribution(values) -> dict:
    row = np.asarray(values, np.float64).reshape(-1)
    row = row[np.isfinite(row)]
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


def load_protocol(path: Path = PROTOCOL) -> tuple[dict, dict[str, Path]]:
    protocol = json.loads(Path(path).read_text())
    expected = {
        "protocol_id": REVISION,
        "schema_version": 1,
        "method_revision_under_diagnosis": (
            "tfsn_ogbench_antmaze_large_target_candidate_router_r55"
        ),
        "preparation_revision_under_diagnosis": (
            "tfsn_ogbench_antmaze_large_r40_routing_aligned_preparation_r47"
        ),
        "acceptance_gate": None,
        "model_parameters_changed": False,
        "planner_choices_changed": False,
        "training_performed": False,
        "rollouts_performed": False,
        "native_task_rows_loaded": False,
        "native_task_coordinates_loaded": False,
        "sealed_hidden_goal_panel_loaded": False,
        "task_reward_used": False,
        "task_gradient_updates": 0,
    }
    for key, value in expected.items():
        if protocol.get(key) != value:
            raise RuntimeError(f"R68 protocol has another {key}")
    correction = protocol["all_action_correction"]
    if not (
        correction["support_cutoff"] is None
        and correction["top_k_cutoff"] is None
        and correction["model_prior_weight"] == 1.0
        and correction["scope"].startswith("all_128_model_bridge_actions")
    ):
        raise RuntimeError("R68 all-action correction changed")
    if sha256(resolve(protocol["method_reference"])) != protocol[
        "method_reference_sha256"
    ]:
        raise RuntimeError("R68 method reference changed")
    pinned = {}
    for key, record in protocol["pinned_inputs"].items():
        target = resolve(record["path"])
        if not target.is_file() or sha256(target) != record["sha256"]:
            raise RuntimeError(f"R68 pinned input changed: {key}")
        pinned[key] = target
    return protocol, pinned


def kernel_prior_one(
    action_features,
    evidence_features,
    evidence_outcomes,
    member_prior,
):
    """Exact no-cutoff R60 kernel posterior for one action batch.

    Features are already divided by sigma.  The direct expression is
    equivalent to R60's stabilized form; if all weights underflow to zero,
    the prior is retained exactly.
    """
    import torch

    action_norm = torch.square(action_features).sum(dim=1, keepdim=True)
    evidence_norm = torch.square(evidence_features).sum(dim=1)[None]
    squared = torch.clamp(
        action_norm + evidence_norm
        - 2.0 * (action_features @ evidence_features.T),
        min=0.0,
    )
    weight = torch.exp(-0.5 * squared)
    support = weight.sum(dim=1)
    numerator = weight @ evidence_outcomes
    # prior: [case, member, action], numerator: [action, case]
    posterior = (
        member_prior + numerator.T[:, None, :]
    ) / (1.0 + support[None, None, :])
    return posterior, support


def _recorded_member_q(solver, contact, previous):
    """Frozen R40 recorded-edge values for a case batch."""
    import torch

    rows = []
    for case in range(contact.shape[0]):
        empirical = solver._endpoint_value(
            contact[case], previous[case], solver.recorded_endpoint
        ) * solver.recorded_endpoint_alive
        members = []
        for member in range(int(solver.members)):
            endpoint = solver._endpoint_value(
                contact[case], previous[case], solver.recorded_index[member]
            )
            model = (solver.recorded_mass[member] * endpoint).sum(dim=-1)
            members.append(
                solver.recorded_reliability * empirical
                + (1.0 - solver.recorded_reliability) * model
            )
        rows.append(torch.stack(members).amin(dim=0))
    return torch.stack(rows)


def _scatter_recorded_max(solver, edge_q):
    import torch

    result = torch.zeros(
        (edge_q.shape[0], int(solver.node_count)),
        dtype=torch.float32,
        device=solver.device,
    )
    for case in range(edge_q.shape[0]):
        result[case].scatter_reduce_(
            0, solver.recorded_source, edge_q[case],
            reduce="amax", include_self=True,
        )
    return result


def solve_all_action_posterior(
    solver,
    graph,
    bridge_targets: np.ndarray,
    node_fields: np.ndarray,
    horizons: np.ndarray,
    evidence: dict[str, np.ndarray],
    sigma: float,
    node_batch: int,
    checkpoint_dir: Path | None = None,
    checkpoint_token: str | None = None,
):
    """Exact all-bridge posterior Bellman solve for all nine R59 goals."""
    import torch

    contacts = torch.as_tensor(
        np.asarray(node_fields, np.float32),
        dtype=torch.float32,
        device=solver.device,
    )
    cases, nodes = contacts.shape
    if nodes != int(solver.node_count):
        raise ValueError("R68 node fields have another shape")
    maximum_horizon = int(np.max(horizons))
    corrected = torch.zeros(
        (cases, maximum_horizon + 1, nodes),
        dtype=torch.float32,
        device=solver.device,
    )
    original = np.stack([
        solver.solve(np.asarray(node_fields[case], np.float32), maximum_horizon)
        for case in range(cases)
    ])
    original_t = torch.as_tensor(
        original, dtype=torch.float32, device=solver.device
    )

    policy_kind = np.full(
        (cases, maximum_horizon + 1, nodes), -3, np.int8
    )
    original_policy_kind = np.full_like(policy_kind, -3)
    policy_bridge_column = np.full(
        (cases, maximum_horizon + 1, nodes), -1, np.int16
    )
    original_bridge_column = np.full_like(policy_bridge_column, -1)
    policy_external_support = np.full(
        (cases, maximum_horizon + 1, nodes), np.nan, np.float32
    )

    external_features = np.concatenate((
        np.asarray(evidence["starts"][:, :2], np.float64),
        np.asarray(evidence["commands"], np.float64),
    ), axis=1) / float(sigma)
    external_features_t = torch.as_tensor(
        external_features, dtype=torch.float64, device=solver.device
    )
    endpoint = torch.as_tensor(
        np.asarray(evidence["endpoint_node"], np.int64),
        dtype=torch.long, device=solver.device,
    )
    represented_alive = torch.as_tensor(
        np.asarray(
            evidence["endpoint_valid"] & evidence["endpoint_alive"], bool
        ), dtype=torch.bool, device=solver.device,
    )
    node_xy = torch.as_tensor(
        np.asarray(graph.nodes[:, :2], np.float64),
        dtype=torch.float64, device=solver.device,
    )
    target_index = torch.as_tensor(
        np.asarray(bridge_targets, np.int64),
        dtype=torch.long, device=solver.device,
    )
    batch = int(node_batch)
    if batch <= 0:
        raise ValueError("R68 node batch must be positive")

    with torch.inference_mode():
        for remaining in range(1, maximum_horizon + 1):
            checkpoint = (
                None if checkpoint_dir is None
                else Path(checkpoint_dir) / f"layer_{remaining:02d}.npz"
            )
            if checkpoint is not None and checkpoint.is_file():
                with np.load(checkpoint, allow_pickle=False) as stored:
                    saved_token = str(stored["checkpoint_token"].item())
                    saved_value = np.asarray(stored["corrected_value"], np.float32)
                    saved_kind = np.asarray(stored["policy_kind"], np.int8)
                    saved_original_kind = np.asarray(
                        stored["original_policy_kind"], np.int8
                    )
                    saved_column = np.asarray(
                        stored["policy_bridge_column"], np.int16
                    )
                    saved_original_column = np.asarray(
                        stored["original_bridge_column"], np.int16
                    )
                    saved_support = np.asarray(
                        stored["policy_external_support"], np.float32
                    )
                expected = (cases, nodes)
                if not (
                    saved_token == str(checkpoint_token)
                    and saved_value.shape == expected
                    and saved_kind.shape == expected
                    and saved_original_kind.shape == expected
                    and saved_column.shape == expected
                    and saved_original_column.shape == expected
                    and saved_support.shape == expected
                ):
                    raise RuntimeError(
                        f"R68 saved layer changed contract: {checkpoint}"
                    )
                corrected[:, remaining] = torch.as_tensor(
                    saved_value, dtype=torch.float32, device=solver.device
                )
                policy_kind[:, remaining] = saved_kind
                original_policy_kind[:, remaining] = saved_original_kind
                policy_bridge_column[:, remaining] = saved_column
                original_bridge_column[:, remaining] = saved_original_column
                policy_external_support[:, remaining] = saved_support
                print(
                    f"R68 resumed layer={remaining}/{maximum_horizon}",
                    flush=True,
                )
                continue
            previous = corrected[:, remaining - 1]
            original_previous = original_t[:, remaining - 1]
            endpoint_value = contacts[:, endpoint] + (
                1.0 - contacts[:, endpoint]
            ) * previous[:, endpoint]
            endpoint_value = endpoint_value.T.to(torch.float64)
            endpoint_value = torch.where(
                represented_alive[:, None], endpoint_value,
                torch.zeros_like(endpoint_value),
            )

            corrected_bridge_best = torch.zeros(
                (cases, nodes), dtype=torch.float32, device=solver.device
            )
            original_bridge_best = torch.zeros_like(corrected_bridge_best)
            for begin in range(0, nodes, batch):
                stop = min(begin + batch, nodes)
                count = stop - begin
                command_node = target_index[begin:stop]
                source_xy = node_xy[begin:stop, None].expand(-1, 128, -1)
                command_xy = node_xy[command_node]
                features = torch.cat((source_xy, command_xy), dim=2).reshape(
                    count * 128, 4
                ) / float(sigma)

                index = solver.bridge_index[:, begin:stop]
                mass = solver.bridge_mass[:, begin:stop]
                corrected_prior = []
                original_prior = []
                for case in range(cases):
                    field = contacts[case][index] + (
                        1.0 - contacts[case][index]
                    ) * previous[case][index]
                    corrected_prior.append(
                        (mass * field).sum(dim=-1).reshape(
                            int(solver.members), -1
                        )
                    )
                    original_field = contacts[case][index] + (
                        1.0 - contacts[case][index]
                    ) * original_previous[case][index]
                    original_prior.append(
                        (mass * original_field).sum(dim=-1).reshape(
                            int(solver.members), -1
                        )
                    )
                corrected_prior_t = torch.stack(corrected_prior)
                original_prior_t = torch.stack(original_prior)
                posterior, support = kernel_prior_one(
                    features, external_features_t, endpoint_value,
                    corrected_prior_t.to(torch.float64),
                )
                posterior_q = posterior.amin(dim=1).to(torch.float32).reshape(
                    cases, count, 128
                )
                original_q = original_prior_t.amin(dim=1).reshape(
                    cases, count, 128
                )
                corrected_value, corrected_column = posterior_q.max(dim=2)
                original_value, original_column = original_q.max(dim=2)
                corrected_bridge_best[:, begin:stop] = corrected_value
                original_bridge_best[:, begin:stop] = original_value
                policy_bridge_column[:, remaining, begin:stop] = (
                    corrected_column.detach().cpu().numpy().astype(np.int16)
                )
                original_bridge_column[:, remaining, begin:stop] = (
                    original_column.detach().cpu().numpy().astype(np.int16)
                )
                selected_support = support.reshape(count, 128).gather(
                    1, corrected_column.T
                ).T
                policy_external_support[:, remaining, begin:stop] = (
                    selected_support.detach().cpu().numpy().astype(np.float32)
                )
                if begin == 0 or stop == nodes or begin % (batch * 100) == 0:
                    print(
                        f"R68 layer={remaining}/{maximum_horizon} "
                        f"nodes={stop}/{nodes}", flush=True,
                    )

            corrected_recorded = _scatter_recorded_max(
                solver, _recorded_member_q(solver, contacts, previous)
            )
            original_recorded = _scatter_recorded_max(
                solver, _recorded_member_q(
                    solver, contacts, original_previous
                )
            )
            row = torch.maximum(corrected_bridge_best, corrected_recorded)
            corrected[:, remaining] = row.clamp_(0.0, 1.0)
            original_error = torch.max(torch.abs(
                torch.maximum(original_bridge_best, original_recorded)
                - original_t[:, remaining]
            )).item()
            if original_error > 2e-6:
                raise RuntimeError(
                    f"R68 failed to recover original layer: {original_error}"
                )

            bridge_wins = corrected_bridge_best > corrected_recorded
            recorded_wins = corrected_recorded > corrected_bridge_best
            tie = ~(bridge_wins | recorded_wins)
            original_bridge_wins = original_bridge_best > original_recorded
            original_recorded_wins = original_recorded > original_bridge_best
            original_tie = ~(original_bridge_wins | original_recorded_wins)
            policy_kind[:, remaining] = np.where(
                bridge_wins.detach().cpu().numpy(), 0,
                np.where(recorded_wins.detach().cpu().numpy(), 1, 2),
            ).astype(np.int8)
            original_policy_kind[:, remaining] = np.where(
                original_bridge_wins.detach().cpu().numpy(), 0,
                np.where(
                    original_recorded_wins.detach().cpu().numpy(), 1, 2
                ),
            ).astype(np.int8)
            # Support is meaningful only when a corrected bridge is a maximizer.
            policy_external_support[:, remaining][
                policy_kind[:, remaining] == 1
            ] = np.nan
            if checkpoint is not None:
                atomic_npz(
                    checkpoint,
                    checkpoint_token=np.asarray(str(checkpoint_token)),
                    corrected_value=(
                        corrected[:, remaining].detach().cpu().numpy()
                    ),
                    policy_kind=policy_kind[:, remaining],
                    original_policy_kind=original_policy_kind[:, remaining],
                    policy_bridge_column=policy_bridge_column[:, remaining],
                    original_bridge_column=original_bridge_column[:, remaining],
                    policy_external_support=(
                        policy_external_support[:, remaining]
                    ),
                )
                print(
                    f"R68 checkpointed layer={remaining}/{maximum_horizon} "
                    f"to {checkpoint}", flush=True,
                )

    return {
        "corrected_values": corrected.detach().cpu().numpy(),
        "original_values": original,
        "policy_kind": policy_kind,
        "original_policy_kind": original_policy_kind,
        "policy_bridge_column": policy_bridge_column,
        "original_bridge_column": original_bridge_column,
        "policy_external_support": policy_external_support,
    }


def preflight(args) -> dict:
    protocol, pinned = load_protocol(args.protocol)
    r60_protocol, r60_pinned = r60.load_contract(pinned["R60_protocol"])
    r47 = json.loads(pinned["R47_protocol"].read_text())
    r60_report = json.loads(pinned["R60_report"].read_text())
    r65_report = json.loads(pinned["R65_report"].read_text())
    r67_report = json.loads(pinned["R67_report"].read_text())
    consequence_summary = json.loads((
        Path(args.preparation) / "final/consequence/summary.json"
    ).read_text())
    budget = r47["preparation_budget"]
    checks = {
        "R60_external_evidence_contract_passed": (
            r60_report.get("passed") is True
            and r60_protocol["external_evidence"]["no_support_cutoff"] is True
        ),
        "R65_found_recursive_bridge_contribution": r65_report[
            "primary_summary"
        ]["diagnostic_reading"] == (
            "bridge_landing_error_contributes_but_is_not_sufficient"
        ),
        "R67_ruled_out_double_estimation": r67_report[
            "primary_summary"
        ]["diagnostic_reading"] == "double_estimation_not_supported",
        "final_collection_has_36000_executor_commands": (
            budget["commands"] == 36000
            and consequence_summary["rows"] == 36000
        ),
        "consequence_fit_is_32400_train_3600_validation": (
            consequence_summary["training_commands"] == 32400
            and consequence_summary["validation_commands"] == 3600
        ),
        "bootstrap_is_24000_commands": (
            budget["bootstrap"]["commands"] == 24000
        ),
        "planner_directed_is_12000_commands": (
            budget["aligned_acquisition"]["commands"]
            + budget["aligned_return"]["commands"] == 12000
        ),
        "alignment_controller_is_provisional_R40": all(
            "provisional_bootstrap_R40" in budget[key]["behavior"]
            for key in ("aligned_acquisition", "aligned_return")
        ),
        "final_artifacts_are_refit_once_after_collection": (
            r47["new_domain_bootstrap_dependency"]["stage_3"].startswith(
                "discard provisional fitted artifacts"
            )
        ),
        "all_action_scope_has_no_cutoff": (
            protocol["all_action_correction"]["support_cutoff"] is None
            and protocol["all_action_correction"]["top_k_cutoff"] is None
        ),
        "native_and_sealed_rows_absent": True,
        "no_acceptance_gate": protocol["acceptance_gate"] is None,
        "no_training_rollout_or_deployed_change": True,
        "task_reward_absent": True,
    }
    # Loading validates both seed audits, all 160 seed1 shards, and hashes.
    evidence = r60.load_external_evidence(r60_pinned)
    checks["all_12000_seed1_rows_available"] = (
        len(evidence["pooled"]["commands"]) == 12000
    )
    payload = {
        "schema_version": 1,
        "audit_revision": REVISION,
        "claim_level": protocol["claim_level"],
        "protocol": str(Path(args.protocol).resolve()),
        "protocol_sha256": sha256(args.protocol),
        "bridge_training_data_provenance": protocol[
            "bridge_training_data_provenance"
        ],
        "estimated_kernel_action_evidence_pairs_per_layer": 39840 * 128 * 12000,
        "maximum_layers": 10,
        "checks": checks,
        "passed": all(checks.values()),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / protocol["outputs"]["preflight"], payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["passed"]:
        raise RuntimeError(f"R68 preflight failed: {checks}")
    return payload


def diagnostic_reading(reductions: int, reversals: int, weak_fraction: float) -> str:
    if reversals >= 7:
        return "endpoint_bias_sufficient"
    if reductions >= 6:
        return "endpoint_bias_contributes"
    if np.isfinite(weak_fraction) and weak_fraction >= 0.5:
        return "pervasive_weak_support_after_reselection"
    return "endpoint_bias_not_sufficient"


def run(args) -> dict:
    protocol, pinned = load_protocol(args.protocol)
    preflight_report = preflight(args)
    if args.device != "cuda":
        raise RuntimeError("R68 exact all-action correction requires CUDA")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("R68 requested unavailable CUDA")

    r60_protocol, r60_pinned = r60.load_contract(pinned["R60_protocol"])
    evidence = r60.load_external_evidence(r60_pinned)
    r59_report, r59_artifact = r60.load_r59(r60_protocol, r60_pinned)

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
    _artifact, graph, targets, unused_model, summary = r54.runtime_artifacts(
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

    goals, horizons = [], []
    for report_row in r59_report["rows"]:
        first = report_row["first_flip"]
        goals.append(first["continuation_source"]["target"]["command_xy"])
        horizons.append(
            int(first["command_index"])
            + int(first["remaining_horizon_commands"])
        )
    fields = np.stack([
        r60.node_field(graph.nodes[:, :2], goal, sigma) for goal in goals
    ])
    solved = solve_all_action_posterior(
        solver, graph, targets, fields, np.asarray(horizons, np.int16),
        external, sigma, int(args.node_batch),
        args.output / protocol["outputs"]["layer_checkpoints"],
        sha256(args.protocol),
    )

    rows = []
    component_support = []
    primary_component_support = []
    for case, report_row in enumerate(r59_report["rows"]):
        first = report_row["first_flip"]
        remaining = int(first["remaining_horizon_commands"])
        root_layer = remaining - 1
        corrected_values = solved["corrected_values"][case, root_layer]
        original_values = solved["original_values"][case, root_layer]
        corrected_dict = {
            node: float(value) for node, value in enumerate(corrected_values)
        }
        original_dict = {
            node: float(value) for node, value in enumerate(original_values)
        }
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
        original_selected, _, _ = r65.candidate_score(
            case, 0, selected_local, selected_global, original_dict,
            r59_artifact, report_row,
        )
        original_target, _, _ = r65.candidate_score(
            case, 1, target_local, target_global, original_dict,
            r59_artifact, report_row,
        )
        corrected_selected, selected_member, selected_coverage = (
            r65.candidate_score(
                case, 0, selected_local, selected_global, corrected_dict,
                r59_artifact, report_row,
            )
        )
        corrected_target, target_member, target_coverage = r65.candidate_score(
            case, 1, target_local, target_global, corrected_dict,
            r59_artifact, report_row,
        )
        original_gap = original_selected - original_target
        corrected_gap = corrected_selected - corrected_target
        key = (int(report_row["task_id"]), int(report_row["episode"]))

        selected_node = r59_artifact[
            "component_alias_node"
        ][case, 0].reshape(-1)
        selected_weight = (
            r59_artifact["component_live_mass"][case, 0]
            * (1.0 - r59_artifact["component_contact_field"][case, 0])
        ).reshape(-1)
        nodes = np.unique(selected_node[selected_weight > 0.0])
        nodes = nodes[nodes >= 0]
        kinds = solved["policy_kind"][case, root_layer, nodes]
        supports = solved["policy_external_support"][case, root_layer, nodes]
        supports = supports[np.isfinite(supports) & (kinds != 1)]
        component_support.extend(supports.astype(float).tolist())
        if key in PRIMARY_KEYS:
            primary_component_support.extend(supports.astype(float).tolist())
        row = {
            "case": int(case),
            "task_id": key[0],
            "episode": key[1],
            "primary_continuation_dominant": key in PRIMARY_KEYS,
            "command_index": int(first["command_index"]),
            "remaining_horizon_commands": remaining,
            "original_selected_score": float(original_selected),
            "original_target_score": float(original_target),
            "original_selected_minus_target_gap": float(original_gap),
            "corrected_selected_score": float(corrected_selected),
            "corrected_target_score": float(corrected_target),
            "corrected_selected_minus_target_gap": float(corrected_gap),
            "gap_reduction": float(original_gap - corrected_gap),
            "gap_shrank": bool(corrected_gap < original_gap),
            "pairwise_reversal": bool(corrected_gap <= 0.0),
            "selected_member_Q": selected_member.tolist(),
            "target_member_Q": target_member.tolist(),
            "selected_component_table_coverage": selected_coverage.tolist(),
            "target_component_table_coverage": target_coverage.tolist(),
            "root_component_nodes": int(len(nodes)),
            "root_component_bridge_or_tie_fraction": float(np.mean(kinds != 1)),
            "root_component_selected_bridge_support": distribution(supports),
            "root_component_selected_bridge_support_values": (
                supports.astype(float).tolist()
            ),
            "root_component_selected_bridge_support_below_one_fraction": (
                float(np.mean(supports < 1.0)) if len(supports) else None
            ),
        }
        rows.append(row)
        print(
            f"R68 case={case + 1}/9 task={key[0]} episode={key[1]} "
            f"gap={corrected_gap:.6f}", flush=True,
        )

    primary = [row for row in rows if row["primary_continuation_dominant"]]
    reductions = sum(row["gap_shrank"] for row in primary)
    reversals = sum(row["pairwise_reversal"] for row in primary)
    root_support = np.asarray(primary_component_support, np.float64)
    weak_fraction = (
        float(np.mean(root_support < 1.0)) if len(root_support) else np.nan
    )
    reading = diagnostic_reading(reductions, reversals, weak_fraction)

    original_kind = solved["original_policy_kind"][:, 1:]
    corrected_kind = solved["policy_kind"][:, 1:]
    original_column = solved["original_bridge_column"][:, 1:]
    corrected_column = solved["policy_bridge_column"][:, 1:]
    policy_changed = (
        (original_kind != corrected_kind)
        | (
            (original_kind == 0) & (corrected_kind == 0)
            & (original_column != corrected_column)
        )
    )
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
        corrected_gap=np.asarray([
            row["corrected_selected_minus_target_gap"] for row in rows
        ], np.float32),
        reversal=np.asarray([
            row["pairwise_reversal"] for row in rows
        ], bool),
        corrected_values=solved["corrected_values"].astype(np.float32),
        policy_kind=solved["policy_kind"],
        policy_bridge_column=solved["policy_bridge_column"],
        policy_external_support=solved["policy_external_support"],
    )
    checks = {
        "preflight_passed": bool(preflight_report["passed"]),
        "nine_roots_and_eight_primary": len(rows) == 9 and len(primary) == 8,
        "all_values_are_finite_probabilities": all(
            np.isfinite(row[key]) and 0.0 <= row[key] <= 1.0
            for row in rows
            for key in (
                "original_selected_score", "original_target_score",
                "corrected_selected_score", "corrected_target_score",
            )
        ),
        "every_bridge_action_was_in_the_reselection_scope": (
            int(targets.shape[0]) == int(solver.node_count)
            and int(targets.shape[1]) == 128
        ),
        "no_kernel_or_top_k_cutoff": True,
        "external_rows_are_exactly_12000": len(external["commands"]) == 12000,
        "no_training_rollout_model_or_deployed_planner_change": True,
        "native_and_sealed_rows_absent": True,
        "task_reward_absent": True,
    }
    report = {
        "schema_version": 1,
        "audit_revision": REVISION,
        "claim_level": protocol["claim_level"],
        "protocol": str(Path(args.protocol).resolve()),
        "protocol_sha256": sha256(args.protocol),
        "preflight": str((
            args.output / protocol["outputs"]["preflight"]
        ).resolve()),
        "preflight_sha256": sha256(
            args.output / protocol["outputs"]["preflight"]
        ),
        "bridge_training_data_provenance": protocol[
            "bridge_training_data_provenance"
        ],
        "external_evidence_rows": int(len(external["commands"])),
        "landing_sigma_m": sigma,
        "all_action_scope": {
            "roadmap_nodes": int(solver.node_count),
            "model_bridges_per_node": int(targets.shape[1]),
            "model_bridge_actions_per_layer": int(targets.size),
            "maximum_layers": int(max(horizons)),
            "support_cutoff": None,
            "top_k_cutoff": None,
            "resumable_layer_checkpoints": str((
                args.output / protocol["outputs"]["layer_checkpoints"]
            ).resolve()),
        },
        "rows": rows,
        "primary_summary": {
            "roots": len(primary),
            "gap_reductions": int(reductions),
            "pairwise_reversals": int(reversals),
            "gap_change": distribution([
                row["corrected_selected_minus_target_gap"]
                - row["original_selected_minus_target_gap"]
                for row in primary
            ]),
            "root_component_selected_bridge_support_below_one_fraction_mean": (
                None if not np.isfinite(weak_fraction) else weak_fraction
            ),
            "diagnostic_reading": reading,
            "prescribed_fix_branch": protocol["fix_branch_after_R68"][
                "if_endpoint_bias_sufficient_or_contributes"
                if reading in (
                    "endpoint_bias_sufficient", "endpoint_bias_contributes"
                ) else (
                    "if_pervasive_weak_support_after_reselection"
                    if reading == "pervasive_weak_support_after_reselection"
                    else "if_endpoint_bias_not_sufficient"
                )
            ],
        },
        "reselection_summary": {
            "node_layer_case_decisions": int(policy_changed.size),
            "policy_changed_fraction": float(policy_changed.mean()),
            "corrected_model_bridge_or_tie_fraction": float(
                np.mean(corrected_kind != 1)
            ),
            "selected_bridge_external_support": distribution(component_support),
        },
        "artifact": str(artifact_path.resolve()),
        "artifact_sha256": sha256(artifact_path),
        "checks": checks,
        "passed": all(checks.values()),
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
        raise RuntimeError(f"R68 failed: {checks}")
    return report


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("phase", choices=("preflight", "run"))
    value.add_argument("--protocol", type=Path, default=PROTOCOL)
    value.add_argument("--preparation", type=Path, required=True)
    value.add_argument("--preparation-protocol", type=Path, required=True)
    value.add_argument("--output", type=Path, required=True)
    value.add_argument("--device", default="cuda")
    value.add_argument("--node-batch", type=int, default=16)
    return value


def main() -> None:
    args = parser().parse_args()
    if args.phase == "preflight":
        preflight(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
