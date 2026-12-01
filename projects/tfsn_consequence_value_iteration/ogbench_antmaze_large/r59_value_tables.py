"""Exact diagnostic value tables for the R59 continuation-source audit.

This module does not define a planner.  It reads the frozen transition tensors
already attached to an R54/R55 planner and computes three diagnostic tables:

``full_graph``
    The deployed bridge-plus-recorded-action backup.  It must be bitwise
    identical to ``planner.values``.
``recorded_only``
    The same backup with the model-bridge action family removed.  Recorded
    actions keep their deployed empirical/model reliability mixture.
``target_recursive``
    The deployed full graph plus the exact supplied goal as an available
    command at every roadmap node and every remaining-command layer.

Dead and unsupported probability mass retain value zero in every table.  The
functions are diagnostic and do not mutate the planner or its solver.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


def collect_target_outcomes(
    planner,
    goal_xy: np.ndarray,
    *,
    batch_size: int = 4096,
) -> dict[str, np.ndarray]:
    """Evaluate the exact-goal command from every recorded roadmap state.

    The planner hook is intentional: an R54/R55 planner integrates the frozen
    posture density, whereas the older shared default uses component means.
    """
    goal = np.asarray(goal_xy, np.float32).reshape(2)
    states = np.asarray(planner.graph.nodes, np.float32)
    if states.ndim != 2 or states.shape[1] != 29:
        raise ValueError("R59 target outcomes require 29-D roadmap states")
    count = len(states)
    step = int(batch_size)
    if step <= 0:
        raise ValueError("R59 target-outcome batch size must be positive")

    members = int(planner.stochastic_solver.members)
    node_rows: list[list[np.ndarray]] = [[] for _ in range(members)]
    live_rows: list[list[np.ndarray]] = [[] for _ in range(members)]
    dead_rows: list[list[np.ndarray]] = [[] for _ in range(members)]
    unsupported_rows: list[list[np.ndarray]] = [[] for _ in range(members)]
    mean_rows: list[list[np.ndarray]] = [[] for _ in range(members)]

    for begin in range(0, count, step):
        stop = min(begin + step, count)
        commands = np.repeat(goal[None], stop - begin, axis=0)
        local_states = states[begin:stop]
        for member in range(members):
            outcome = planner._model_member_outcomes(
                local_states, commands, member
            )
            node_rows[member].append(
                np.asarray(outcome.node_index, np.int32)
            )
            live_rows[member].append(
                np.asarray(outcome.live_mass, np.float32)
            )
            dead_rows[member].append(
                np.asarray(outcome.dead_mass, np.float32)
            )
            unsupported_rows[member].append(
                np.asarray(outcome.truncated_mass, np.float32)
            )
            mean_rows[member].append(
                np.asarray(outcome.spatial_mean_xy, np.float32)
            )

    result = {
        "node_index": np.stack([
            np.concatenate(rows, axis=0) for rows in node_rows
        ]).astype(np.int32, copy=False),
        "live_mass": np.stack([
            np.concatenate(rows, axis=0) for rows in live_rows
        ]).astype(np.float32, copy=False),
        "dead_mass": np.stack([
            np.concatenate(rows, axis=0) for rows in dead_rows
        ]).astype(np.float32, copy=False),
        "unsupported_mass": np.stack([
            np.concatenate(rows, axis=0) for rows in unsupported_rows
        ]).astype(np.float32, copy=False),
        "spatial_mean_xy": np.stack([
            np.concatenate(rows, axis=0) for rows in mean_rows
        ]).astype(np.float32, copy=False),
        "goal_xy": goal.copy(),
    }
    expected_prefix = (members, count)
    for key in ("node_index", "live_mass", "spatial_mean_xy"):
        if result[key].shape[:2] != expected_prefix:
            raise RuntimeError(f"R59 target outcome {key} has another shape")
    for key in ("dead_mass", "unsupported_mass"):
        if result[key].shape != expected_prefix:
            raise RuntimeError(f"R59 target outcome {key} has another shape")
    if result["node_index"].shape != result["live_mass"].shape:
        raise RuntimeError("R59 target node and live-mass tensors do not align")
    if result["spatial_mean_xy"].shape != (
        *result["node_index"].shape, 2
    ):
        raise RuntimeError("R59 target spatial means do not align")
    if not all(np.isfinite(result[key]).all() for key in (
        "live_mass", "dead_mass", "unsupported_mass", "spatial_mean_xy"
    )):
        raise RuntimeError("R59 target outcomes contain non-finite values")
    mass = (
        result["live_mass"].sum(axis=-1)
        + result["dead_mass"]
        + result["unsupported_mass"]
    )
    if not np.allclose(mass, 1.0, rtol=0.0, atol=2e-5):
        raise RuntimeError("R59 target outcome probability mass is incomplete")
    return result


def _graph_row(solver, contact, previous, *, include_bridges: bool):
    """One exact deployed graph backup, optionally without bridge actions."""
    if include_bridges:
        bridge_member = []
        for member in range(int(solver.members)):
            endpoint = solver._endpoint_value(
                contact, previous, solver.bridge_index[member]
            )
            bridge_member.append(
                (solver.bridge_mass[member] * endpoint).sum(dim=-1)
            )
        row = torch.stack(bridge_member).amin(dim=0).amax(dim=1)
    else:
        row = torch.zeros(
            int(solver.node_count), dtype=torch.float32, device=solver.device
        )

    empirical = solver._endpoint_value(
        contact, previous, solver.recorded_endpoint
    ) * solver.recorded_endpoint_alive
    recorded_member = []
    for member in range(int(solver.members)):
        model_endpoint = solver._endpoint_value(
            contact, previous, solver.recorded_index[member]
        )
        model_value = (
            solver.recorded_mass[member] * model_endpoint
        ).sum(dim=-1)
        recorded_member.append(
            solver.recorded_reliability * empirical
            + (1.0 - solver.recorded_reliability) * model_value
        )
    recorded_q = torch.stack(recorded_member).amin(dim=0)
    row.scatter_reduce_(
        0,
        solver.recorded_source,
        recorded_q,
        reduce="amax",
        include_self=True,
    )
    return row


def _solve_recorded_only(solver, node_field: np.ndarray, horizon: int) -> np.ndarray:
    contact = torch.as_tensor(
        np.asarray(node_field, np.float32),
        dtype=torch.float32,
        device=solver.device,
    )
    layers = torch.zeros(
        (int(horizon) + 1, int(solver.node_count)),
        dtype=torch.float32,
        device=solver.device,
    )
    with torch.inference_mode():
        for remaining in range(1, int(horizon) + 1):
            layers[remaining] = _graph_row(
                solver,
                contact,
                layers[remaining - 1],
                include_bridges=False,
            ).clamp_(0.0, 1.0)
    return layers.detach().cpu().numpy().astype(np.float32, copy=False)


def _solve_target_recursive(
    solver,
    node_field: np.ndarray,
    horizon: int,
    target_index: np.ndarray,
    target_mass: np.ndarray,
) -> np.ndarray:
    contact = torch.as_tensor(
        np.asarray(node_field, np.float32),
        dtype=torch.float32,
        device=solver.device,
    )
    index = torch.as_tensor(
        np.asarray(target_index, np.int64),
        dtype=torch.long,
        device=solver.device,
    )
    mass = torch.as_tensor(
        np.asarray(target_mass, np.float32),
        dtype=torch.float32,
        device=solver.device,
    )
    if (
        tuple(index.shape) != tuple(mass.shape)
        or index.ndim != 3
        or tuple(index.shape[:2])
        != (int(solver.members), int(solver.node_count))
    ):
        raise ValueError("R59 recursive-target transition tensors do not align")

    layers = torch.zeros(
        (int(horizon) + 1, int(solver.node_count)),
        dtype=torch.float32,
        device=solver.device,
    )
    with torch.inference_mode():
        for remaining in range(1, int(horizon) + 1):
            previous = layers[remaining - 1]
            row = _graph_row(
                solver, contact, previous, include_bridges=True
            )
            target_member = []
            for member in range(int(solver.members)):
                endpoint = solver._endpoint_value(
                    contact, previous, index[member]
                )
                target_member.append(
                    (mass[member] * endpoint).sum(dim=-1)
                )
            target_q = torch.stack(target_member).amin(dim=0)
            layers[remaining] = torch.maximum(row, target_q).clamp_(0.0, 1.0)
    return layers.detach().cpu().numpy().astype(np.float32, copy=False)


def member_endpoint_values(
    node_index: np.ndarray,
    live_mass: np.ndarray,
    node_field: np.ndarray,
    value_layers: np.ndarray,
    remaining: int,
) -> np.ndarray:
    """Return per-member Q for sparse outcome tensors under one table.

    Inputs use the transition-artifact order ``[member, row, component]``;
    the result is returned as ``[row, member]`` to match the live planner.
    """
    index = np.asarray(node_index, np.int64)
    mass = np.asarray(live_mass, np.float32)
    field = np.asarray(node_field, np.float32).reshape(-1)
    layers = np.asarray(value_layers, np.float32)
    step = int(remaining)
    if index.shape != mass.shape or index.ndim != 3:
        raise ValueError("R59 sparse member outcomes have another shape")
    if step <= 0 or step >= len(layers):
        raise ValueError("R59 remaining-command layer is outside the table")
    contact = field[index]
    continuation = layers[step - 1, index]
    endpoint = contact + (1.0 - contact) * continuation
    return (mass * endpoint).sum(axis=-1).T.astype(np.float32, copy=False)


def compute_value_tables(
    planner,
    goal_xy: np.ndarray,
    batch_size: int = 4096,
) -> dict[str, Any]:
    """Compute the three frozen R59 diagnostic tables without mutation."""
    if not hasattr(planner, "stochastic_solver") or not hasattr(
        planner, "values"
    ):
        raise ValueError("R59 requires a configured stochastic planner")
    steps = int(planner.horizon)
    if steps <= 0:
        raise ValueError("R59 horizon must be positive")
    node_field = np.asarray(planner.node_field, np.float32).reshape(-1)
    solver = planner.stochastic_solver
    if len(node_field) != int(solver.node_count):
        raise ValueError("R59 node field and stochastic solver do not align")

    # Call the deployed solver itself for the identity table.  This both avoids
    # a second implementation of the frozen equation and makes the acceptance
    # check sensitive to any future change in the deployed solver.
    full = solver.solve(node_field, steps)
    deployed = np.asarray(planner.values, np.float32)
    full_identity_max_abs_error = (
        float(np.max(np.abs(full - deployed)))
        if full.shape == deployed.shape else float("inf")
    )
    if full.shape != deployed.shape or not np.array_equal(full, deployed):
        maximum = (
            float(np.max(np.abs(full - deployed)))
            if full.shape == deployed.shape else None
        )
        raise RuntimeError(
            "R59 full graph backup does not reproduce planner.values "
            f"bitwise (maximum_error={maximum})"
        )

    target = collect_target_outcomes(
        planner, goal_xy, batch_size=int(batch_size)
    )
    recorded = _solve_recorded_only(solver, node_field, steps)
    recursive = _solve_target_recursive(
        solver,
        node_field,
        steps,
        target["node_index"],
        target["live_mass"],
    )

    tolerance = 2e-6
    if np.any(recorded < -tolerance) or np.any(recorded > 1.0 + tolerance):
        raise RuntimeError("R59 recorded-only values escaped [0, 1]")
    if np.any(recursive < -tolerance) or np.any(recursive > 1.0 + tolerance):
        raise RuntimeError("R59 target-recursive values escaped [0, 1]")
    if np.any(recorded > full + tolerance):
        raise RuntimeError("R59 recorded-only values exceed the full action set")
    if np.any(recursive + tolerance < full):
        raise RuntimeError("R59 adding the recursive target lowered a value")
    for name, table in (
        ("full_graph", full),
        ("recorded_only", recorded),
        ("target_recursive", recursive),
    ):
        if np.any(np.diff(table, axis=0) < -tolerance):
            raise RuntimeError(
                f"R59 {name} values decreased with added horizon"
            )

    return {
        "full_graph": full,
        "recorded_only": recorded,
        "target_recursive": recursive,
        "target_node_index": target["node_index"],
        "target_live_mass": target["live_mass"],
        "target_dead_mass": target["dead_mass"],
        "target_unsupported_mass": target["unsupported_mass"],
        "target_spatial_mean_xy": target["spatial_mean_xy"],
        "full_identity_max_abs_error": full_identity_max_abs_error,
    }

