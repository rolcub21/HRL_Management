"""Sparse full-landing first-arrival backups for consequence planners.

Each spatial mixture component is retained as probability mass.  Conditional
posture components determine how much of that mass remains controllable; an
inverted endpoint is the absorbing zero-value state.  Surviving component
means are aliased to the nearest recorded roadmap state inside a declared
computational neighbourhood.

This module contains no maze geometry, task goal, or benchmark success
radius.  The Ant quaternion adapter is explicit because orientation is part of
the executor state schema, not an environment-specific planning rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from scipy.special import ndtri
from scipy.spatial import cKDTree
from scipy.stats import qmc

from .settings import (
    FIELD_EVALUATION_BATCH,
    GAUSSIAN_CIRCLE_QUADRATURE_POINTS,
)


def quaternion_uprightness(quaternion: np.ndarray) -> np.ndarray:
    """World-up dot torso-up for MuJoCo ``[w, x, y, z]`` quaternions."""
    value = np.asarray(quaternion, np.float64)
    if value.shape[-1] != 4:
        raise ValueError("uprightness requires [..., 4] quaternions")
    norm = np.linalg.norm(value, axis=-1, keepdims=True)
    valid = norm[..., 0] > 1e-12
    normalized = np.divide(
        value,
        norm,
        out=np.zeros_like(value),
        where=norm > 1e-12,
    )
    result = 1.0 - 2.0 * (
        np.square(normalized[..., 1])
        + np.square(normalized[..., 2])
    )
    return np.where(valid, result, -1.0)


def ant_posture_alive_probability(
    posture_weight: np.ndarray,
    posture_mean: np.ndarray,
) -> np.ndarray:
    """Probability mass whose component-mean torso is not inverted.

    The 29-D OGBench/Gymnasium Ant observation is ``xy`` followed by the
    remaining qpos/qvel coordinates.  The torso quaternion is full-state
    coordinates 3:7, hence conditional-posture coordinates 1:5.
    """
    weight = np.asarray(posture_weight, np.float32)
    mean = np.asarray(posture_mean, np.float32)
    if mean.ndim != 4 or mean.shape[-1] < 5:
        raise ValueError("Ant posture outcomes have another schema")
    if weight.shape != mean.shape[:-1]:
        raise ValueError("posture weights and means do not align")
    alive = quaternion_uprightness(mean[..., 1:5]) > 0.0
    return np.clip(
        (weight * alive).sum(axis=2), 0.0, 1.0
    ).astype(np.float32)


@lru_cache(maxsize=None)
def sobol_standard_normal_quaternion(points: int) -> np.ndarray:
    """Frozen deterministic standard-normal quadrature for quaternions."""
    count = int(points)
    exponent = int(round(np.log2(count)))
    if count <= 0 or 2**exponent != count:
        raise ValueError("quaternion Sobol point count must be a power of two")
    uniform = qmc.Sobol(d=4, scramble=False).random_base2(exponent)
    half = 0.5 / float(count)
    value = ndtri(np.clip(uniform, half, 1.0 - half)).astype(np.float32)
    value.setflags(write=False)
    return value


def diagonal_gaussian_quaternion_inversion_probability(
    mean: np.ndarray,
    std: np.ndarray,
    *,
    points: int = GAUSSIAN_CIRCLE_QUADRATURE_POINTS,
    component_batch: int = FIELD_EVALUATION_BATCH,
) -> np.ndarray:
    """Integrate diagonal Gaussian mass in the inverted Ant region.

    MuJoCo quaternions are ``[w, x, y, z]``.  Torso uprightness is nonpositive
    exactly when ``x^2 + y^2 >= w^2 + z^2``.  The shared, unscrambled Sobol
    rule makes this deterministic and uses the globally frozen Gaussian
    quadrature count.
    """
    means = np.asarray(mean, np.float32)
    stds = np.asarray(std, np.float32)
    if means.shape != stds.shape or means.shape[-1] != 4:
        raise ValueError("quaternion Gaussian parameters do not align")
    if not np.isfinite(means).all() or not np.isfinite(stds).all():
        raise ValueError("quaternion Gaussian parameters are non-finite")
    if np.any(stds <= 0.0):
        raise ValueError("quaternion Gaussian standard deviations must be positive")
    original = means.shape[:-1]
    means = means.reshape(-1, 4)
    stds = stds.reshape(-1, 4)
    normal = sobol_standard_normal_quaternion(int(points))
    result = np.empty(len(means), np.float32)
    batch = int(component_batch)
    if batch <= 0:
        raise ValueError("quaternion component batch must be positive")
    for begin in range(0, len(means), batch):
        stop = min(begin + batch, len(means))
        sample = means[begin:stop, None] + stds[begin:stop, None] * normal[None]
        inverted = (
            np.square(sample[..., 1]) + np.square(sample[..., 2])
            >= np.square(sample[..., 0]) + np.square(sample[..., 3])
        )
        result[begin:stop] = inverted.mean(axis=1, dtype=np.float64)
    return result.reshape(original)


def ant_posture_alive_probability_density(
    posture_weight: np.ndarray,
    posture_mean: np.ndarray,
    posture_std: np.ndarray,
    *,
    points: int = GAUSSIAN_CIRCLE_QUADRATURE_POINTS,
) -> np.ndarray:
    """Conditional alive probability from full posture-component density."""
    weight = np.asarray(posture_weight, np.float32)
    mean = np.asarray(posture_mean, np.float32)
    std = np.asarray(posture_std, np.float32)
    if mean.ndim != 4 or mean.shape[-1] < 5 or std.shape != mean.shape:
        raise ValueError("Ant posture density outcomes have another schema")
    if weight.shape != mean.shape[:-1]:
        raise ValueError("posture density weights and parameters do not align")
    dead = diagonal_gaussian_quaternion_inversion_probability(
        mean[..., 1:5], std[..., 1:5], points=int(points)
    )
    return np.clip(
        (weight * (1.0 - dead)).sum(axis=2), 0.0, 1.0
    ).astype(np.float32)


@dataclass(frozen=True)
class AliasedOutcomes:
    """Sparse component-mean outcome distribution for one ensemble member."""

    node_index: np.ndarray
    live_mass: np.ndarray
    dead_mass: np.ndarray
    truncated_mass: np.ndarray
    spatial_mean_xy: np.ndarray


class LandingAlias:
    """Alias surviving component means to roadmap nodes within a radius."""

    def __init__(self, node_xy: np.ndarray, radius: float):
        self.node_xy = np.asarray(node_xy, np.float32).reshape(-1, 2)
        self.radius = float(radius)
        if not np.isfinite(self.radius) or self.radius <= 0.0:
            raise ValueError("landing alias radius must be positive")
        self.tree = cKDTree(self.node_xy)

    def query(self, endpoint_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xy = np.asarray(endpoint_xy, np.float32)
        flat = xy.reshape(-1, 2)
        distance, index = self.tree.query(
            flat,
            k=1,
            distance_upper_bound=self.radius,
            workers=-1,
        )
        valid = np.isfinite(distance) & (index < len(self.node_xy))
        safe = np.where(valid, index, 0).astype(np.int32)
        return safe.reshape(xy.shape[:-1]), valid.reshape(xy.shape[:-1])


def model_member_outcomes(
    model,
    alias: LandingAlias,
    states: np.ndarray,
    commands: np.ndarray,
    member: int,
    posture_density_points: int | None = None,
) -> AliasedOutcomes:
    """Evaluate exact spatial/posture component means for one member."""
    states = np.asarray(states, np.float32).reshape(-1, 29)
    commands = np.asarray(commands, np.float32).reshape(-1, 2)
    if len(states) != len(commands):
        raise ValueError("states and commands must align")
    # R48's adapter exposes the Ant-specific feature parameterization used by
    # the deployed model.  Keeping the calls here avoids re-deriving it.
    from projects.tfsn_consequence_value_iteration.antmaze.recorded_transition_planning import (
        consequence_inputs,
    )

    features = consequence_inputs(states, commands)
    spatial_weight, residual, _spatial_std = model.spatial_parameters(
        features, int(member)
    )
    endpoint_xy = commands[:, None] + residual
    posture_weight, posture_mean, posture_std = model._posture_parameters(
        features, endpoint_xy, int(member)
    )
    if posture_density_points is None:
        alive_given_spatial = ant_posture_alive_probability(
            posture_weight, posture_mean
        )
    else:
        alive_given_spatial = ant_posture_alive_probability_density(
            posture_weight,
            posture_mean,
            posture_std,
            points=int(posture_density_points),
        )
    live = spatial_weight * alive_given_spatial
    dead = np.maximum(
        (spatial_weight * (1.0 - alive_given_spatial)).sum(axis=1), 0.0
    )
    node, valid = alias.query(endpoint_xy)
    truncated = (live * (~valid)).sum(axis=1)
    live = np.where(valid, live, 0.0)
    return AliasedOutcomes(
        node_index=node.astype(np.int32, copy=False),
        live_mass=live.astype(np.float32, copy=False),
        dead_mass=dead.astype(np.float32, copy=False),
        truncated_mass=truncated.astype(np.float32, copy=False),
        spatial_mean_xy=endpoint_xy.astype(np.float32, copy=False),
    )


def first_arrival_endpoint_value(
    contact: np.ndarray, continuation: np.ndarray
) -> np.ndarray:
    """Probability of contact at an endpoint or later after no contact."""
    contact = np.asarray(contact, np.float32)
    continuation = np.asarray(continuation, np.float32)
    if contact.shape != continuation.shape:
        raise ValueError("contact and continuation must align")
    return np.clip(
        contact + (1.0 - contact) * continuation, 0.0, 1.0
    ).astype(np.float32)


def member_expectation_numpy(
    node_index: np.ndarray,
    live_mass: np.ndarray,
    contact: np.ndarray,
    continuation: np.ndarray,
) -> np.ndarray:
    """Expected first-arrival value; dead/truncated mass has value zero."""
    index = np.asarray(node_index, np.int64)
    mass = np.asarray(live_mass, np.float32)
    endpoint = first_arrival_endpoint_value(
        np.asarray(contact, np.float32)[index],
        np.asarray(continuation, np.float32)[index],
    )
    return (mass * endpoint).sum(axis=-1).astype(np.float32)


def endpoint_posterior_expectation(
    model_expectation: np.ndarray,
    similarity: np.ndarray,
    observed_endpoint_value: np.ndarray,
    prior_weight: float = 1.0,
) -> np.ndarray:
    """Mix model distribution with similar realized endpoint point masses."""
    prior = np.asarray(model_expectation, np.float32)
    similarity = np.asarray(similarity, np.float32)
    observed = np.asarray(observed_endpoint_value, np.float32).reshape(-1)
    if similarity.ndim != 2 or similarity.shape[0] != len(observed):
        raise ValueError("online endpoint evidence does not align")
    if prior.ndim != 2 or prior.shape[0] != similarity.shape[1]:
        raise ValueError("model expectations must be [candidate, member]")
    if prior_weight <= 0.0:
        raise ValueError("model prior weight must be positive")
    support = similarity.sum(axis=0)
    outcome = (similarity * observed[:, None]).sum(axis=0)
    return np.clip(
        (float(prior_weight) * prior + outcome[:, None])
        / (float(prior_weight) + support[:, None]),
        0.0,
        1.0,
    ).astype(np.float32)


class TorchStochasticFirstArrival:
    """Finite-horizon graph solver for sparse model landing distributions."""

    def __init__(
        self,
        bridge_index: np.ndarray,
        bridge_mass: np.ndarray,
        recorded_index: np.ndarray,
        recorded_mass: np.ndarray,
        recorded_source: np.ndarray,
        recorded_endpoint: np.ndarray,
        recorded_endpoint_alive: np.ndarray,
        recorded_reliability: np.ndarray,
        device: str,
    ):
        requested = torch.device(device)
        if requested.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("stochastic landing solver requested unavailable CUDA")
        self.device = requested
        self.bridge_index = torch.as_tensor(
            np.asarray(bridge_index, np.int64),
            dtype=torch.long,
            device=requested,
        )
        self.bridge_mass = torch.as_tensor(
            np.asarray(bridge_mass, np.float32),
            dtype=torch.float32,
            device=requested,
        )
        self.recorded_index = torch.as_tensor(
            np.asarray(recorded_index, np.int64),
            dtype=torch.long,
            device=requested,
        )
        self.recorded_mass = torch.as_tensor(
            np.asarray(recorded_mass, np.float32),
            dtype=torch.float32,
            device=requested,
        )
        self.recorded_source = torch.as_tensor(
            np.asarray(recorded_source, np.int64),
            dtype=torch.long,
            device=requested,
        )
        self.recorded_endpoint = torch.as_tensor(
            np.asarray(recorded_endpoint, np.int64),
            dtype=torch.long,
            device=requested,
        )
        self.recorded_endpoint_alive = torch.as_tensor(
            np.asarray(recorded_endpoint_alive, np.float32),
            dtype=torch.float32,
            device=requested,
        )
        self.recorded_reliability = torch.as_tensor(
            np.asarray(recorded_reliability, np.float32),
            dtype=torch.float32,
            device=requested,
        )
        if self.bridge_index.shape != self.bridge_mass.shape:
            raise ValueError("bridge transition tensors do not align")
        if self.recorded_index.shape != self.recorded_mass.shape:
            raise ValueError("recorded transition tensors do not align")
        if self.bridge_index.ndim != 4 or self.recorded_index.ndim != 3:
            raise ValueError("transition tensors have another rank")
        self.members = int(self.bridge_index.shape[0])
        self.node_count = int(self.bridge_index.shape[1])

    @staticmethod
    def _endpoint_value(contact, previous, index):
        f = contact[index]
        return f + (1.0 - f) * previous[index]

    def solve(self, node_field: np.ndarray, horizon: int) -> np.ndarray:
        contact = torch.as_tensor(
            np.asarray(node_field, np.float32),
            dtype=torch.float32,
            device=self.device,
        )
        if tuple(contact.shape) != (self.node_count,):
            raise ValueError("node contact field has another shape")
        layers = torch.zeros(
            (int(horizon) + 1, self.node_count),
            dtype=torch.float32,
            device=self.device,
        )
        with torch.inference_mode():
            for remaining in range(1, int(horizon) + 1):
                previous = layers[remaining - 1]
                bridge_member = []
                recorded_member = []
                empirical = self._endpoint_value(
                    contact, previous, self.recorded_endpoint
                ) * self.recorded_endpoint_alive
                for member in range(self.members):
                    endpoint = self._endpoint_value(
                        contact,
                        previous,
                        self.bridge_index[member],
                    )
                    bridge_member.append(
                        (self.bridge_mass[member] * endpoint).sum(dim=-1)
                    )
                    model_endpoint = self._endpoint_value(
                        contact,
                        previous,
                        self.recorded_index[member],
                    )
                    model_value = (
                        self.recorded_mass[member] * model_endpoint
                    ).sum(dim=-1)
                    recorded_member.append(
                        self.recorded_reliability * empirical
                        + (1.0 - self.recorded_reliability) * model_value
                    )
                bridge_q = torch.stack(bridge_member).amin(dim=0).amax(dim=1)
                recorded_q = torch.stack(recorded_member).amin(dim=0)
                row = bridge_q
                row.scatter_reduce_(
                    0,
                    self.recorded_source,
                    recorded_q,
                    reduce="amax",
                    include_self=True,
                )
                layers[remaining] = row.clamp_(0.0, 1.0)
        return layers.detach().cpu().numpy().astype(np.float32, copy=False)

    def solve_target_fields(
        self,
        node_fields: np.ndarray,
        horizon: int,
        current_node: int,
    ) -> np.ndarray:
        """Exact target batch with bounded memory by sequential field solves.

        This is intentionally a computational wrapper around ``solve`` rather
        than another Bellman equation.  Supplied goals, returns, and hubs thus
        share the identical transition semantics.
        """
        fields = np.asarray(node_fields, np.float32)
        if fields.ndim != 2 or fields.shape[1] != self.node_count:
            raise ValueError("target fields must be [target, node]")
        node = int(current_node)
        if not 0 <= node < self.node_count:
            raise ValueError("current node lies outside the roadmap")
        return np.asarray([
            self.solve(field, int(horizon))[int(horizon), node]
            for field in fields
        ], np.float32)
