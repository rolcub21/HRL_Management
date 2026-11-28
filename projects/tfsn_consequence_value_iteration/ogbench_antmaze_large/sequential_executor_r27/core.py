"""Pure contracts for R27 sequential boundary-return training."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn

from ..outcome_executor_r24.core import policy_observation, sha256


class RecordedTransitionBank:
    """Nearest-source retrieval over frozen and online executed commands."""

    def __init__(self, artifact: Path, online_capacity: int):
        with np.load(artifact, allow_pickle=False) as stored:
            self.sources = np.asarray(stored["source_observation"], np.float32)
            self.targets = np.asarray(stored["target_xy"], np.float32)
            self.reset_xy = np.asarray(stored["reset_xy"], np.float32)
            self.mean = np.asarray(stored["source_mean"], np.float32)
            raw_scale = np.asarray(stored["source_scale"], np.float32)
        if self.sources.shape[1:] != (29,) or self.targets.shape != (len(self.sources), 2):
            raise RuntimeError("R27 recorded-transition bank has another interface")
        self.active = raw_scale > np.finfo(np.float32).eps
        self.scale = np.where(self.active, raw_scale, 1.0).astype(np.float32)
        self.tree = cKDTree(self._standardize(self.sources))
        self.online_capacity = int(online_capacity)
        self.online_sources = np.empty((self.online_capacity, 29), np.float32)
        self.online_targets = np.empty((self.online_capacity, 2), np.float32)
        self.online_size = 0

    def _standardize(self, states: np.ndarray) -> np.ndarray:
        states = np.asarray(states, np.float32).reshape(-1, 29)
        return (states[:, self.active] - self.mean[self.active]) / self.scale[self.active]

    def sample_many(self, states: np.ndarray) -> np.ndarray:
        states = np.asarray(states, np.float32).reshape(-1, 29)
        query = self._standardize(states)
        frozen_distance, frozen_index = self.tree.query(query, k=1, eps=0.0)
        result = self.targets[np.asarray(frozen_index, np.int64)].copy()
        if self.online_size:
            online = self._standardize(self.online_sources[: self.online_size])
            for row, point in enumerate(query):
                distance2 = np.square(online - point).sum(axis=1)
                selected = int(np.argmin(distance2))
                # Frozen row wins exact ties, keeping retrieval deterministic.
                if float(distance2[selected]) < float(frozen_distance[row]) ** 2:
                    result[row] = self.online_targets[selected]
        return result

    def add_many(self, sources: np.ndarray, targets: np.ndarray) -> None:
        source = np.asarray(sources, np.float32).reshape(-1, 29)
        target = np.asarray(targets, np.float32).reshape(-1, 2)
        end = self.online_size + len(source)
        if end > self.online_capacity:
            raise RuntimeError("R27 online recorded-transition bank exhausted")
        self.online_sources[self.online_size:end] = source
        self.online_targets[self.online_size:end] = target
        self.online_size = end

    def online_rows(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            self.online_sources[: self.online_size].copy(),
            self.online_targets[: self.online_size].copy(),
        )


class FrozenCRLActor(nn.Module):
    """Exact Torch rendering of the frozen deterministic OGBench CRL actor."""

    def __init__(self, artifact: Path):
        super().__init__()
        with np.load(artifact, allow_pickle=False) as stored:
            dimensions = [58, 512, 512, 512, 8]
            layers = []
            for index, (input_dim, output_dim) in enumerate(
                zip(dimensions[:-1], dimensions[1:])
            ):
                linear = nn.Linear(input_dim, output_dim)
                kernel = np.asarray(stored[f"kernel_{index}"], np.float32)
                bias = np.asarray(stored[f"bias_{index}"], np.float32)
                if kernel.shape != (input_dim, output_dim):
                    raise RuntimeError("exported CRL actor kernel has another shape")
                if bias.shape != (output_dim,):
                    raise RuntimeError("exported CRL actor bias has another shape")
                linear.weight.data.copy_(torch.from_numpy(kernel.T))
                linear.bias.data.copy_(torch.from_numpy(bias))
                layers.append(linear)
                if index < 3:
                    # Flax linen.gelu defaults to the tanh approximation.
                    layers.append(nn.GELU(approximate="tanh"))
            self.network = nn.Sequential(*layers)
            self.register_buffer(
                "reference_observation",
                torch.from_numpy(np.asarray(stored["reference_observation"], np.float32)),
            )
            self.register_buffer(
                "reference_goal",
                torch.from_numpy(np.asarray(stored["reference_goal"], np.float32)),
            )
            self.register_buffer(
                "reference_action",
                torch.from_numpy(np.asarray(stored["reference_action"], np.float32)),
            )
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        self.eval()

    def forward(self, native: torch.Tensor, target_xy: torch.Tensor) -> torch.Tensor:
        if native.shape[-1] != 29 or target_xy.shape[-1] != 2:
            raise ValueError("R27 frozen actor received another interface")
        goal = native.clone()
        goal[..., :2] = target_xy
        return torch.clamp(self.network(torch.cat((native, goal), dim=-1)), -1.0, 1.0)

    def verify_reference(self, atol: float = 2e-5) -> float:
        with torch.no_grad():
            actual = self(self.reference_observation, self.reference_goal[..., :2])
        error = float(torch.max(torch.abs(actual - self.reference_action)).cpu())
        if error > atol:
            raise RuntimeError(f"Torch CRL actor differs from frozen JAX actor: {error}")
        return error


def compose_action(base_action: np.ndarray, residual_action: np.ndarray) -> np.ndarray:
    base = np.asarray(base_action, np.float32)
    residual = np.asarray(residual_action, np.float32)
    if base.shape != residual.shape or base.shape[-1] != 8:
        raise ValueError("R27 action components do not align")
    return np.clip(base + residual, -1.0, 1.0).astype(np.float32)


def stage_for_checkpoint(protocol: dict, checkpoint_steps: int) -> tuple[int, int]:
    checkpoints = [int(value) for value in protocol["curriculum"]["cumulative_checkpoint_steps"]]
    lengths = [int(value) for value in protocol["curriculum"]["sequence_lengths_commands"]]
    if len(checkpoints) != len(lengths) or checkpoint_steps not in checkpoints:
        raise ValueError("R27 checkpoint is outside the frozen curriculum")
    index = checkpoints.index(int(checkpoint_steps))
    return index, lengths[index]


def actual_stage_targets(protocol: dict) -> list[int]:
    """Round each curriculum stage to complete parallel physical episodes."""
    requested = int(protocol["curriculum"]["stage_environment_steps"])
    n_envs = int(protocol["learner"]["parallel_environments"])
    command_steps = int(protocol["objective"]["command_duration_primitive_steps"])
    total = 0
    result = []
    for commands in protocol["curriculum"]["sequence_lengths_commands"]:
        batch = n_envs * command_steps * int(commands)
        total += ((requested + batch - 1) // batch) * batch
        result.append(total)
    return result


def boundary_reward(endpoint_xy: np.ndarray, target_xy: np.ndarray, sigma: float) -> float:
    if sigma <= 0.0:
        raise ValueError("R27 sigma must be positive")
    error = float(np.linalg.norm(np.asarray(endpoint_xy) - np.asarray(target_xy)))
    return float(error <= sigma)


__all__ = [
    "FrozenCRLActor",
    "RecordedTransitionBank",
    "actual_stage_targets",
    "boundary_reward",
    "compose_action",
    "policy_observation",
    "sha256",
    "stage_for_checkpoint",
]
