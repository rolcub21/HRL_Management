"""Pure contracts shared by R24 collection, training, and tests."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def atomic_npz(path: Path, **values: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **values)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def policy_observation(
    native_state: np.ndarray,
    target_xy: np.ndarray,
    remaining_steps: int,
    command_steps: int,
) -> np.ndarray:
    native = np.asarray(native_state, np.float32).reshape(29)
    target = np.asarray(target_xy, np.float32).reshape(2)
    if not 0 <= int(remaining_steps) <= int(command_steps):
        raise ValueError("remaining command time is outside its contract")
    time = np.asarray([remaining_steps / float(command_steps)], np.float32)
    result = np.concatenate((native, target - native[:2], time))
    if result.shape != (32,) or not np.isfinite(result).all():
        raise RuntimeError("invalid R24 policy observation")
    return result


def command_outcome(
    endpoint_error: float,
    next_displacement: float,
    sigma: float,
) -> tuple[float, float, float]:
    if not np.isfinite([endpoint_error, next_displacement, sigma]).all():
        raise ValueError("command outcome inputs must be finite")
    if endpoint_error < 0.0 or next_displacement < 0.0 or sigma <= 0.0:
        raise ValueError("command outcome scales must be positive")
    arrival = float(endpoint_error <= sigma)
    mobility = float(next_displacement > sigma)
    return arrival, mobility, arrival * mobility


def actual_checkpoint_steps(
    requested: int, parallel_envs: int, physical_steps: int,
) -> int:
    batch = int(parallel_envs) * int(physical_steps)
    if requested <= 0 or batch <= 0:
        raise ValueError("checkpoint contract must be positive")
    return ((int(requested) + batch - 1) // batch) * batch


class EmpiricalReachBank:
    """Exact source-conditioned target sampler with no shortlist or cutoff."""

    def __init__(
        self,
        sources: np.ndarray,
        targets: np.ndarray,
        sigma: float,
        source_mean: np.ndarray | None = None,
        source_scale: np.ndarray | None = None,
        capacity: int | None = None,
    ) -> None:
        sources = np.asarray(sources, np.float32).reshape(-1, 29)
        targets = np.asarray(targets, np.float32).reshape(-1, 2)
        if len(sources) != len(targets):
            raise ValueError("reach bank source and target rows do not align")
        if not np.isfinite(sources).all() or not np.isfinite(targets).all():
            raise ValueError("reach bank must be finite")
        self.sigma = float(sigma)
        if not np.isfinite(self.sigma) or self.sigma <= 0.0:
            raise ValueError("reach bank sigma must be positive")
        if not len(sources) and (source_mean is None or source_scale is None):
            raise ValueError("an empty reach bank needs a frozen source metric")
        mean = sources.mean(axis=0) if source_mean is None else source_mean
        scale = sources.std(axis=0) if source_scale is None else source_scale
        self.source_mean = np.asarray(mean, np.float32).reshape(29)
        raw_scale = np.asarray(scale, np.float32).reshape(29)
        self.active = raw_scale > np.finfo(np.float32).eps
        if not self.active.any():
            raise ValueError("reach bank has no varying state coordinate")
        self.source_scale = np.where(self.active, raw_scale, 1.0).astype(np.float32)
        initial = len(sources)
        self.capacity = initial if capacity is None else int(capacity)
        if self.capacity < initial or self.capacity <= 0:
            raise ValueError("reach bank capacity is smaller than its initial bank")
        self.size = initial
        self.sources = np.empty((self.capacity, 29), np.float32)
        self.targets = np.empty((self.capacity, 2), np.float32)
        self.advance = np.empty(self.capacity, np.float32)
        self.sources[:initial] = sources
        self.targets[:initial] = targets
        self.standardized = np.empty(
            (self.capacity, int(self.active.sum())), np.float32
        )
        self.source_norm2 = np.empty(self.capacity, np.float32)
        self._refresh_rows(0, initial)

    def _refresh_rows(self, start: int, end: int) -> None:
        distance2 = np.square(
            self.targets[start:end] - self.sources[start:end, :2]
        ).sum(axis=1)
        self.advance[start:end] = 1.0 - np.exp(
            -distance2 / (2.0 * self.sigma**2)
        )
        standardized = (
            self.sources[start:end, self.active]
            - self.source_mean[None, self.active]
        ) / self.source_scale[None, self.active]
        self.standardized[start:end] = standardized
        self.source_norm2[start:end] = np.square(standardized).sum(axis=1)

    def add(self, source: np.ndarray, endpoint_xy: np.ndarray) -> None:
        self.add_many(
            np.asarray(source, np.float32).reshape(1, 29),
            np.asarray(endpoint_xy, np.float32).reshape(1, 2),
        )

    def add_many(self, sources: np.ndarray, endpoints_xy: np.ndarray) -> None:
        sources = np.asarray(sources, np.float32).reshape(-1, 29)
        endpoints = np.asarray(endpoints_xy, np.float32).reshape(-1, 2)
        if len(sources) != len(endpoints):
            raise ValueError("online reach rows do not align")
        if not np.isfinite(sources).all() or not np.isfinite(endpoints).all():
            raise ValueError("online reach rows must be finite")
        end = self.size + len(sources)
        if end > self.capacity:
            raise RuntimeError("frozen reach-bank capacity was exhausted")
        self.sources[self.size:end] = sources
        self.targets[self.size:end] = endpoints
        self._refresh_rows(self.size, end)
        self.size = end

    def probabilities(self, state: np.ndarray) -> np.ndarray:
        if self.size == 0:
            raise RuntimeError("reach bank has no executed command pair yet")
        state = np.asarray(state, np.float32).reshape(29)
        standardized = (
            state[self.active] - self.source_mean[self.active]
        ) / self.source_scale[self.active]
        distance2 = (
            self.source_norm2[: self.size]
            - 2.0 * self.standardized[: self.size].dot(standardized)
            + float(np.square(standardized).sum())
        )
        log_similarity = -0.5 * np.maximum(
            distance2.astype(np.float64), 0.0
        )
        requested_distance2 = np.square(
            self.targets[: self.size] - state[None, :2]
        ).sum(axis=1)
        requested_advance = 1.0 - np.exp(
            -requested_distance2 / (2.0 * self.sigma**2)
        )
        combined_advance = self.advance[: self.size] * requested_advance
        positive = combined_advance > 0.0
        if not positive.any():
            raise RuntimeError("reach bank contains no positive-mass command here")
        log_weight = np.full(self.size, -np.inf, np.float64)
        log_weight[positive] = (
            log_similarity[positive] + np.log(combined_advance[positive])
        )
        maximum = float(np.max(log_weight))
        weight = np.exp(log_weight - maximum)
        probability = weight / weight.sum()
        if not np.isfinite(probability).all():
            raise RuntimeError("reach bank probabilities are invalid")
        return probability

    def sample(
        self, state: np.ndarray, rng: np.random.Generator,
    ) -> tuple[np.ndarray, int]:
        probability = self.probabilities(state)
        index = int(rng.choice(len(probability), p=probability))
        return self.targets[index].copy(), index

    def online_rows(self, initial_rows: int) -> tuple[np.ndarray, np.ndarray]:
        initial = int(initial_rows)
        if not 0 <= initial <= self.size:
            raise ValueError("initial reach-bank row count is invalid")
        return (
            self.sources[initial : self.size].copy(),
            self.targets[initial : self.size].copy(),
        )
