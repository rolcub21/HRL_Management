"""Pure contracts for exact hindsight actions in R28."""

from __future__ import annotations

import numpy as np

from ..sequential_executor_r27.core import compose_action


def exact_hindsight_residual(
    executed_action: np.ndarray,
    relabeled_base_action: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Return the unique unclipped residual that exactly replays an action."""
    executed = np.asarray(executed_action, np.float32)
    base = np.asarray(relabeled_base_action, np.float32)
    if executed.shape != base.shape or executed.shape[-1] != 8:
        raise ValueError("R28 hindsight actions do not align")
    residual = executed - base
    tolerance = 8.0 * np.finfo(np.float32).eps
    if float(np.max(np.abs(residual))) > 2.0 + tolerance:
        raise RuntimeError("R28 exact hindsight residual exceeds its derived range")
    reconstructed = compose_action(base, residual)
    error = float(np.max(np.abs(reconstructed - executed)))
    if error > tolerance:
        raise RuntimeError(f"R28 hindsight action reconstruction failed: {error}")
    return residual.astype(np.float32), error


__all__ = ["exact_hindsight_residual"]
