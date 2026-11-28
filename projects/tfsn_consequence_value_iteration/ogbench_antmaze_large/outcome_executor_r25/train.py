#!/usr/bin/env python3
"""Train R25: R24 plus policy-invariant potential-based shaping."""

from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC

from ..outcome_executor_r24 import train as r24
from ..outcome_executor_r24.core import command_outcome, policy_observation


CHECKPOINT_NAME = "PotentialShapedOGBenchAntMazeLarge"
CommandTrace = r24.CommandTrace


def potential(native: np.ndarray, target: np.ndarray, sigma: float) -> float:
    """The frozen R25 potential in the executor's XY goal space."""
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise ValueError("R25 sigma must be finite and positive")
    error = np.asarray(native, np.float64)[:2] - np.asarray(target, np.float64)
    return -float(np.linalg.norm(error) / sigma)


def potential_shaping_rewards(
    native_before: list[np.ndarray],
    native_after: list[np.ndarray],
    target: np.ndarray,
    sigma: float,
    gamma: float,
) -> np.ndarray:
    """Return F=gamma*Phi(next)-Phi(now), with Phi(terminal)=0."""
    if len(native_before) != len(native_after) or not native_before:
        raise ValueError("R25 shaping requires aligned nonempty command traces")
    if not 0.0 < gamma <= 1.0:
        raise ValueError("R25 gamma must lie in (0, 1]")
    rewards = np.empty(len(native_before), np.float64)
    final = len(native_before) - 1
    for step, (current, successor) in enumerate(zip(native_before, native_after)):
        current_potential = potential(current, target, sigma)
        successor_potential = (
            0.0 if step == final else potential(successor, target, sigma)
        )
        rewards[step] = gamma * successor_potential - current_potential
    return rewards


def add_trace_to_replay(
    model: SAC,
    trace: CommandTrace,
    sigma: float,
    next_displacement: float,
    command_steps: int,
    *,
    gamma: float,
) -> tuple[float, float, float]:
    """Write R24's two copies with R25 shaping and unchanged terminal labels."""
    arrival, mobility, outcome = command_outcome(
        trace.endpoint_error, next_displacement, sigma
    )
    targets = [(trace.endpoint, mobility)]
    if trace.original_target_valid:
        targets.insert(0, (trace.target, outcome))
    assert model.replay_buffer is not None
    for target, terminal_outcome in targets:
        shaping = potential_shaping_rewards(
            trace.native_before,
            trace.native_after,
            target,
            sigma,
            gamma,
        )
        for step, (native, next_native, action) in enumerate(
            zip(trace.native_before, trace.native_after, trace.replay_action)
        ):
            remaining = command_steps - step
            observation = policy_observation(
                native, target, remaining, command_steps
            )
            next_observation = policy_observation(
                next_native, target, remaining - 1, command_steps
            )
            terminal = step == command_steps - 1
            reward = float(shaping[step] + (terminal_outcome if terminal else 0.0))
            model.replay_buffer.add(
                observation[None],
                next_observation[None],
                np.asarray(action, np.float32).reshape(1, 8),
                np.asarray([reward], np.float32),
                np.asarray([terminal], np.float32),
                [{}],
            )
    return arrival, mobility, outcome


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--sigma-freeze", type=Path, required=True)
    parser.add_argument("--training-bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--requested-target-steps", type=int, required=True)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    gamma = float(protocol["sac_configuration"]["gamma"])
    shaping = protocol["potential_based_shaping"]
    if gamma != float(shaping["discount"]):
        raise RuntimeError("R25 shaping discount differs from the SAC discount")
    r24.run_training(
        args,
        trace_writer=partial(add_trace_to_replay, gamma=gamma),
        checkpoint_name=CHECKPOINT_NAME,
        summary_algorithm=(
            "Stable_Baselines3_SAC_delayed_command_outcome_replay_"
            "with_potential_based_shaping"
        ),
        revision_label="R25",
        tensorboard_name="r25_potential_shaped_executor",
    )


if __name__ == "__main__":
    main()
