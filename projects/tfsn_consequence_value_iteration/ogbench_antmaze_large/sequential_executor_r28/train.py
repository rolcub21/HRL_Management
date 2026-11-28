#!/usr/bin/env python3
"""Run R27 with exact goal-relative residuals for hindsight replay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch

from ..outcome_executor_r24.core import atomic_json, policy_observation
from ..sequential_executor_r27 import train as r27
from ..sequential_executor_r27.core import FrozenCRLActor, actual_stage_targets
from .core import exact_hindsight_residual


CHECKPOINT_NAME = "SequentialExactHERResidualOGBenchAntMazeLarge"
_ACTOR: FrozenCRLActor | None = None
_DEVICE: torch.device | None = None
_MAX_RECONSTRUCTION_ERROR = 0.0


class InterfaceEnv(gym.Env):
    """SB3 interface whose derived residual range covers every action pair."""

    def __init__(self):
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(32,), dtype=np.float32
        )
        self.action_space = spaces.Box(-2.0, 2.0, shape=(8,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(32, np.float32), {}

    def step(self, action):
        raise RuntimeError("R28 collects from explicit chained environments")


def _base_actions(native: np.ndarray, target: np.ndarray) -> np.ndarray:
    if _ACTOR is None or _DEVICE is None:
        raise RuntimeError("R28 frozen base actor is not initialized")
    targets = np.broadcast_to(
        np.asarray(target, np.float32).reshape(1, 2), (len(native), 2)
    )
    return r27.frozen_actions(_ACTOR, native, targets, _DEVICE)


def add_trace(
    model,
    trace,
    next_target: np.ndarray | None,
    command_steps: int,
    sigma: float,
    final_sequence_command: bool,
) -> tuple[float, int]:
    """Insert original and action-consistent hindsight transitions."""
    global _MAX_RECONSTRUCTION_ERROR
    arrival = r27.boundary_reward(trace.endpoint, trace.target, sigma)
    assert model.replay_buffer is not None
    native = np.asarray(trace.before, np.float32)
    original_scaled = np.asarray(trace.residual_replay_action, np.float32)
    original_residual = model.policy.unscale_action(original_scaled)
    original_base = _base_actions(native, trace.target)
    executed = r27.compose_action(original_base, original_residual)
    hindsight_base = _base_actions(native, trace.endpoint)
    hindsight_residual, error = exact_hindsight_residual(executed, hindsight_base)
    _MAX_RECONSTRUCTION_ERROR = max(_MAX_RECONSTRUCTION_ERROR, error)
    hindsight_scaled = model.policy.scale_action(hindsight_residual)
    if float(np.max(np.abs(hindsight_scaled))) > 1.0 + 1e-6:
        raise RuntimeError("R28 scaled hindsight residual left the replay range")
    copies = (
        (trace.target, arrival, original_scaled),
        (trace.endpoint, 1.0, hindsight_scaled),
    )
    for target, terminal_reward, actions in copies:
        for step, (state, next_state, action) in enumerate(
            zip(trace.before, trace.after, actions)
        ):
            boundary = step == command_steps - 1
            observation = policy_observation(
                state, target, command_steps - step, command_steps
            )
            if boundary and not final_sequence_command:
                if next_target is None:
                    raise RuntimeError("R28 continuation boundary has no next goal")
                next_observation = policy_observation(
                    next_state, next_target, command_steps, command_steps
                )
            else:
                next_observation = policy_observation(
                    next_state, target, command_steps - step - 1, command_steps
                )
            model.replay_buffer.add(
                observation[None],
                next_observation[None],
                np.asarray(action, np.float32).reshape(1, 8),
                np.asarray([terminal_reward if boundary else 0.0], np.float32),
                np.asarray([bool(boundary and final_sequence_command)], np.float32),
                [{}],
            )
    return arrival, 2 * command_steps


def run(args: argparse.Namespace) -> None:
    global _ACTOR, _DEVICE, _MAX_RECONSTRUCTION_ERROR
    _DEVICE = torch.device(args.device if torch.cuda.is_available() else "cpu")
    _ACTOR = FrozenCRLActor(args.base_actor).to(_DEVICE)
    _ACTOR.verify_reference()
    _MAX_RECONSTRUCTION_ERROR = 0.0
    r27.InterfaceEnv = InterfaceEnv
    r27.CHECKPOINT_NAME = CHECKPOINT_NAME
    r27.add_trace = add_trace
    r27.run(args)

    protocol = json.loads(args.protocol.read_text())
    stage_index, _commands = r27.stage_for_checkpoint(
        protocol, args.requested_target_steps
    )
    actual_target = actual_stage_targets(protocol)[stage_index]
    summary_path = args.output.resolve() / f"training_summary_{actual_target}_steps.json"
    summary = json.loads(summary_path.read_text())
    summary["hindsight_action_rule"] = (
        "executed_action_minus_frozen_CRL_base_under_relabeled_goal"
    )
    summary["hindsight_action_reconstruction_max_abs_error"] = (
        _MAX_RECONSTRUCTION_ERROR
    )
    summary["residual_action_range"] = [-2.0, 2.0]
    atomic_json(summary_path, summary)
    print(json.dumps({
        "summary": str(summary_path),
        "hindsight_action_reconstruction_max_abs_error": _MAX_RECONSTRUCTION_ERROR,
        "passed": _MAX_RECONSTRUCTION_ERROR <= 8.0 * np.finfo(np.float32).eps,
    }, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--sigma-freeze", type=Path, required=True)
    parser.add_argument("--training-bank", type=Path, required=True)
    parser.add_argument("--base-actor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--requested-target-steps", type=int, required=True)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--device", default="cuda")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
