#!/usr/bin/env python3
"""Train the R27 SAC residual on sequential command-boundary returns."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import platform
import time

import gymnasium as gym
from gymnasium import spaces
import gymnasium_robotics
import numpy as np
import stable_baselines3
from stable_baselines3 import SAC
import torch
from torch import nn

from ..audit_executor import torso_measurements
from ..outcome_executor_r24.core import atomic_json
from ..outcome_executor_r24.environment import OutcomeCommandEnv
from ..outcome_executor_r24.train import replay_path, state_path
from .core import (
    FrozenCRLActor,
    RecordedTransitionBank,
    actual_stage_targets,
    boundary_reward,
    compose_action,
    policy_observation,
    sha256,
    stage_for_checkpoint,
)


CHECKPOINT_NAME = "SequentialResidualOGBenchAntMazeLarge"


class InterfaceEnv(gym.Env):
    def __init__(self):
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(32,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(8,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(32, np.float32), {}

    def step(self, action):
        raise RuntimeError("R27 collects from explicit chained environments")


@dataclass
class Trace:
    source: np.ndarray
    target: np.ndarray
    before: list[np.ndarray]
    after: list[np.ndarray]
    residual_replay_action: list[np.ndarray]
    endpoint: np.ndarray
    minimum_uprightness: float


def select_targets(bank: RecordedTransitionBank, states: np.ndarray) -> np.ndarray:
    return bank.sample_many(states)


def frozen_actions(
    actor: FrozenCRLActor,
    native: np.ndarray,
    targets: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    with torch.no_grad():
        result = actor(
            torch.as_tensor(native, dtype=torch.float32, device=device),
            torch.as_tensor(targets, dtype=torch.float32, device=device),
        )
    return result.cpu().numpy().astype(np.float32)


def zero_residual_head(model: SAC) -> None:
    linears = [module for module in model.actor.mu.modules() if isinstance(module, nn.Linear)]
    if not linears:
        raise RuntimeError("R27 could not find the SAC residual mean head")
    nn.init.zeros_(linears[-1].weight)
    nn.init.zeros_(linears[-1].bias)


def add_trace(
    model: SAC,
    trace: Trace,
    next_target: np.ndarray | None,
    command_steps: int,
    sigma: float,
    final_sequence_command: bool,
) -> tuple[float, int]:
    """Add original and exact current-command hindsight copies."""
    arrival = boundary_reward(trace.endpoint, trace.target, sigma)
    assert model.replay_buffer is not None
    copies = ((trace.target, arrival), (trace.endpoint, 1.0))
    for target, terminal_reward in copies:
        for step, (native, next_native, action) in enumerate(
            zip(trace.before, trace.after, trace.residual_replay_action)
        ):
            boundary = step == command_steps - 1
            observation = policy_observation(native, target, command_steps - step, command_steps)
            if boundary and not final_sequence_command:
                if next_target is None:
                    raise RuntimeError("R27 continuation boundary has no next goal")
                next_observation = policy_observation(
                    next_native, next_target, command_steps, command_steps
                )
            else:
                next_observation = policy_observation(
                    next_native, target, command_steps - step - 1, command_steps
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
    protocol = json.loads(args.protocol.read_text())
    sigma_record = json.loads(args.sigma_freeze.read_text())
    stage_index, sequence_commands = stage_for_checkpoint(protocol, args.requested_target_steps)
    actual_targets = actual_stage_targets(protocol)
    actual_target = actual_targets[stage_index]
    prior_actual = 0 if stage_index == 0 else actual_targets[stage_index - 1]
    command_steps = int(protocol["objective"]["command_duration_primitive_steps"])
    physical_steps = command_steps * sequence_commands
    learner = protocol["learner"]
    n_envs = int(learner["parallel_environments"])
    sigma = float(sigma_record["landing_sigma_m"])
    seed = int(learner["training_seed"])
    output = args.output.resolve()
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    maximum_online = actual_targets[-1] // command_steps
    bank = RecordedTransitionBank(args.training_bank, maximum_online)
    initial_rows = len(bank.sources)
    reset_xy = bank.reset_xy

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    base_actor = FrozenCRLActor(args.base_actor).to(device)
    base_error = base_actor.verify_reference()
    interface = InterfaceEnv()
    rng = np.random.default_rng(seed)
    counters = {
        "commands": 0,
        "arrivals": 0.0,
        "hindsight_copies": 0,
        "replay_transitions": 0,
        "gradient_updates": 0,
        "physical_batches": 0,
        "inverted_sequences": 0,
    }
    resumed_from = None
    started = time.time()
    if args.resume_checkpoint is None:
        if stage_index != 0:
            raise RuntimeError("R27 later curriculum stages require explicit resume")
        model = SAC(
            "MlpPolicy", interface, seed=seed, verbose=1,
            batch_size=int(learner["batch_size"]),
            buffer_size=int(learner["buffer_size"]),
            ent_coef=learner["ent_coef"],
            gamma=float(protocol["objective"]["primitive_discount"]),
            gradient_steps=1,
            learning_rate=float(learner["learning_rate"]),
            learning_starts=int(learner["learning_starts_environment_steps"]),
            policy_kwargs={"net_arch": [256] * 4, "activation_fn": nn.ReLU},
            tau=float(learner["target_tau"]), train_freq=1,
            use_sde=bool(learner["use_sde"]),
            tensorboard_log=str(output / "tensorboard"), device=args.device,
        )
        zero_residual_head(model)
        remaining = actual_target
        reset_num_timesteps = True
    else:
        if stage_index == 0:
            raise RuntimeError("R27 first stage cannot resume")
        checkpoint = args.resume_checkpoint.resolve()
        replay = replay_path(checkpoint)
        collector = state_path(checkpoint)
        if not checkpoint.is_file() or not replay.is_file() or not collector.is_file():
            raise FileNotFoundError("R27 resume requires model, replay, and collector")
        model = SAC.load(str(checkpoint), env=interface, device=args.device,
                         tensorboard_log=str(output / "tensorboard"))
        model.load_replay_buffer(str(replay))
        state = torch.load(collector, map_location="cpu", weights_only=False)
        if state["protocol_sha256"] != sha256(args.protocol):
            raise RuntimeError("R27 resume belongs to another protocol")
        if int(model.num_timesteps) != prior_actual:
            raise RuntimeError("R27 resume is not the immediately preceding stage")
        bank.add_many(
            np.asarray(state["online_sources"], np.float32),
            np.asarray(state["online_targets"], np.float32),
        )
        rng.bit_generator.state = state["numpy_rng_state"]
        torch.set_rng_state(state["torch_rng_state"])
        if torch.cuda.is_available() and state["cuda_rng_state"] is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng_state"])
        counters.update(state["counters"])
        resumed_from = str(checkpoint)
        remaining = actual_target - prior_actual
        reset_num_timesteps = False

    scheduled, _callback = model._setup_learn(
        total_timesteps=remaining,
        reset_num_timesteps=reset_num_timesteps,
        tb_log_name="r27_sequential_executor",
    )
    if scheduled != actual_target:
        raise RuntimeError("R27 SB3 schedule differs from the frozen stage target")
    environments = [OutcomeCommandEnv(reset_xy, command_steps, physical_steps) for _ in range(n_envs)]
    learning_starts = int(learner["learning_starts_environment_steps"])
    batch_size = int(learner["batch_size"])
    gradient_debt = 0
    try:
        while model.num_timesteps < actual_target:
            batch_index = int(counters["physical_batches"])
            for env_index, environment in enumerate(environments):
                environment.reset(seed=seed + batch_index * n_envs + env_index)
            targets = select_targets(
                bank, np.asarray([env.native_observation for env in environments])
            )
            for env, target in zip(environments, targets):
                env.set_goal(target)
            traces: list[list[Trace]] = [[] for _ in environments]
            sequence_inverted = np.zeros(n_envs, bool)
            for command_index in range(sequence_commands):
                sources = np.asarray([env.native_observation for env in environments])
                before = [[] for _ in environments]
                after = [[] for _ in environments]
                residual_replay = [[] for _ in environments]
                minimum = np.asarray([torso_measurements(env.native)[0] for env in environments])
                for primitive in range(command_steps):
                    native = np.asarray([env.native_observation for env in environments])
                    observations = np.asarray([
                        policy_observation(state, target, command_steps - primitive, command_steps)
                        for state, target in zip(native, targets)
                    ], np.float32)
                    if model.num_timesteps < learning_starts:
                        residual = np.zeros((n_envs, 8), np.float32)
                    else:
                        residual, _ = model.predict(observations, deterministic=False)
                        residual = np.asarray(residual, np.float32)
                    scaled_residual = model.policy.scale_action(residual)
                    base = frozen_actions(base_actor, native, targets, device)
                    actual = compose_action(base, residual)
                    for index, environment in enumerate(environments):
                        old = environment.native_observation
                        _next, terminated, truncated, _info = environment.step_command(
                            actual[index], targets[index], command_steps - primitive - 1
                        )
                        new = environment.native_observation
                        before[index].append(old)
                        after[index].append(new)
                        residual_replay[index].append(scaled_residual[index].copy())
                        minimum[index] = min(minimum[index], torso_measurements(environment.native)[0])
                        expected_end = command_index == sequence_commands - 1 and primitive == command_steps - 1
                        if (terminated or truncated) != expected_end:
                            raise RuntimeError("R27 environment ended outside its frozen sequence")
                    model.num_timesteps += n_envs
                    if model.num_timesteps > learning_starts:
                        gradient_debt += 1
                endpoints = np.asarray([env.native_observation[:2] for env in environments])
                for index in range(n_envs):
                    traces[index].append(Trace(
                        source=sources[index].copy(), target=targets[index].copy(),
                        before=before[index], after=after[index],
                        residual_replay_action=residual_replay[index],
                        endpoint=endpoints[index].copy(),
                        minimum_uprightness=float(minimum[index]),
                    ))
                sequence_inverted |= minimum <= 0.0
                bank.add_many(sources, endpoints)
                if command_index < sequence_commands - 1:
                    targets = select_targets(
                        bank, np.asarray([env.native_observation for env in environments])
                    )
                    for env, target in zip(environments, targets):
                        env.set_goal(target)

            for env_traces in traces:
                for command_index, trace in enumerate(env_traces):
                    final = command_index == sequence_commands - 1
                    next_target = None if final else env_traces[command_index + 1].target
                    arrival, inserted = add_trace(
                        model, trace, next_target, command_steps, sigma, final
                    )
                    counters["commands"] += 1
                    counters["arrivals"] += arrival
                    counters["hindsight_copies"] += 1
                    counters["replay_transitions"] += inserted
            counters["inverted_sequences"] += int(sequence_inverted.sum())
            counters["physical_batches"] += 1
            if gradient_debt and model.replay_buffer is not None and model.replay_buffer.size() >= batch_size:
                model._update_current_progress_remaining(model.num_timesteps, actual_target)
                model.train(gradient_steps=gradient_debt, batch_size=batch_size)
                counters["gradient_updates"] += gradient_debt
                gradient_debt = 0
            print(
                f"R27 stage={stage_index + 1}/5 H={sequence_commands} "
                f"steps={model.num_timesteps}/{actual_target} "
                f"arrival={counters['arrivals'] / max(counters['commands'], 1):.4f}",
                flush=True,
            )
        if gradient_debt:
            model._update_current_progress_remaining(model.num_timesteps, actual_target)
            model.train(gradient_steps=gradient_debt, batch_size=batch_size)
            counters["gradient_updates"] += gradient_debt
        checkpoint = checkpoints / f"{CHECKPOINT_NAME}_{model.num_timesteps}_steps.zip"
        replay = replay_path(checkpoint)
        collector = state_path(checkpoint)
        model.save(str(checkpoint))
        model.save_replay_buffer(str(replay))
        online_sources, online_targets = bank.online_rows()
        torch.save({
            "protocol_sha256": sha256(args.protocol),
            "training_bank_sha256": sha256(args.training_bank),
            "base_actor_sha256": sha256(args.base_actor),
            "online_sources": online_sources,
            "online_targets": online_targets,
            "numpy_rng_state": rng.bit_generator.state,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "counters": counters,
        }, collector)
        summary = {
            "schema_version": 1,
            "protocol_id": protocol["protocol_id"],
            "protocol_sha256": sha256(args.protocol),
            "claim_level": protocol["claim_level"],
            "curriculum_stage_index": stage_index,
            "sequence_commands": sequence_commands,
            "requested_cumulative_environment_steps": args.requested_target_steps,
            "actual_cumulative_environment_steps": int(model.num_timesteps),
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256(checkpoint),
            "replay_buffer": str(replay),
            "replay_buffer_sha256": sha256(replay),
            "collector_state": str(collector),
            "collector_state_sha256": sha256(collector),
            "base_actor": str(args.base_actor.resolve()),
            "base_actor_sha256": sha256(args.base_actor),
            "base_actor_max_abs_reference_error": base_error,
            "sigma_freeze": str(args.sigma_freeze.resolve()),
            "sigma_freeze_sha256": sha256(args.sigma_freeze),
            "landing_sigma_m": sigma,
            "resumed_from": resumed_from,
            "initial_empirical_reach_pairs": initial_rows,
            "online_empirical_reach_pairs": len(online_sources),
            "command_arrival_rate": counters["arrivals"] / max(counters["commands"], 1),
            "counters": counters,
            "primitive_discount": float(protocol["objective"]["primitive_discount"]),
            "algorithm": protocol["learner"]["algorithm"],
            "stable_baselines3_version": stable_baselines3.__version__,
            "torch_version": torch.__version__,
            "gymnasium_version": gym.__version__,
            "gymnasium_robotics_version": gymnasium_robotics.__version__,
            "platform": platform.platform(),
            "wall_clock_seconds_this_invocation": time.time() - started,
            "executor_training_reward_used": True,
            "task_reward_used": False,
            "native_task_rows_accessed": False,
            "native_evaluation_panel_accessed": False,
        }
        summary_path = output / f"training_summary_{model.num_timesteps}_steps.json"
        atomic_json(summary_path, summary)
        print(json.dumps(summary, indent=2, sort_keys=True))
    finally:
        for environment in environments:
            environment.close()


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
