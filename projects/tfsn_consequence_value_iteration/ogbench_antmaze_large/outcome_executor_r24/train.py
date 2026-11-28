#!/usr/bin/env python3
"""Train R24 with delayed command outcomes and exact hindsight copies."""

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
import torch.nn as nn

from .core import (
    EmpiricalReachBank,
    actual_checkpoint_steps,
    atomic_json,
    command_outcome,
    policy_observation,
    sha256,
)
from .environment import OutcomeCommandEnv


CHECKPOINT_NAME = "OutcomeAlignedOGBenchAntMazeLarge"


class InterfaceEnv(gym.Env):
    """Spaces-only environment used to construct SB3's policy and replay."""

    def __init__(self) -> None:
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(32,), dtype=np.float32
        )
        self.action_space = spaces.Box(-1.0, 1.0, shape=(8,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(32, np.float32), {}

    def step(self, action):
        raise RuntimeError("R24 collects directly from its chained environments")


@dataclass
class CommandTrace:
    source: np.ndarray
    target: np.ndarray
    native_before: list[np.ndarray]
    native_after: list[np.ndarray]
    replay_action: list[np.ndarray]
    endpoint: np.ndarray
    endpoint_error: float
    displacement: float
    original_target_valid: bool = True


def replay_path(checkpoint: Path) -> Path:
    return checkpoint.with_name(checkpoint.stem + "_replay_buffer.pkl")


def state_path(checkpoint: Path) -> Path:
    return checkpoint.with_name(checkpoint.stem + "_collector.pt")


def add_trace_to_replay(
    model: SAC,
    trace: CommandTrace,
    sigma: float,
    next_displacement: float,
    command_steps: int,
) -> tuple[float, float, float]:
    arrival, mobility, outcome = command_outcome(
        trace.endpoint_error, next_displacement, sigma
    )
    targets = [(trace.endpoint, mobility)]
    if trace.original_target_valid:
        targets.insert(0, (trace.target, outcome))
    assert model.replay_buffer is not None
    for target, terminal_reward in targets:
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
            reward = float(terminal_reward if terminal else 0.0)
            model.replay_buffer.add(
                observation[None],
                next_observation[None],
                np.asarray(action, np.float32).reshape(1, 8),
                np.asarray([reward], np.float32),
                np.asarray([terminal], np.float32),
                [{}],
            )
    return arrival, mobility, outcome


def sample_actions(
    model: SAC,
    observations: np.ndarray,
    rng: np.random.Generator,
    learning_starts: int,
) -> tuple[np.ndarray, np.ndarray]:
    if model.num_timesteps < learning_starts:
        actions = rng.uniform(
            model.action_space.low,
            model.action_space.high,
            size=(len(observations), *model.action_space.shape),
        ).astype(np.float32)
        replay = model.policy.scale_action(actions)
        return actions, np.asarray(replay, np.float32)
    deterministic_action, _ = model.predict(observations, deterministic=False)
    scaled = model.policy.scale_action(np.asarray(deterministic_action, np.float32))
    scaled = np.clip(scaled + rng.normal(0.0, 0.3, scaled.shape), -1.0, 1.0)
    actions = model.policy.unscale_action(scaled)
    return np.asarray(actions, np.float32), np.asarray(scaled, np.float32)


def select_targets(
    bank: EmpiricalReachBank,
    states: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    targets: list[np.ndarray] = []
    valid: list[bool] = []
    for state in np.asarray(states, np.float32):
        try:
            target, _index = bank.sample(state, rng)
        except RuntimeError as error:
            if "no executed command pair" not in str(error) and "no positive-mass command" not in str(error):
                raise
            target = state[:2].copy()
            valid.append(False)
        else:
            valid.append(True)
        targets.append(target)
    return np.asarray(targets, np.float32), np.asarray(valid, bool)


def load_initial_bank(path: Path, sigma: float, capacity: int) -> tuple[EmpiricalReachBank, int, np.ndarray]:
    with np.load(path, allow_pickle=False) as stored:
        source = np.asarray(stored["source_observation"], np.float32)
        target = np.asarray(stored["target_xy"], np.float32)
        reset = np.asarray(stored["reset_xy"], np.float32)
        mean = np.asarray(stored["source_mean"], np.float32)
        scale = np.asarray(stored["source_scale"], np.float32)
    bank = EmpiricalReachBank(
        source, target, sigma, mean, scale, capacity=capacity
    )
    return bank, len(source), reset


def run_training(
    args: argparse.Namespace,
    *,
    trace_writer=add_trace_to_replay,
    checkpoint_name: str = CHECKPOINT_NAME,
    summary_algorithm: str = "Stable_Baselines3_SAC_delayed_command_outcome_replay",
    revision_label: str = "R24",
    tensorboard_name: str = "r24_outcome_aligned_executor",
) -> None:
    """Run the frozen collector with an explicitly supplied replay transform."""
    _run_training_body(
        args,
        trace_writer=trace_writer,
        checkpoint_name=checkpoint_name,
        summary_algorithm=summary_algorithm,
        revision_label=revision_label,
        tensorboard_name=tensorboard_name,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--sigma-freeze", type=Path, required=True)
    parser.add_argument("--training-bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--requested-target-steps", type=int, required=True)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--device", default="cuda")
    run_training(parser.parse_args())


def _run_training_body(
    args: argparse.Namespace,
    *,
    trace_writer,
    checkpoint_name: str,
    summary_algorithm: str,
    revision_label: str,
    tensorboard_name: str,
) -> None:
    protocol = json.loads(args.protocol.read_text())
    sigma_record = json.loads(args.sigma_freeze.read_text())
    requested_gates = protocol["checkpoints"]["requested_environment_steps"]
    if args.requested_target_steps not in requested_gates:
        raise ValueError(f"requested target is not an {revision_label} checkpoint gate")
    training = protocol["training"]
    sac = protocol["sac_configuration"]
    command_steps = int(training["command_duration_primitive_steps"])
    physical_steps = int(training["physical_episode_primitive_steps"])
    n_envs = int(sac["parallel_environments"])
    actual_target = actual_checkpoint_steps(
        args.requested_target_steps, n_envs, physical_steps
    )
    sigma = float(sigma_record["landing_sigma_m"])
    maximum_online = actual_checkpoint_steps(
        max(requested_gates), n_envs, physical_steps
    ) // command_steps
    with np.load(args.training_bank, allow_pickle=False) as stored:
        initial_rows = len(stored["source_observation"])
    bank, initial_rows_check, reset_xy = load_initial_bank(
        args.training_bank, sigma, initial_rows + maximum_online
    )
    if initial_rows != initial_rows_check:
        raise RuntimeError(f"{revision_label} initial reach bank changed while loading")

    output = args.output.resolve()
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    interface = InterfaceEnv()
    seed = int(training["training_seed"])
    rng = np.random.default_rng(seed)
    resumed_from = None
    counters = {
        "labeled_commands": 0,
        "commanded_labeled_commands": 0,
        "bootstrap_hindsight_commands": 0,
        "censored_commands": 0,
        "arrival_labels": 0.0,
        "mobility_labels": 0.0,
        "positive_outcomes": 0.0,
        "gradient_updates": 0,
        "physical_batches": 0,
    }
    started = time.time()
    if args.resume_checkpoint is None:
        if any(checkpoints.glob(f"{checkpoint_name}_*_steps.zip")):
            raise FileExistsError(
                f"{revision_label} checkpoints exist; explicit resume is required"
            )
        model = SAC(
            "MlpPolicy",
            interface,
            seed=seed,
            verbose=1,
            batch_size=int(sac["batch_size"]),
            buffer_size=int(sac["buffer_size"]),
            ent_coef=sac["ent_coef"],
            gamma=float(sac["gamma"]),
            gradient_steps=1,
            learning_rate=float(sac["learning_rate"]),
            learning_starts=int(sac["learning_starts_environment_steps"]),
            policy_kwargs={"net_arch": [256] * 4, "activation_fn": nn.ReLU},
            tau=float(sac["tau"]),
            train_freq=1,
            use_sde=bool(sac["use_sde"]),
            tensorboard_log=str(output / "tensorboard"),
            device=args.device,
        )
        remaining_for_setup = actual_target
        reset_num_timesteps = True
    else:
        checkpoint = args.resume_checkpoint.resolve()
        replay = replay_path(checkpoint)
        collector = state_path(checkpoint)
        if not checkpoint.is_file() or not replay.is_file() or not collector.is_file():
            raise FileNotFoundError(
                f"{revision_label} resume requires model, replay, and collector"
            )
        model = SAC.load(
            str(checkpoint), env=interface, device=args.device,
            tensorboard_log=str(output / "tensorboard")
        )
        model.load_replay_buffer(str(replay))
        state = torch.load(collector, map_location="cpu", weights_only=False)
        if state["protocol_sha256"] != sha256(args.protocol):
            raise RuntimeError(f"{revision_label} collector belongs to another protocol")
        if state["training_bank_sha256"] != sha256(args.training_bank):
            raise RuntimeError(
                f"{revision_label} collector uses another initial reach bank"
            )
        online_sources = np.asarray(state["online_sources"], np.float32)
        online_targets = np.asarray(state["online_targets"], np.float32)
        bank.add_many(online_sources, online_targets)
        rng.bit_generator.state = state["numpy_rng_state"]
        torch.set_rng_state(state["torch_rng_state"])
        if torch.cuda.is_available() and state["cuda_rng_state"] is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng_state"])
        counters.update(state["counters"])
        resumed_from = str(checkpoint)
        remaining_for_setup = actual_target - int(model.num_timesteps)
        reset_num_timesteps = False
        if remaining_for_setup <= 0:
            raise ValueError(
                f"resume checkpoint already reached this {revision_label} gate"
            )
    total_for_schedule, _callback = model._setup_learn(
        total_timesteps=remaining_for_setup,
        reset_num_timesteps=reset_num_timesteps,
        tb_log_name=tensorboard_name,
    )
    if total_for_schedule != actual_target:
        raise RuntimeError(
            f"SB3 timestep schedule does not match the {revision_label} target"
        )

    environments = [
        OutcomeCommandEnv(reset_xy, command_steps, physical_steps)
        for _ in range(n_envs)
    ]
    learning_starts = int(sac["learning_starts_environment_steps"])
    batch_size = int(sac["batch_size"])
    commands_per_episode = physical_steps // command_steps
    gradient_debt = 0
    try:
        while model.num_timesteps < actual_target:
            batch_index = int(counters["physical_batches"])
            for env_index, environment in enumerate(environments):
                environment.reset(seed=seed + batch_index * n_envs + env_index)
            states = np.asarray(
                [environment.native_observation for environment in environments]
            )
            targets, target_valid = select_targets(bank, states, rng)
            for environment, target in zip(environments, targets):
                environment.set_goal(target)
            pending: list[CommandTrace] | None = None
            for command_index in range(commands_per_episode):
                sources = np.asarray(
                    [environment.native_observation for environment in environments]
                )
                before: list[list[np.ndarray]] = [[] for _ in environments]
                after: list[list[np.ndarray]] = [[] for _ in environments]
                replay_actions: list[list[np.ndarray]] = [[] for _ in environments]
                for primitive in range(command_steps):
                    remaining = command_steps - primitive
                    observations = np.asarray(
                        [
                            policy_observation(state, target, remaining, command_steps)
                            for state, target in zip(
                                [env.native_observation for env in environments], targets
                            )
                        ],
                        np.float32,
                    )
                    actions, scaled_actions = sample_actions(
                        model, observations, rng, learning_starts
                    )
                    for unsupported in np.flatnonzero(~target_valid):
                        action = rng.uniform(
                            model.action_space.low, model.action_space.high
                        ).astype(np.float32)
                        actions[unsupported] = action
                        scaled_actions[unsupported] = model.policy.scale_action(action)
                    for index, environment in enumerate(environments):
                        native_before = environment.native_observation
                        _next, terminated, truncated, _info = environment.step_command(
                            actions[index], targets[index], remaining - 1
                        )
                        native_after = environment.native_observation
                        before[index].append(native_before)
                        after[index].append(native_after)
                        replay_actions[index].append(scaled_actions[index].copy())
                        expected_end = (
                            command_index == commands_per_episode - 1
                            and primitive == command_steps - 1
                        )
                        if (terminated or truncated) != expected_end:
                            raise RuntimeError(
                                f"{revision_label} environment ended outside the physical contract"
                            )
                    model.num_timesteps += n_envs
                    if model.num_timesteps > learning_starts:
                        gradient_debt += 1
                endpoints = np.asarray(
                    [environment.native_observation[:2] for environment in environments]
                )
                traces = [
                    CommandTrace(
                        source=sources[index].copy(),
                        target=targets[index].copy(),
                        native_before=before[index],
                        native_after=after[index],
                        replay_action=replay_actions[index],
                        endpoint=endpoints[index].copy(),
                        endpoint_error=float(
                            np.linalg.norm(endpoints[index] - targets[index])
                        ),
                        displacement=float(
                            np.linalg.norm(endpoints[index] - sources[index, :2])
                        ),
                        original_target_valid=bool(target_valid[index]),
                    )
                    for index in range(n_envs)
                ]
                if pending is not None:
                    for previous, current in zip(pending, traces):
                        arrival, mobility, outcome = trace_writer(
                            model,
                            previous,
                            sigma,
                            current.displacement,
                            command_steps,
                        )
                        counters["labeled_commands"] += 1
                        counters["mobility_labels"] += mobility
                        if previous.original_target_valid:
                            counters["commanded_labeled_commands"] += 1
                            counters["arrival_labels"] += arrival
                            counters["positive_outcomes"] += outcome
                        else:
                            counters["bootstrap_hindsight_commands"] += 1
                bank.add_many(sources, endpoints)
                pending = traces
                if (
                    gradient_debt
                    and model.replay_buffer is not None
                    and model.replay_buffer.size() >= batch_size
                ):
                    model._update_current_progress_remaining(
                        model.num_timesteps, actual_target
                    )
                    model.train(gradient_steps=gradient_debt, batch_size=batch_size)
                    counters["gradient_updates"] += gradient_debt
                    gradient_debt = 0
                if command_index < commands_per_episode - 1:
                    targets, target_valid = select_targets(
                        bank,
                        np.asarray(
                            [environment.native_observation for environment in environments]
                        ),
                        rng,
                    )
                    for environment, target in zip(environments, targets):
                        environment.set_goal(target)
            counters["censored_commands"] += n_envs
            counters["physical_batches"] += 1
            print(
                f"{revision_label} steps={model.num_timesteps}/{actual_target} "
                f"labeled={counters['labeled_commands']} "
                f"positive={counters['positive_outcomes']}",
                flush=True,
            )
        if gradient_debt:
            model._update_current_progress_remaining(model.num_timesteps, actual_target)
            model.train(gradient_steps=gradient_debt, batch_size=batch_size)
            counters["gradient_updates"] += gradient_debt
            gradient_debt = 0
        checkpoint = checkpoints / f"{checkpoint_name}_{model.num_timesteps}_steps.zip"
        replay = replay_path(checkpoint)
        collector = state_path(checkpoint)
        model.save(str(checkpoint))
        model.save_replay_buffer(str(replay))
        online_sources, online_targets = bank.online_rows(initial_rows)
        torch.save(
            {
                "protocol_sha256": sha256(args.protocol),
                "training_bank_sha256": sha256(args.training_bank),
                "sigma_freeze_sha256": sha256(args.sigma_freeze),
                "online_sources": online_sources,
                "online_targets": online_targets,
                "numpy_rng_state": rng.bit_generator.state,
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": (
                    torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                ),
                "counters": counters,
            },
            collector,
        )
        labeled = max(int(counters["labeled_commands"]), 1)
        commanded = max(int(counters["commanded_labeled_commands"]), 1)
        summary = {
            "schema_version": 1,
            "protocol_id": protocol["protocol_id"],
            "protocol_sha256": sha256(args.protocol),
            "claim_level": protocol["claim_level"],
            "requested_checkpoint_environment_steps": args.requested_target_steps,
            "actual_checkpoint_environment_steps": int(model.num_timesteps),
            "actual_checkpoint_rule": protocol["checkpoints"]["actual_checkpoint_rule"],
            "primitive_training_steps_count_toward_method_budget": True,
            "resumed_from": resumed_from,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256(checkpoint),
            "replay_buffer": str(replay),
            "replay_buffer_sha256": sha256(replay),
            "collector_state": str(collector),
            "collector_state_sha256": sha256(collector),
            "training_bank": str(args.training_bank.resolve()),
            "training_bank_sha256": sha256(args.training_bank),
            "sigma_freeze": str(args.sigma_freeze.resolve()),
            "sigma_freeze_sha256": sha256(args.sigma_freeze),
            "landing_sigma_m": sigma,
            "initial_empirical_reach_pairs": initial_rows,
            "online_empirical_reach_pairs": int(len(online_sources)),
            "labeled_commands": int(counters["labeled_commands"]),
            "commanded_labeled_commands": int(
                counters["commanded_labeled_commands"]
            ),
            "bootstrap_hindsight_commands": int(
                counters["bootstrap_hindsight_commands"]
            ),
            "censored_commands": int(counters["censored_commands"]),
            "arrival_label_rate": float(counters["arrival_labels"] / commanded),
            "continued_mobility_label_rate": float(
                counters["mobility_labels"] / labeled
            ),
            "positive_outcome_rate": float(
                counters["positive_outcomes"] / commanded
            ),
            "gradient_updates": int(counters["gradient_updates"]),
            "training_seed": seed,
            "parallel_environments": n_envs,
            "command_duration_primitive_steps": command_steps,
            "physical_episode_primitive_steps": physical_steps,
            "algorithm": summary_algorithm,
            "potential_based_shaping": protocol.get("potential_based_shaping"),
            "stable_baselines3_version": stable_baselines3.__version__,
            "torch_version": torch.__version__,
            "gymnasium_version": gym.__version__,
            "gymnasium_robotics_version": gymnasium_robotics.__version__,
            "platform": platform.platform(),
            "wall_clock_seconds_this_invocation": time.time() - started,
            "executor_training_reward_used": True,
            "task_reward_used": False,
            "native_task_rows_accessed": False,
            "hidden_goals_used": False,
        }
        summary_path = output / f"training_summary_{model.num_timesteps}_steps.json"
        atomic_json(summary_path, summary)
        print(json.dumps(summary, indent=2, sort_keys=True))
    finally:
        for environment in environments:
            environment.close()


if __name__ == "__main__":
    main()
