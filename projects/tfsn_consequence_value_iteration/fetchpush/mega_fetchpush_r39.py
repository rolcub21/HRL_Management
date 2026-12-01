#!/usr/bin/env python3
"""Prospective official-MEGA FetchPush baseline and paired R39 panel.

Expensive commands are intentionally separate from audit/panel/smoke commands.
The implementation never starts training or evaluation from an audit command.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import platform
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL_PATH = HERE / "MEGA_FETCHPUSH_PROTOCOL_R39.json"
REFERENCE_PATH = HERE / "MEGA_FETCHPUSH_REFERENCE_R39.md"
SG_ROOT = Path("/home/ai_diagnosis/SG/sn")
VENDOR_ROOT = SG_ROOT / "third_party/mega"
FETCH_VENDOR_ROOT = SG_ROOT / "third_party/gymnasium-robotics-fetch-v4"
UPSTREAM_CLONE = SG_ROOT / "results/support/mega_native/mrl"
UPSTREAM_COMMIT = "97b3b638d338473ee5e2c12ed5b6a58a0ae9e095"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (ROOT / path).resolve()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def atomic_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def goal_coordinates_sha256(goals: list) -> str:
    canonical = json.dumps(goals, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def directory_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    for item in sorted(p for p in path.rglob("*") if p.is_file()):
        relative = item.relative_to(path).as_posix()
        digest.update(relative.encode("utf-8") + b"\0")
        digest.update(bytes.fromhex(sha256(item)))
    return digest.hexdigest()


def _vendor_entries() -> dict[str, str]:
    entries: dict[str, str] = {}
    for line in (VENDOR_ROOT / "SHA256SUMS").read_text().splitlines():
        if line.strip():
            digest, relative = line.split(None, 1)
            entries[relative.strip()] = digest
    return entries


def verify_vendor() -> dict:
    entries = _vendor_entries()
    missing, mismatched = [], []
    for relative, expected in entries.items():
        path = VENDOR_ROOT / relative
        if not path.is_file():
            missing.append(relative)
        elif sha256(path) != expected:
            mismatched.append(relative)
    license_expected = "291da88ca984451a7b61deba0f1751b5dbe46db4ca0147a87c3d4c9a419f9074"
    license_ok = sha256(VENDOR_ROOT / "LICENSE") == license_expected
    return {
        "upstream_commit": UPSTREAM_COMMIT,
        "expected_file_count": len(entries),
        "missing": missing,
        "mismatched": mismatched,
        "license_matches": license_ok,
        "vendor_intact": len(entries) == 45 and not missing and not mismatched and license_ok,
    }


def protocol() -> dict:
    value = json.loads(PROTOCOL_PATH.read_text())
    checks = {
        "protocol_id": value.get("protocol_id")
        == "fetchpush_official_MEGA_paired_multiseed_r39",
        "status": value.get("status")
        == "design_and_aggregation_frozen_before_panel_generation_and_MEGA_outcomes",
        "method_reference": sha256(resolve(value["method_reference"]))
        == value["method_reference_sha256"],
        "implementation": sha256(resolve(value["implementation"]))
        == value["implementation_sha256"],
        "upstream": value.get("upstream_commit") == UPSTREAM_COMMIT,
        "environment": value.get("environment_id") == "FetchPush-v4",
        "training_seeds": value.get("mega_training_seeds") == [111, 222, 333],
        "tfsn_seeds": value.get("tfsn_preparation_seeds") == [0, 1, 2],
        "pairing": value.get("paired_seed_indices")
        == [
            {"pair_index": 0, "tfsn_preparation_seed": 0, "mega_training_seed": 111},
            {"pair_index": 1, "tfsn_preparation_seed": 1, "mega_training_seed": 222},
            {"pair_index": 2, "tfsn_preparation_seed": 2, "mega_training_seed": 333},
        ],
        "budget": value.get("mega_training_environment_steps_per_seed") == 4_600_000,
        "native_episode": value.get("mega_native_episode_steps") == 50,
        "episodes": value.get("episodes_per_goal") == 8,
        "goals": value.get("goal_count") == 9,
        "evaluation_steps": value.get("evaluation_environment_steps_per_system_seed")
        == 9 * 8 * 200 == 14_400,
        "zero_updates": value.get("task_gradient_updates") == 0,
        "online_archive": value.get("task_time_memory", {}).get(
            "achieved_goal_archive_updates"
        ) is True,
        "online_kde": value.get("task_time_memory", {}).get("kde_refits") is True,
        "task_local_reset": value.get("task_time_memory", {}).get("reset_scope")
        == "reset_to_training_archive_before_each_hidden_goal_then_persist_across_its_8_episodes",
        "learned_frozen": value.get("task_time_memory", {}).get(
            "actor_critic_targets_normalizer_optimizers_frozen"
        ) is True,
        "q_cutoff_frozen": value.get("task_time_memory", {}).get("q_cutoff_frozen")
        is True,
        "headline": value.get("estimands", {}).get("headline")
        == "equal_seed_mean_final_acquisition_rate",
        "no_tests": value.get("estimands", {}).get(
            "confidence_intervals_or_hypothesis_tests"
        ) is False,
        "no_oracles": value.get("oracle_inputs") == [],
        "no_efficiency_claim": value.get("fetchpush_efficiency_claim_permitted") is False,
        "ogbench_same": value.get("cross_domain_requirement", {}).get(
            "same_hidden_goal_MEGA_task_memory_protocol_required_for_OGBench"
        ) is True,
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R39 MEGA protocol changed: {failed}")
    return value


def result_paths(value: Optional[dict] = None) -> dict[str, Path]:
    value = protocol() if value is None else value
    root = resolve(value["result_root"])
    return {
        "root": root,
        "training": root / "training",
        "evaluation": root / "evaluation",
        "panel": resolve(value["panel"]["artifact"]),
        "aggregate": root / "aggregate.json",
        "audit": root / "audit.json",
    }


def mega_seed_paths(seed: int, value: Optional[dict] = None) -> dict[str, Path]:
    value = protocol() if value is None else value
    if int(seed) not in value["mega_training_seeds"]:
        raise ValueError("MEGA seed must be one of 111, 222, 333")
    root = result_paths(value)["training"] / f"seed{int(seed)}"
    evaluation = result_paths(value)["evaluation"] / "mega" / f"seed{int(seed)}"
    return {
        "root": root,
        "agent": root / "agent",
        "checkpoint": root / "agent/checkpoint",
        "resume": root / "resume",
        "archive": root / "achieved_goals.npz",
        "manifest": root / "manifest.json",
        "started": root / "training_started.json",
        "eval_root": evaluation,
        "eval_started": evaluation / "evaluation_started.json",
        "eval_summary": evaluation / "summary.json",
    }


def tfsn_seed_paths(seed: int, value: Optional[dict] = None) -> dict[str, Path]:
    value = protocol() if value is None else value
    if int(seed) not in value["tfsn_preparation_seeds"]:
        raise ValueError("TF-SN preparation seed must be 0, 1, or 2")
    root = result_paths(value)["evaluation"] / "tfsn" / f"seed{int(seed)}"
    return {
        "root": root,
        "started": root / "evaluation_started.json",
        "summary": root / "summary.json",
    }


def _bootstrap_mega() -> None:
    sg = str(SG_ROOT)
    if sg not in sys.path:
        sys.path.insert(0, sg)
    from scripts.pointmaze.mega import bootstrap_vendor

    bootstrap_vendor()


def _import_robotics():
    fetch_vendor = str(FETCH_VENDOR_ROOT)
    if fetch_vendor not in sys.path:
        sys.path.insert(0, fetch_vendor)
    import gymnasium as gym
    import gymnasium_robotics  # noqa: F401

    return gym


class LegacyFetchPushEnv:
    """Gymnasium FetchPush exposed through the legacy MRL goal-env API."""

    metadata = {"render_modes": []}

    def __new__(cls, *args, **kwargs):
        # MRL checks isinstance(env, gym.core.Env), where its ``gym`` alias is
        # Gymnasium.  A small dynamically created subclass keeps this module
        # importable before the robotics dependency is bootstrapped.
        gym = _import_robotics()
        if not issubclass(cls, gym.Env):
            dynamic = type(cls.__name__, (cls, gym.Env), {})
            return object.__new__(dynamic)
        return object.__new__(cls)

    def __init__(
        self,
        env_id: str = "FetchPush-v4",
        max_episode_steps: int = 50,
        goal_threshold: float = 0.05,
    ) -> None:
        gym = _import_robotics()
        self.env_id = str(env_id)
        self.max_episode_steps = int(max_episode_steps)
        self.goal_threshold = float(goal_threshold)
        self.env = gym.make(self.env_id, max_episode_steps=self.max_episode_steps)
        ordered = OrderedDict(self.env.observation_space.spaces.items())
        self.observation_space = gym.spaces.Dict(ordered)
        self.observation_space.spaces = ordered
        self.action_space = self.env.action_space
        self._pending_seed: Optional[int] = None

    def seed(self, seed: Optional[int] = None) -> list[Optional[int]]:
        self._pending_seed = None if seed is None else int(seed)
        self.action_space.seed(seed)
        return [seed]

    def reset(self) -> dict[str, np.ndarray]:
        observation, _info = self.env.reset(seed=self._pending_seed)
        self._pending_seed = None
        return observation

    def step(self, action: np.ndarray):
        observation, _reward, terminated, truncated, info = self.env.step(action)
        reward = float(self.compute_reward(
            observation["achieved_goal"], observation["desired_goal"], info
        ))
        done = bool(terminated or truncated)
        info = dict(info)
        info["is_success"] = bool(reward == 0.0)
        if truncated and not terminated:
            info["TimeLimit.truncated"] = True
        return observation, reward, done, info

    def compute_reward(self, achieved_goal: Any, desired_goal: Any, info: Any = None):
        achieved = np.asarray(achieved_goal, dtype=np.float32)
        desired = np.asarray(desired_goal, dtype=np.float32)
        distance = np.linalg.norm(achieved - desired, axis=-1)
        return -(distance > self.goal_threshold).astype(np.float32)

    def render(self, *args, **kwargs):
        return self.env.render(*args, **kwargs)

    def close(self) -> None:
        self.env.close()

    @property
    def unwrapped(self):
        return self.env.unwrapped

    def __getattr__(self, name: str):
        if name == "env":
            raise AttributeError(name)
        return getattr(self.env, name)


@dataclass(frozen=True)
class LegacyFetchPushFactory:
    env_id: str = "FetchPush-v4"
    max_episode_steps: int = 50
    goal_threshold: float = 0.05

    def __call__(self) -> LegacyFetchPushEnv:
        return LegacyFetchPushEnv(
            self.env_id, self.max_episode_steps, self.goal_threshold
        )


def _move_agent_to_device(agent: Any, device: str) -> None:
    agent.config.device = str(device)
    for name in ("actor", "critic", "actor_target", "critic_target"):
        module = getattr(agent, name, None)
        if module is not None:
            module.model.to(device)
    for name in ("actor_opt", "critic_opt"):
        optimizer = getattr(agent.algorithm, name, None)
        if optimizer is not None:
            for state in optimizer.state.values():
                for key, item in state.items():
                    if torch.is_tensor(item):
                        state[key] = item.to(device)


def build_agent(
    *,
    parent_folder: Path,
    seed: int,
    replay_size: int,
    num_envs: int,
    device: str,
) -> Any:
    """Build MEGA from byte-identical official MRL modules."""
    _bootstrap_mega()
    import mrl
    import torch.nn as nn
    from mrl.import_all import (
        Actor,
        ActorPolicy,
        ContinuousActionNoise,
        Critic,
        DDPG,
        DensityAchievedGoalCuriosity,
        EnvModule,
        FCBody,
        GaussianProcess,
        GoalEnvReward,
        Logger,
        MeanStdNormalizer,
        Normalizer,
        OnlineHERBuffer,
        PytorchModel,
        RawKernelDensity,
        StandardTrain,
        make_activ,
        protoge_config,
    )
    from mrl.utils.schedule import ConstantSchedule

    value = protocol()
    recipe = value["training_recipe"]
    config = protoge_config()
    config.update(
        dict(
            parent_folder=str(parent_folder),
            agent_name="agent",
            seed=int(seed),
            device=str(device),
            num_envs=int(num_envs),
            replay_size=int(replay_size),
            batch_size=int(recipe["batch_size"]),
            warm_up=int(recipe["warm_up"]),
            initial_explore=int(recipe["initial_explore"]),
            optimize_every=int(recipe["optimize_every"]),
            her=str(recipe["her"]),
            never_done=True,
            first_visit_succ=False,
            prioritized_mode="none",
            sparse_reward_shaping=0.0,
            save_replay_buf=False,
            transition_to_dg=False,
            log_every=5000,
            trainer=StandardTrain(),
            policy=ActorPolicy(),
            logger=Logger(),
            state_normalizer=Normalizer(MeanStdNormalizer()),
            replay=OnlineHERBuffer(),
            ag_kde=RawKernelDensity(
                "ag", optimize_every=1, samples=int(recipe["kde_samples"]),
                kernel="gaussian", bandwidth=float(recipe["kde_bandwidth"]),
                log_entropy=True,
            ),
            dg_kde=RawKernelDensity(
                "dg", optimize_every=500, samples=int(recipe["kde_samples"]),
                kernel="tophat", bandwidth=0.2,
            ),
            ag_kde_tophat=RawKernelDensity(
                "ag", optimize_every=100, samples=int(recipe["kde_samples"]),
                kernel="tophat", bandwidth=0.2, tag="_tophat",
            ),
            ag_curiosity=DensityAchievedGoalCuriosity(
                max_steps=int(value["mega_native_episode_steps"]),
                num_sampled_ags=int(recipe["num_sampled_achieved_goals"]),
                use_qcutoff=True,
                keep_dg_percent=-0.1,
            ),
            action_noise=ContinuousActionNoise(
                GaussianProcess, std=ConstantSchedule(float(recipe["action_noise"]))
            ),
            algorithm=DDPG(),
            goal_reward=GoalEnvReward(),
        )
    )
    config.clip_target_range = (
        float(np.round(-(1.0 / (1.0 - config.gamma)), 2)), 0.0
    )
    factory = LegacyFetchPushFactory(
        env_id=value["environment_id"],
        max_episode_steps=int(value["mega_native_episode_steps"]),
        goal_threshold=float(value["success_radius_m"]),
    )
    config.train_env = EnvModule(factory, num_envs=int(num_envs), seed=int(seed))
    env = config.train_env
    activation = make_activ(config.activ)
    layers = tuple(int(item) for item in recipe["layers"])
    config.actor = PytorchModel(
        "actor",
        lambda: Actor(
            FCBody(env.state_dim + env.goal_dim, layers, nn.LayerNorm, activation),
            env.action_dim,
            env.max_action,
        ),
    )
    config.critic = PytorchModel(
        "critic",
        lambda: Critic(
            FCBody(
                env.state_dim + env.goal_dim + env.action_dim,
                layers,
                nn.LayerNorm,
                activation,
            ),
            1,
        ),
    )

    agent_folder = Path(parent_folder) / "agent"
    original_load = torch.load
    if agent_folder.exists():
        def load_on_device(*args, **kwargs):
            kwargs.setdefault("map_location", device)
            return original_load(*args, **kwargs)

        torch.load = load_on_device
    try:
        agent = mrl.config_to_agent(config)
    finally:
        torch.load = original_load
    _move_agent_to_device(agent, device)
    return agent


def close_agent(agent: Any) -> None:
    try:
        vector = agent.env.env
        if hasattr(vector, "envs"):
            for env in vector.envs:
                env.close()
        vector.close()
    finally:
        writer = getattr(agent.logger, "writer", None)
        if writer is not None:
            writer.close()


def _state_digest_update(digest: Any, value: Any, prefix: str = "") -> None:
    if torch.is_tensor(value):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(prefix.encode() + b"\0" + str(array.dtype).encode())
        digest.update(np.asarray(array.shape, np.int64).tobytes())
        digest.update(array.tobytes())
    elif isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        digest.update(prefix.encode() + b"\0" + str(array.dtype).encode())
        digest.update(np.asarray(array.shape, np.int64).tobytes())
        digest.update(array.tobytes())
    elif isinstance(value, dict):
        for key in sorted(value, key=str):
            _state_digest_update(digest, value[key], f"{prefix}/{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _state_digest_update(digest, item, f"{prefix}/{index}")
    else:
        digest.update(prefix.encode() + b"\0" + repr(value).encode())


def frozen_state_hashes(agent: Any) -> dict[str, str]:
    result = {}
    for name in ("actor", "critic", "actor_target", "critic_target"):
        module = getattr(agent, name, None)
        if module is not None:
            digest = hashlib.sha256()
            _state_digest_update(digest, module.model.state_dict(), name)
            result[name] = digest.hexdigest()
    normalizer = getattr(agent.state_normalizer.normalizer, "state_dict")()
    digest = hashlib.sha256()
    _state_digest_update(digest, normalizer, "normalizer")
    result["state_normalizer"] = digest.hexdigest()
    for name in ("actor_opt", "critic_opt"):
        optimizer = getattr(agent.algorithm, name, None)
        if optimizer is not None:
            digest = hashlib.sha256()
            _state_digest_update(digest, optimizer.state_dict(), name)
            result[name] = digest.hexdigest()
    result["q_cutoff"] = hashlib.sha256(
        repr(float(agent.ag_curiosity.cutoff)).encode()
    ).hexdigest()
    return result


def _exclusive_marker(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x") as stream:
            stream.write(json.dumps(value, indent=2, sort_keys=True) + "\n")
    except FileExistsError as error:
        raise RuntimeError(f"Attempt already started; automatic rerun forbidden: {path}") from error


def _training_manifest_valid(path: Path, value: dict, seed: int) -> dict:
    manifest = json.loads(path.read_text())
    paths = mega_seed_paths(seed, value)
    checks = {
        "protocol": manifest.get("protocol_sha256") == sha256(PROTOCOL_PATH),
        "seed": manifest.get("training_seed") == int(seed),
        "budget": manifest.get("completed_environment_steps")
        == value["mega_training_environment_steps_per_seed"],
        "environment": manifest.get("environment_id") == value["environment_id"],
        "archive": paths["archive"].is_file()
        and manifest.get("archive_sha256") == sha256(paths["archive"]),
        "checkpoint": paths["checkpoint"].is_dir()
        and manifest.get("checkpoint_tree_sha256") == directory_sha256(paths["checkpoint"]),
        "hidden_goals": manifest.get("downstream_hidden_goals_used") is False,
        "hidden_reward": manifest.get("downstream_hidden_task_reward_used") is False,
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"MEGA seed {seed} manifest/artifacts changed: {failed}")
    return manifest


def train(seed: int, device: str) -> dict:
    value = protocol()
    if device != value["training_recipe"]["training_device"]:
        raise RuntimeError(
            "R39 MEGA training device is frozen to "
            f"{value['training_recipe']['training_device']}, got {device}"
        )
    paths = mega_seed_paths(seed, value)
    if paths["manifest"].is_file():
        report = _training_manifest_valid(paths["manifest"], value, seed)
        print(json.dumps(report, indent=2))
        return report
    paths["root"].mkdir(parents=True, exist_ok=True)
    if not paths["started"].exists():
        _exclusive_marker(paths["started"], {
            "schema_version": 1,
            "protocol_id": value["protocol_id"],
            "protocol_sha256": sha256(PROTOCOL_PATH),
            "training_seed": int(seed),
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "primary_environment_step_budget": value[
                "mega_training_environment_steps_per_seed"
            ],
        })

    resuming = (paths["resume"] / "INITIALIZED").is_file()
    if paths["agent"].exists() and not resuming:
        raise RuntimeError(
            f"Incomplete non-resumable seed directory exists: {paths['root']}"
        )
    started = time.time()
    budget = int(value["mega_training_environment_steps_per_seed"])
    agent = build_agent(
        parent_folder=paths["root"],
        seed=int(seed),
        replay_size=budget,
        num_envs=int(value["training_recipe"]["num_envs"]),
        device=device,
    )
    try:
        if resuming:
            agent.load_from_checkpoint(str(paths["resume"]))
            _move_agent_to_device(agent, device)
        else:
            agent.save("checkpoint")
            agent.save_checkpoint(str(paths["resume"]))
        completed = int(agent.config.env_steps)
        if completed > budget:
            raise RuntimeError(f"checkpoint has {completed} steps beyond {budget}")
        interval = int(value["training_recipe"]["replay_checkpoint_interval_steps"])
        while completed < budget:
            chunk = min(interval, budget - completed)
            chunk -= chunk % int(agent.env.num_envs)
            if chunk <= 0:
                raise RuntimeError("invalid final MEGA training chunk")
            before = time.time()
            agent.train(num_steps=chunk)
            completed = int(agent.config.env_steps)
            agent.save("checkpoint")
            agent.save_checkpoint(str(paths["resume"]))
            print(
                f"MEGA FetchPush seed={seed} steps={completed}/{budget} "
                f"chunk_seconds={time.time() - before:.1f}",
                flush=True,
            )

        archive_buffer = agent.replay_buffer.buffer.BUFF.buffer_ag
        if len(archive_buffer) != budget:
            raise RuntimeError(
                f"expected {budget} achieved-goal transitions, got {len(archive_buffer)}"
            )
        agent.ag_kde._optimize(force=True)
        agent.save("checkpoint")
        archive = archive_buffer.get_batch(np.arange(len(archive_buffer))).astype(np.float32)
        atomic_npz(
            paths["archive"],
            achieved_goals=archive,
            upstream_commit=np.asarray(UPSTREAM_COMMIT),
            training_seed=np.asarray(int(seed), np.int64),
        )
        parameters = sum(p.numel() for p in agent.actor.model.parameters())
        parameters += sum(p.numel() for p in agent.critic.model.parameters())
        manifest = {
            "schema_version": 1,
            "protocol_id": value["protocol_id"],
            "protocol_sha256": sha256(PROTOCOL_PATH),
            "upstream_repository": value["upstream_repository"],
            "upstream_commit": UPSTREAM_COMMIT,
            "training_seed": int(seed),
            "environment_id": value["environment_id"],
            "primary_environment_step_budget": budget,
            "completed_environment_steps": int(agent.config.env_steps),
            "optimization_calls": int(agent.config.opt_steps),
            "replay_transitions": int(len(agent.replay_buffer)),
            "archive_goals": int(len(archive)),
            "training_recipe": value["training_recipe"],
            "actor_critic_parameters": int(parameters),
            "device": str(device),
            "wall_clock_seconds": float(time.time() - started),
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "downstream_hidden_goals_used": False,
            "downstream_hidden_task_reward_used": False,
            "executor_training_signal": (
                "generic_FetchPush_reset_goals_sparse_self_goal_reward_and_HER"
            ),
            "checkpoint": str(paths["checkpoint"].resolve()),
            "checkpoint_tree_sha256": directory_sha256(paths["checkpoint"]),
            "archive": str(paths["archive"].resolve()),
            "archive_sha256": sha256(paths["archive"]),
            "rotating_resume_checkpoint_retained": True,
        }
        atomic_json(paths["manifest"], manifest)
        print(json.dumps(manifest, indent=2))
        return manifest
    finally:
        close_agent(agent)


def training_status() -> dict:
    value = protocol()
    rows = []
    for seed in value["mega_training_seeds"]:
        paths = mega_seed_paths(seed, value)
        row = {
            "training_seed": seed,
            "started": paths["started"].is_file(),
            "resume_checkpoint": (paths["resume"] / "INITIALIZED").is_file(),
            "complete": paths["manifest"].is_file(),
            "evaluated": paths["eval_summary"].is_file(),
        }
        if paths["manifest"].is_file():
            manifest = _training_manifest_valid(paths["manifest"], value, seed)
            row["completed_environment_steps"] = manifest["completed_environment_steps"]
        rows.append(row)
    report = {"protocol_id": value["protocol_id"], "seeds": rows}
    print(json.dumps(report, indent=2))
    return report


@dataclass
class TaskArchive:
    base: np.ndarray
    additions: list[np.ndarray]

    @classmethod
    def from_training(cls, archive: np.ndarray) -> "TaskArchive":
        base = np.asarray(archive, dtype=np.float32)
        if base.ndim != 2 or base.shape[1] != 3 or len(base) == 0:
            raise ValueError(f"invalid training archive {base.shape}")
        return cls(base=base, additions=[])

    @property
    def added_count(self) -> int:
        return int(sum(len(item) for item in self.additions))

    @property
    def size(self) -> int:
        return int(len(self.base) + self.added_count)

    def append(self, achieved_goals: Iterable[np.ndarray]) -> None:
        values = np.asarray(list(achieved_goals), dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != self.base.shape[1]:
            raise ValueError(f"invalid task archive addition {values.shape}")
        self.additions.append(values)

    def sample(self, size: int, rng: np.random.Generator) -> np.ndarray:
        indices = rng.integers(0, self.size, size=int(size))
        result = np.empty((len(indices), self.base.shape[1]), dtype=np.float32)
        base_mask = indices < len(self.base)
        result[base_mask] = self.base[indices[base_mask]]
        if np.any(~base_mask):
            if not self.additions:
                raise RuntimeError("task archive index exceeded base without additions")
            added = np.concatenate(self.additions, axis=0)
            result[~base_mask] = added[indices[~base_mask] - len(self.base)]
        return result


def refit_task_kde(agent: Any, memory: TaskArchive, rng: np.random.Generator, samples: int) -> None:
    values = memory.sample(int(samples), rng)
    mean = np.mean(values, axis=0, keepdims=True)
    std = np.std(values, axis=0, keepdims=True) + 1e-4
    normalized = (values - mean) / std
    agent.ag_kde.kde_sample_mean = mean
    agent.ag_kde.kde_sample_std = std
    agent.ag_kde.fitted_kde = agent.ag_kde.kde.fit(normalized)
    agent.ag_kde.ready = True


def deterministic_action(agent: Any, observation: np.ndarray, goal: np.ndarray) -> np.ndarray:
    state = np.concatenate([
        np.asarray(observation, np.float32), np.asarray(goal, np.float32)
    ])[None]
    state = agent.state_normalizer(state, update=False).astype(np.float32)
    with torch.no_grad():
        action = agent.numpy(agent.actor(agent.torch(state)))[0]
    return np.clip(action, -agent.env.max_action, agent.env.max_action).astype(np.float32)


def select_behavior_goal(
    agent: Any,
    observation: np.ndarray,
    memory: TaskArchive,
    rng: np.random.Generator,
    num_candidates: int,
) -> tuple[np.ndarray, dict]:
    candidates = memory.sample(int(num_candidates), rng)
    states = np.concatenate([
        np.repeat(np.asarray(observation, np.float32)[None], len(candidates), axis=0),
        candidates,
    ], axis=1)
    q_values = agent.ag_curiosity.compute_q(states).reshape(1, -1)
    scores = agent.ag_curiosity.score_goals(
        candidates[None], type("Info", (), {"q_values": q_values, "states": states})()
    )
    bad = q_values < agent.ag_curiosity.cutoff
    scores[bad] = q_values[bad] * -1e-8
    chosen = int(np.argmin(scores, axis=1)[0])
    return candidates[chosen].copy(), {
        "q_value": float(q_values[0, chosen]),
        "score": float(scores[0, chosen]),
        "q_cutoff": float(agent.ag_curiosity.cutoff),
        "viable_candidates": int(np.sum(~bad)),
        "archive_size": memory.size,
    }


def exploratory_action(
    agent: Any,
    observation: np.ndarray,
    goal: np.ndarray,
    rng: np.random.Generator,
    go_explore_hits: int,
) -> np.ndarray:
    action = deterministic_action(agent, observation, goal)
    scale = float(agent.env.max_action)
    action += rng.normal(0.0, 0.1 * scale, size=action.shape)
    epsilon = min(
        1.0,
        float(agent.config.eexplore)
        + int(go_explore_hits) * float(agent.config.go_eexplore),
    )
    if rng.random() < epsilon:
        action = rng.uniform(-scale, scale, size=action.shape)
    return np.clip(action, -scale, scale).astype(np.float32)


def load_trained_agent(seed: int, device: str, value: dict) -> tuple[Any, np.ndarray, dict]:
    paths = mega_seed_paths(seed, value)
    manifest = _training_manifest_valid(paths["manifest"], value, seed)
    config_json = paths["agent"] / "config.json"
    saved_config = config_json.read_bytes() if config_json.is_file() else None
    try:
        agent = build_agent(
            parent_folder=paths["root"],
            seed=int(seed),
            replay_size=int(value["mega_native_episode_steps"]),
            num_envs=1,
            device=device,
        )
    finally:
        if saved_config is not None:
            config_json.write_bytes(saved_config)
    archive = np.load(paths["archive"])["achieved_goals"].astype(np.float32)
    agent.eval_mode()
    # Trigger lazy normalizer restoration before the pre-evaluation hash.
    dummy = np.zeros((1, agent.env.state_dim + agent.env.goal_dim), np.float32)
    agent.state_normalizer(dummy, update=False)
    return agent, archive, manifest


def _panel_goals(path: Path) -> set[tuple[float, ...]]:
    value = json.loads(path.read_text())
    return {tuple(float(item) for item in goal) for goal in value["goals_xyz"]}


def _verify_panel(value: dict, panel: dict) -> None:
    previous = [resolve(item["path"]) for item in value["previous_panels"]]
    previous_goals = set().union(*(_panel_goals(path) for path in previous))
    goals = panel.get("goals_xyz", [])
    checks = {
        "protocol": panel.get("protocol_id") == value["protocol_id"],
        "protocol_hash": panel.get("protocol_sha256") == sha256(PROTOCOL_PATH),
        "status": panel.get("status")
        == "frozen_before_any_R39_MEGA_training_or_paired_panel_outcome",
        "goal_seed": panel.get("goal_seed") == value["panel"]["goal_seed"],
        "reset_seed": panel.get("reset_seed") == value["panel"]["reset_seed"],
        "goal_count": len(goals) == value["goal_count"],
        "unique": len({tuple(goal) for goal in goals}) == value["goal_count"],
        "hash": goal_coordinates_sha256(goals)
        == value["panel"]["goal_coordinates_sha256"],
        "previous_overlap": sum(tuple(goal) in previous_goals for goal in goals) == 0,
        "outcome_blind": panel.get("outcomes_accessed_for_selection") is False,
        "paired": panel.get("same_goals_and_reset_rows_for_all_six_system_seeds")
        is True,
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R39 paired panel changed: {failed}")


def freeze_panel() -> dict:
    value = protocol()
    paths = result_paths(value)
    if paths["panel"].is_file():
        panel = json.loads(paths["panel"].read_text())
        _verify_panel(value, panel)
        print(json.dumps(panel, indent=2))
        return panel
    from . import point1_transfer as transfer

    if transfer.TASK.env_id != value["environment_id"]:
        raise RuntimeError("the bound FetchPush task no longer matches the R39 protocol")
    env = transfer.make_env(transfer.TASK, value["primitive_steps_per_episode"])
    goals = []
    try:
        for index in range(value["goal_count"]):
            observation, _info = env.reset(seed=value["panel"]["goal_seed"] + index)
            goals.append(np.asarray(observation["desired_goal"], np.float64).tolist())
    finally:
        env.close()
    if goal_coordinates_sha256(goals) != value["panel"]["goal_coordinates_sha256"]:
        raise RuntimeError(
            "generated R39 coordinates do not match the prospectively declared hash"
        )
    previous = [resolve(item["path"]) for item in value["previous_panels"]]
    previous_goals = set().union(*(_panel_goals(path) for path in previous))
    panel = {
        "schema_version": 1,
        "protocol_id": value["protocol_id"],
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "status": "frozen_before_any_R39_MEGA_training_or_paired_panel_outcome",
        "goal_seed": value["panel"]["goal_seed"],
        "goal_seed_range_inclusive": [
            value["panel"]["goal_seed"],
            value["panel"]["goal_seed"] + value["goal_count"] - 1,
        ],
        "reset_seed": value["panel"]["reset_seed"],
        "reset_seed_rule": value["panel"]["reset_seed_rule"],
        "mega_control_rng_rule": value["panel"]["mega_control_rng_rule"],
        "mega_kde_rng_rule": value["panel"]["mega_kde_rng_rule"],
        "goals_xyz": goals,
        "goal_coordinates_sha256": goal_coordinates_sha256(goals),
        "previous_exact_coordinate_overlap": int(
            sum(tuple(goal) in previous_goals for goal in goals)
        ),
        "outcomes_accessed_for_selection": False,
        "same_goals_and_reset_rows_for_all_six_system_seeds": True,
        "tfsn_preparation_seeds": value["tfsn_preparation_seeds"],
        "mega_training_seeds": value["mega_training_seeds"],
    }
    _verify_panel(value, panel)
    atomic_json(paths["panel"], panel)
    print(json.dumps(panel, indent=2))
    return panel


def _load_panel(value: dict) -> tuple[Path, dict]:
    path = result_paths(value)["panel"]
    if not path.is_file():
        raise RuntimeError("freeze the R39 paired panel before evaluation")
    panel = json.loads(path.read_text())
    _verify_panel(value, panel)
    return path, panel


def _seed_estimands(rows: list[dict], episodes: int) -> dict:
    from . import point1_transfer as transfer

    acquisition = transfer.acquisition_summary(rows, episodes)
    returns = [
        float(row["conditional_return"])
        for row in rows if row["conditional_return"] is not None
    ]
    acquired = int(sum(bool(row["acquired"]) for row in rows))
    return {
        "acquisition_at_1": acquisition["acquisition_by_episode"][0]["acquisition_rate"],
        "acquisition_at_5": acquisition["acquisition_by_episode"][4]["acquisition_rate"],
        "acquisition_at_8": acquisition["acquisition_by_episode"][7]["acquisition_rate"],
        "final_acquired_goals": acquired,
        "final_acquisition_rate": float(acquired / len(rows)),
        "mean_end_to_end_success": acquisition["mean_end_to_end_success"],
        "task_mean_conditional_return": float(np.mean(returns)) if returns else None,
        "conditional_return_contributing_goals": len(returns),
        "conditional_return_total_goals": len(rows),
        "acquisition_by_episode": acquisition["acquisition_by_episode"],
        "end_to_end_by_episode": acquisition["end_to_end_by_episode"],
    }


def _make_eval_env(value: dict):
    gym = _import_robotics()
    return gym.make(
        value["environment_id"],
        max_episode_steps=int(value["primitive_steps_per_episode"]),
    )


def evaluate_mega_seed(seed: int, device: str) -> dict:
    value = protocol()
    if device != value["evaluation_device"]:
        raise RuntimeError(
            f"R39 evaluation device is frozen to {value['evaluation_device']}, got {device}"
        )
    panel_path, panel = _load_panel(value)
    paths = mega_seed_paths(seed, value)
    if paths["eval_summary"].is_file():
        raise RuntimeError(f"MEGA seed {seed} outcome already exists; rerun forbidden")
    _exclusive_marker(paths["eval_started"], {
        "schema_version": 1,
        "protocol_id": value["protocol_id"],
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "panel_sha256": sha256(panel_path),
        "system": "MEGA",
        "training_seed": int(seed),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    from . import point1_transfer as transfer

    agent, base_archive, manifest = load_trained_agent(seed, device, value)
    before_hashes = frozen_state_hashes(agent)
    before_env_steps = int(agent.config.env_steps)
    before_opt_steps = int(agent.config.opt_steps)
    env = _make_eval_env(value)
    rows = []
    recipe = value["training_recipe"]
    try:
        for goal_index, raw_goal in enumerate(panel["goals_xyz"]):
            goal = np.asarray(raw_goal, np.float64)
            memory = TaskArchive.from_training(base_archive)
            control_rng = np.random.default_rng(
                int(value["panel"]["mega_control_rng_seed_base"])
                + int(seed) * 100_000 + goal_index
            )
            kde_rng = np.random.default_rng(
                int(value["panel"]["mega_kde_rng_seed_base"])
                + int(seed) * 100_000 + goal_index
            )
            refit_task_kde(agent, memory, kde_rng, int(recipe["kde_samples"]))
            successes: list[bool] = []
            first = None
            latched_goal: Optional[np.ndarray] = None
            selections = []
            for episode in range(value["episodes_per_goal"]):
                observation, _info = env.reset(
                    seed=value["panel"]["reset_seed"] + goal_index * 10_000 + episode
                )
                transfer.set_hidden_goal(env, goal)
                transfer.hide_native_target(env)
                episode_success = False
                for segment in range(
                    value["primitive_steps_per_episode"] // value["mega_native_episode_steps"]
                ):
                    if latched_goal is None:
                        behavior_goal, selection = select_behavior_goal(
                            agent,
                            observation["observation"],
                            memory,
                            control_rng,
                            int(recipe["num_sampled_achieved_goals"]),
                        )
                        mode = "MEGA_hidden_search"
                    else:
                        behavior_goal = latched_goal.copy()
                        selection = {
                            "q_value": None,
                            "score": None,
                            "q_cutoff": float(agent.ag_curiosity.cutoff),
                            "viable_candidates": None,
                            "archive_size": memory.size,
                        }
                        mode = "latched_achieved_goal_return"
                    go_explore_hits = 0
                    segment_achieved = []
                    for _step in range(value["mega_native_episode_steps"]):
                        if latched_goal is None:
                            action = exploratory_action(
                                agent,
                                observation["observation"],
                                behavior_goal,
                                control_rng,
                                go_explore_hits,
                            )
                        else:
                            action = deterministic_action(
                                agent, observation["observation"], latched_goal
                            )
                        next_observation, _native_reward, _terminated, _truncated, _info = env.step(action)
                        achieved = np.asarray(next_observation["achieved_goal"], np.float32)
                        segment_achieved.append(achieved.copy())
                        if latched_goal is None and np.linalg.norm(
                            achieved - behavior_goal
                        ) <= value["success_radius_m"]:
                            go_explore_hits += 1
                        if np.linalg.norm(achieved.astype(np.float64) - goal) <= value[
                            "success_radius_m"
                        ]:
                            episode_success = True
                            if latched_goal is None:
                                latched_goal = achieved.copy()
                        observation = next_observation
                    memory.append(segment_achieved)
                    refit_task_kde(
                        agent, memory, kde_rng, int(recipe["kde_samples"])
                    )
                    selections.append({
                        "episode": int(episode),
                        "segment": int(segment),
                        "mode": mode,
                        "behavior_goal": behavior_goal.tolist(),
                        "go_explore_hits": int(go_explore_hits),
                        **selection,
                        "archive_size_after_segment": memory.size,
                    })
                if episode_success and first is None:
                    first = episode
                successes.append(bool(episode_success))
            row = {
                "goal_index": int(goal_index),
                "goal_xyz": goal.tolist(),
                "first_contact_episode": first,
                "first_contact_episode_zero_based": first,
                "successes": successes,
                "acquired": first is not None,
                "latched_achieved_goal": (
                    latched_goal.tolist() if latched_goal is not None else None
                ),
                "conditional_return": (
                    float(np.mean(successes[first + 1:]))
                    if first is not None and first + 1 < len(successes)
                    else None
                ),
                "conditional_return_episode_count": (
                    len(successes) - first - 1 if first is not None else 0
                ),
                "task_archive_training_goals": int(len(base_archive)),
                "task_archive_added_goals": int(memory.added_count),
                "kde_refits": int(1 + value["episodes_per_goal"] * 4),
                "selections": selections,
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    except BaseException:
        env.close()
        close_agent(agent)
        raise
    env.close()

    after_hashes = frozen_state_hashes(agent)
    after_env_steps = int(agent.config.env_steps)
    after_opt_steps = int(agent.config.opt_steps)
    close_agent(agent)
    if after_hashes != before_hashes:
        raise RuntimeError("learned MEGA state or Q cutoff changed during task-time evaluation")
    if (after_env_steps, after_opt_steps) != (before_env_steps, before_opt_steps):
        raise RuntimeError("MEGA training counters changed during task-time evaluation")
    estimands = _seed_estimands(rows, value["episodes_per_goal"])
    report = {
        "schema_version": 1,
        "protocol_id": value["protocol_id"],
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "panel": str(panel_path.resolve()),
        "panel_sha256": sha256(panel_path),
        "system": "MEGA",
        "training_seed": int(seed),
        "training_manifest": str(paths["manifest"].resolve()),
        "training_manifest_sha256": sha256(paths["manifest"]),
        "training_environment_steps": manifest["completed_environment_steps"],
        "evaluation_environment_steps": value[
            "evaluation_environment_steps_per_system_seed"
        ],
        "evaluation_attempts": 1,
        "evaluation_device": str(device),
        "task_gradient_updates": 0,
        "task_replay_or_HER_updates": 0,
        "task_archive_updates": True,
        "task_kde_refits": True,
        "task_q_cutoff_updates": 0,
        "actor_critic_targets_normalizer_optimizers_frozen": True,
        "frozen_state_hashes_before": before_hashes,
        "frozen_state_hashes_after": after_hashes,
        "hidden_goal_accessed_by_evaluator": True,
        "hidden_goal_accessed_by_actor_critic_selector_or_normalizer": False,
        "latched_value_source": "first_achieved_goal_inside_evaluator_reward_ball",
        "estimands": estimands,
        "rows": rows,
    }
    atomic_json(paths["eval_summary"], report)
    print(json.dumps(report, indent=2))
    return report


def evaluate_tfsn_seed(seed: int, device: str) -> dict:
    value = protocol()
    if device != value["evaluation_device"]:
        raise RuntimeError(
            f"R39 evaluation device is frozen to {value['evaluation_device']}, got {device}"
        )
    panel_path, panel = _load_panel(value)
    paths = tfsn_seed_paths(seed, value)
    if paths["summary"].is_file():
        raise RuntimeError(f"TF-SN seed {seed} outcome already exists; rerun forbidden")
    _exclusive_marker(paths["started"], {
        "schema_version": 1,
        "protocol_id": value["protocol_id"],
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "panel_sha256": sha256(panel_path),
        "system": "TF-SN",
        "preparation_seed": int(seed),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    from . import point1_transfer as transfer
    from . import rl_zoo_tqc_multiseed_confirmation_r38 as r38
    from projects.tfsn_consequence_value_iteration.pointmaze.fields import TaskFields

    r38.verify_handoff()
    r38.configure_seed(seed)
    planner = transfer.load_runtime("full", "final", device)
    if transfer.TASK.env_id != value["environment_id"]:
        raise RuntimeError("the bound FetchPush task no longer matches the R39 protocol")
    env = transfer.make_env(transfer.TASK, value["primitive_steps_per_episode"])
    executor = transfer.executor_instance()
    horizon = int(transfer.PROTOCOL["derived_command_horizon"])
    rows = []
    try:
        for goal_index, raw_goal in enumerate(panel["goals_xyz"]):
            goal = np.asarray(raw_goal, np.float64)
            planner.reset_task_memory()
            fields = TaskFields(planner.sigma, 2)
            successes = []
            first = None
            for episode in range(value["episodes_per_goal"]):
                observation = transfer._reset(
                    env, value["panel"]["reset_seed"] + goal_index * 10_000 + episode
                )
                transfer.set_hidden_goal(env, goal)
                transfer.hide_native_target(env)
                planner.begin_episode()
                episode_success = False
                for command_index in range(horizon):
                    state, _xy, _view = transfer.state_from_observation(observation)
                    command, _diagnostic = planner.choose(state, command_index, fields)
                    primitive, path_xy, rewards = transfer._execute(
                        env, executor, command, hidden_goal=goal
                    )
                    observation = env.unwrapped._get_obs()
                    endpoint = primitive[-1]
                    planner.observe_transition(state, command, endpoint)
                    fields.extend(path_xy, rewards)
                    planner.observe_passage(path_xy, rewards)
                    episode_success = episode_success or bool(np.any(rewards > 0))
                planner.end_episode(fields.contacted, endpoint[:2])
                if episode_success and first is None:
                    first = episode
                successes.append(bool(episode_success))
            row = {
                "goal_index": int(goal_index),
                "goal_xyz": goal.tolist(),
                "first_contact_episode": first,
                "first_contact_episode_zero_based": first,
                "successes": successes,
                "acquired": first is not None,
                "conditional_return": (
                    float(np.mean(successes[first + 1:]))
                    if first is not None and first + 1 < len(successes)
                    else None
                ),
                "conditional_return_episode_count": (
                    len(successes) - first - 1 if first is not None else 0
                ),
                "planner_diagnostics": planner.diagnostics(),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    finally:
        env.close()
    report = {
        "schema_version": 1,
        "protocol_id": value["protocol_id"],
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "panel": str(panel_path.resolve()),
        "panel_sha256": sha256(panel_path),
        "system": "TF-SN",
        "preparation_seed": int(seed),
        "preparation": value["tfsn_preparations"][str(seed)],
        "evaluation_environment_steps": value[
            "evaluation_environment_steps_per_system_seed"
        ],
        "evaluation_attempts": 1,
        "evaluation_device": str(device),
        "task_gradient_updates": 0,
        "hidden_goal_accessed_by_evaluator": True,
        "hidden_goal_accessed_by_planner_executor_or_models": False,
        "estimands": _seed_estimands(rows, value["episodes_per_goal"]),
        "rows": rows,
    }
    atomic_json(paths["summary"], report)
    print(json.dumps(report, indent=2))
    return report


def _distribution(values: list[float]) -> dict:
    array = np.asarray(values, np.float64)
    return {
        "seed_values": [float(item) for item in array],
        "mean": float(array.mean()),
        "sample_standard_deviation": float(array.std(ddof=1)),
        "minimum": float(array.min()),
        "maximum": float(array.max()),
        "seed_count": int(len(array)),
    }


def aggregate() -> dict:
    value = protocol()
    panel_path, _panel = _load_panel(value)
    mega_reports, tfsn_reports = [], []
    for pairing in value["paired_seed_indices"]:
        mega_path = mega_seed_paths(pairing["mega_training_seed"], value)["eval_summary"]
        tfsn_path = tfsn_seed_paths(pairing["tfsn_preparation_seed"], value)["summary"]
        if not mega_path.is_file() or not tfsn_path.is_file():
            raise RuntimeError("all six R39 system-seed evaluations are required")
        mega_reports.append(json.loads(mega_path.read_text()))
        tfsn_reports.append(json.loads(tfsn_path.read_text()))
    names = (
        "acquisition_at_1",
        "acquisition_at_5",
        "final_acquisition_rate",
        "mean_end_to_end_success",
    )
    systems = {}
    for label, reports in (("TF-SN", tfsn_reports), ("MEGA", mega_reports)):
        systems[label] = {
            name: _distribution([float(item["estimands"][name]) for item in reports])
            for name in names
        }
        conditional = [
            float(item["estimands"]["task_mean_conditional_return"])
            for item in reports
            if item["estimands"]["task_mean_conditional_return"] is not None
        ]
        systems[label]["task_mean_conditional_return"] = (
            _distribution(conditional) if conditional else None
        )
    paired = {
        name: _distribution([
            float(tfsn["estimands"][name]) - float(mega["estimands"][name])
            for tfsn, mega in zip(tfsn_reports, mega_reports)
        ])
        for name in names
    }
    report = {
        "schema_version": 1,
        "protocol_id": value["protocol_id"],
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "panel": str(panel_path.resolve()),
        "panel_sha256": sha256(panel_path),
        "headline_estimand": "equal_seed_mean_final_acquisition_rate",
        "systems": systems,
        "paired_descriptive_TF_SN_minus_MEGA": paired,
        "pairing": value["paired_seed_indices"],
        "all_prespecified_seeds_included": True,
        "confidence_intervals_or_hypothesis_tests": False,
        "end_to_end_success_interpretation": (
            "secondary_search_process_metric_not_method_capacity_because_failed_"
            "pre_acquisition_episodes_are_included"
        ),
        "task_gradient_updates": 0,
        "evaluation_environment_steps_total": 6 * value[
            "evaluation_environment_steps_per_system_seed"
        ],
    }
    atomic_json(result_paths(value)["aggregate"], report)
    print(json.dumps(report, indent=2))
    return report


def audit() -> dict:
    value = protocol()
    vendor = verify_vendor()
    checks = {
        "vendor_intact": vendor["vendor_intact"],
        "fetch_vendor_exists": FETCH_VENDOR_ROOT.is_dir(),
        "upstream_clone_exists": UPSTREAM_CLONE.is_dir(),
        "upstream_train_hash": sha256(UPSTREAM_CLONE / "experiments/mega/train_mega.py")
        == value["source_pins"]["upstream_train_mega_sha256"],
        "upstream_commands_hash": sha256(
            UPSTREAM_CLONE / "experiments/mega/commands_for_experiments.txt"
        ) == value["source_pins"]["upstream_commands_sha256"],
        "vendor_hash_manifest": sha256(VENDOR_ROOT / "SHA256SUMS")
        == value["source_pins"]["vendor_SHA256SUMS_sha256"],
        "pointmaze_adapter_pin": sha256(
            SG_ROOT / "scripts/pointmaze/mega/agent.py"
        ) == value["source_pins"]["existing_pointmaze_agent_adapter_sha256"],
        "r38_protocol": sha256(resolve(value["tfsn_source_protocol"]))
        == value["tfsn_source_protocol_sha256"],
    }
    for item in value["previous_panels"]:
        checks[f"previous_panel_{Path(item['path']).stem}"] = (
            sha256(resolve(item["path"])) == item["sha256"]
        )
    for seed, preparation in value["tfsn_preparations"].items():
        checks[f"tfsn_preparation_{seed}"] = (
            sha256(resolve(preparation["summary"])) == preparation["summary_sha256"]
        )
    failed = sorted(name for name, passed in checks.items() if not passed)
    panel_frozen = result_paths(value)["panel"].is_file()
    if panel_frozen:
        _verify_panel(value, json.loads(result_paths(value)["panel"].read_text()))
    report = {
        "schema_version": 1,
        "protocol_id": value["protocol_id"],
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "passed": not failed,
        "checks": checks,
        "failed": failed,
        "vendor": vendor,
        "expensive_work_started": False,
        "panel_frozen": panel_frozen,
        "next_action": (
            "train_three_MEGA_seeds"
            if panel_frozen else "freeze_panel_then_train_three_MEGA_seeds"
        ),
    }
    atomic_json(result_paths(value)["audit"], report)
    print(json.dumps(report, indent=2))
    if failed:
        raise RuntimeError(f"R39 MEGA audit failed: {failed}")
    return report


def smoke() -> dict:
    """Interface-only smoke; performs no training and reads no panel outcomes."""
    value = protocol()
    legacy = LegacyFetchPushEnv(
        value["environment_id"], value["mega_native_episode_steps"],
        value["success_radius_m"],
    )
    try:
        legacy.seed(39001)
        observation = legacy.reset()
        next_observation, reward, done, info = legacy.step(
            np.zeros(legacy.action_space.shape, np.float32)
        )
        checks = {
            "observation_shape": observation["observation"].shape == (25,),
            "goal_shape": observation["achieved_goal"].shape == (3,),
            "action_shape": legacy.action_space.shape == (4,),
            "step_observation_shape": next_observation["observation"].shape == (25,),
            "legacy_reward": reward in (-1.0, 0.0),
            "legacy_done": isinstance(done, bool),
            "success_info": "is_success" in info,
        }
    finally:
        legacy.close()
    memory = TaskArchive.from_training(np.zeros((20, 3), np.float32))
    memory.append([np.ones(3, np.float32), np.full(3, 2.0, np.float32)])
    sample = memory.sample(50, np.random.default_rng(1))
    checks.update({
        "archive_updates": memory.size == 22 and memory.added_count == 2,
        "archive_sampling": sample.shape == (50, 3),
    })
    failed = sorted(name for name, passed in checks.items() if not passed)
    report = {
        "protocol_id": value["protocol_id"],
        "passed": not failed,
        "checks": checks,
        "training_environment_steps": 0,
        "evaluation_environment_steps": 1,
        "outcome_bearing": False,
    }
    print(json.dumps(report, indent=2))
    if failed:
        raise RuntimeError(f"R39 MEGA smoke failed: {failed}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("audit")
    subparsers.add_parser("freeze-panel")
    subparsers.add_parser("smoke")
    subparsers.add_parser("status")
    subparsers.add_parser("aggregate")
    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--training-seed", type=int, required=True)
    train_parser.add_argument("--device", default="cuda")
    mega_parser = subparsers.add_parser("evaluate-mega")
    mega_parser.add_argument("--training-seed", type=int, required=True)
    mega_parser.add_argument("--device", default="cuda")
    tfsn_parser = subparsers.add_parser("evaluate-tfsn")
    tfsn_parser.add_argument("--preparation-seed", type=int, required=True)
    tfsn_parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.command == "audit":
        audit()
    elif args.command == "freeze-panel":
        freeze_panel()
    elif args.command == "smoke":
        smoke()
    elif args.command == "status":
        training_status()
    elif args.command == "train":
        train(args.training_seed, args.device)
    elif args.command == "evaluate-mega":
        evaluate_mega_seed(args.training_seed, args.device)
    elif args.command == "evaluate-tfsn":
        evaluate_tfsn_seed(args.preparation_seed, args.device)
    elif args.command == "aggregate":
        aggregate()


if __name__ == "__main__":
    main()
