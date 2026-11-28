"""Hash-pinned official CRL executor and reward-free OGBench environment."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

from projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.audit_executor import (
    create_agent,
    sha256,
)
from projects.tfsn_consequence_value_iteration.shared.settings import (
    COMMAND_STEPS,
)


STATE_DIM = 29
ACTION_DIM = 8


class OfficialCRLExecutor:
    """Expose the official OGBench CRL checkpoint as an absolute-XY executor."""

    def __init__(
        self,
        executor_record: Path,
        train_dataset: Path,
        expected_checkpoint_sha256: str,
        seed: int,
    ) -> None:
        import flax.serialization
        import jax

        record = json.loads(Path(executor_record).read_text())
        checkpoint = Path(record["checkpoint"]).resolve()
        flags_path = Path(record["flags"]).resolve()
        if record.get("checkpoint_sha256") != expected_checkpoint_sha256:
            raise RuntimeError("executor record points to another checkpoint")
        if sha256(checkpoint) != expected_checkpoint_sha256:
            raise RuntimeError("official CRL checkpoint hash changed")
        if sha256(flags_path) != record["flags_sha256"]:
            raise RuntimeError("official CRL flags changed")
        flags = json.loads(flags_path.read_text())
        agent = create_agent(flags, Path(train_dataset))
        with checkpoint.open("rb") as stream:
            payload = pickle.load(stream)
        self.agent = flax.serialization.from_state_dict(agent, payload["agent"])
        self._jax = jax
        self._key = jax.random.PRNGKey(int(seed))
        self._action = jax.jit(
            lambda observation, goal, key: self.agent.sample_actions(
                observation, goal, seed=key, temperature=0.0
            )
        )
        self.checkpoint = checkpoint
        self.checkpoint_sha256 = expected_checkpoint_sha256
        self._command_goal = None

    def reset_seed(self, seed: int) -> None:
        """Make every collection task replayable independent of resume point."""
        self._key = self._jax.random.PRNGKey(int(seed))

    def begin_command(
        self, start_state: np.ndarray, command_xy: np.ndarray
    ) -> None:
        """Freeze the full CRL goal observation at the command boundary."""
        goal = np.asarray(start_state, dtype=np.float32).reshape(STATE_DIM).copy()
        goal[:2] = np.asarray(command_xy, dtype=np.float32).reshape(2)
        self._command_goal = goal

    def begin_native_goal(self, goal_observation: np.ndarray) -> None:
        """Use OGBench's full native goal observation for a direct baseline."""
        goal = np.asarray(goal_observation, dtype=np.float32).reshape(STATE_DIM)
        if not np.isfinite(goal).all():
            raise RuntimeError("invalid OGBench native goal observation")
        self._command_goal = goal.copy()

    def action(self, state: np.ndarray, command_xy: np.ndarray) -> np.ndarray:
        state = np.asarray(state, dtype=np.float32).reshape(STATE_DIM)
        command_xy = np.asarray(command_xy, dtype=np.float32).reshape(2)
        if self._command_goal is None:
            raise RuntimeError("begin_command must precede CRL action queries")
        goal = self._command_goal
        self._key, step_key = self._jax.random.split(self._key)
        action = np.asarray(
            self._action(state[None], goal[None], step_key)
        )[0].astype(np.float32, copy=False)
        if action.shape != (ACTION_DIM,) or not np.isfinite(action).all():
            raise RuntimeError("official CRL executor emitted an invalid action")
        return action


class RewardFreeLargeEnv:
    """Fresh-reset OGBench dynamics with task reward and native tasks ignored."""

    def __init__(self, max_episode_steps: int = 10_000_000) -> None:
        import ogbench

        self.env = ogbench.make_env_and_datasets(
            "antmaze-large-navigate-v0",
            env_only=True,
            terminate_at_goal=False,
            success_timing="post",
            max_episode_steps=int(max_episode_steps),
        )
        self.native = self.env.unwrapped
        if bool(self.native._terminate_at_goal):
            raise RuntimeError("reward-free preparation environment terminates at goal")

    def reset_xy(self, xy: np.ndarray, seed: int) -> np.ndarray:
        xy = np.asarray(xy, dtype=np.float64).reshape(2)
        cell = tuple(int(value) for value in self.native.xy_to_ij(xy))
        task_info = {
            "task_name": "reward_free_tfsn_preparation_reset",
            "init_ij": cell,
            "goal_ij": cell,
        }
        self.env.reset(seed=int(seed), options={"task_info": task_info})
        self.native.set_xy(xy)
        self.native.set_goal(goal_xy=xy)
        state = np.asarray(self.native.get_ob(), dtype=np.float32)
        if state.shape != (STATE_DIM,) or not np.isfinite(state).all():
            raise RuntimeError("invalid OGBench preparation reset state")
        if not np.allclose(state[:2], xy, rtol=0.0, atol=1e-5):
            raise RuntimeError("OGBench preparation reset XY changed")
        return state

    def reset_native_task(
        self, task_id: int, seed: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Reset one native task only when an evaluation protocol authorizes it."""
        observation, info = self.env.reset(
            seed=int(seed), options={"task_id": int(task_id)}
        )
        state = np.asarray(observation, dtype=np.float32)
        goal = np.asarray(self.native.cur_goal_xy, dtype=np.float32).reshape(2)
        if state.shape != (STATE_DIM,) or not np.isfinite(state).all():
            raise RuntimeError("invalid OGBench native-task reset state")
        if not np.isfinite(goal).all():
            raise RuntimeError("invalid OGBench native-task goal")
        if "goal" not in info:
            raise RuntimeError("OGBench native-task reset omitted its goal")
        return state, goal

    def execute(
        self,
        executor: OfficialCRLExecutor,
        start_state: np.ndarray,
        command_xy: np.ndarray,
    ) -> np.ndarray:
        command_xy = np.asarray(command_xy, dtype=np.float32).reshape(2)
        executor.begin_command(start_state, command_xy)
        self.native.set_goal(goal_xy=command_xy)
        trajectory = [np.asarray(start_state, dtype=np.float32).reshape(STATE_DIM)]
        for step in range(COMMAND_STEPS):
            action = executor.action(trajectory[-1], command_xy)
            observation, _reward, terminated, truncated, _info = self.env.step(action)
            state = np.asarray(observation, dtype=np.float32).reshape(STATE_DIM)
            if not np.isfinite(state).all():
                raise RuntimeError("non-finite OGBench command state")
            if terminated or truncated:
                raise RuntimeError(
                    "reward-free environment ended before the fixed command contract "
                    f"at primitive step {step + 1}"
                )
            trajectory.append(state)
        return np.asarray(trajectory, dtype=np.float32)

    def close(self) -> None:
        self.env.close()
