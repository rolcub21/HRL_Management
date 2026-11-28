"""Unshaped OGBench AntMaze Large dynamics for R24 command training."""

from __future__ import annotations

from typing import Optional

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import ogbench

from .core import policy_observation


class OutcomeCommandEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(
        self,
        reset_xy: np.ndarray,
        command_steps: int = 100,
        physical_steps: int = 1000,
    ) -> None:
        self.reset_xy = np.asarray(reset_xy, np.float64).reshape(-1, 2)
        self.command_steps = int(command_steps)
        self.physical_steps = int(physical_steps)
        self.maze_env = ogbench.make_env_and_datasets(
            "antmaze-large-navigate-v0",
            env_only=True,
            terminate_at_goal=False,
            success_timing="post",
            max_episode_steps=self.physical_steps,
        )
        self.native = self.maze_env.unwrapped
        self.action_space = self.maze_env.action_space
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(32,), dtype=np.float32
        )
        self._native_observation = np.zeros(29, np.float64)
        self._goal = np.zeros(2, np.float64)
        self._physical_elapsed = 0

    @property
    def native_observation(self) -> np.ndarray:
        return self._native_observation.astype(np.float32, copy=True)

    @property
    def physical_elapsed(self) -> int:
        return self._physical_elapsed

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        options = {} if options is None else dict(options)
        reset = options.get("reset_xy")
        if reset is None:
            reset = self.reset_xy[int(self.np_random.integers(len(self.reset_xy)))]
        reset = np.asarray(reset, np.float64).reshape(2)
        reset_ij = tuple(int(value) for value in self.native.xy_to_ij(reset))
        task_info = {
            "task_name": "reward_free_executor_reset",
            "init_ij": reset_ij,
            "goal_ij": reset_ij,
        }
        observation, info = self.maze_env.reset(
            seed=seed, options={"task_info": task_info}
        )
        self.native.set_xy(reset)
        self._native_observation = np.asarray(self.native.get_ob(), np.float64)
        self._physical_elapsed = 0
        self.set_goal(reset)
        return policy_observation(
            self._native_observation, self._goal, self.command_steps, self.command_steps
        ), dict(info, native_task_row_accessed=False)

    def set_goal(self, target_xy: np.ndarray) -> np.ndarray:
        self._goal = np.asarray(target_xy, np.float64).reshape(2).copy()
        self.native.set_goal(goal_xy=self._goal)
        return policy_observation(
            self._native_observation, self._goal, self.command_steps, self.command_steps
        )

    def step_command(
        self, action: np.ndarray, target_xy: np.ndarray, remaining_after: int
    ) -> tuple[np.ndarray, bool, bool, dict]:
        observation, _native_reward, terminated, truncated, info = self.maze_env.step(
            np.asarray(action, np.float64)
        )
        self._native_observation = np.asarray(observation, np.float64)
        self._physical_elapsed += 1
        policy = policy_observation(
            self._native_observation,
            target_xy,
            remaining_after,
            self.command_steps,
        )
        info = dict(info)
        info["native_task_reward_consumed"] = False
        return policy, bool(terminated), bool(truncated), info

    def step(self, action):
        raise RuntimeError("R24 uses step_command so remaining time is explicit")

    @property
    def torso_height(self) -> float:
        body = self.native.model.body("torso").id
        return float(self.native.data.xpos[body, 2])

    @property
    def torso_uprightness(self) -> float:
        body = self.native.model.body("torso").id
        return float(self.native.data.xmat[body].reshape(3, 3)[2, 2])

    def close(self) -> None:
        self.maze_env.close()
        super().close()
