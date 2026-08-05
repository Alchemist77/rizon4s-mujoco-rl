from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", os.environ.get("MUJOCO_GL", "glfw"))

import gymnasium as gym
import numpy as np

# Import registers custom gym IDs.
import panda_mujoco_gym  # noqa: F401

try:
    from stable_baselines3 import HerReplayBuffer
except Exception:  # pragma: no cover
    from stable_baselines3.her.her_replay_buffer import HerReplayBuffer

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_ID = "Rizon4sPickAndPlaceSparse-v0"


def make_env(env_id: str = DEFAULT_ENV_ID, rank: int = 0, seed: int = 0, fixed_task: bool = False, render_mode: str | None = None, width: int = 1280, height: int = 720,):
    def _init():
        import panda_mujoco_gym
        env = gym.make(
            env_id,
            fixed_task=fixed_task,
            seed=seed + rank,
            render_mode=render_mode,
            width=width,
            height=height,
        )
        env.reset(seed=seed + rank)
        return Monitor(env)
    return _init


def her_kwargs(n_sampled_goal: int = 4) -> dict[str, Any]:
    return {
        "replay_buffer_class": HerReplayBuffer,
        "replay_buffer_kwargs": {
            "n_sampled_goal": n_sampled_goal,
            "goal_selection_strategy": "future",
        },
    }


class SuccessEvalCallback(BaseCallback):
    """Lightweight evaluator that prints and logs success rate."""

    def __init__(self, env_id: str, eval_freq: int, n_eval_episodes: int, seed: int, fixed_task: bool, save_path: str, verbose: int = 1):
        super().__init__(verbose)
        self.env_id = env_id
        self.eval_freq = int(eval_freq)
        self.n_eval_episodes = int(n_eval_episodes)
        self.seed = int(seed)
        self.fixed_task = bool(fixed_task)
        self.save_path = Path(save_path)
        self.best_success = -1.0

    def _on_step(self) -> bool:
        if self.eval_freq <= 0 or self.n_calls % self.eval_freq != 0:
            return True
        env = make_env(self.env_id, seed=self.seed + 10_000, fixed_task=self.fixed_task)()
        successes, returns, lengths = [], [], []
        for ep in range(self.n_eval_episodes):
            obs, info = env.reset(seed=self.seed + 10_000 + ep)
            done = False
            total_r = 0.0
            steps = 0
            last_info = {}
            while not done and steps < 200:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, last_info = env.step(action)
                done = bool(terminated or truncated)
                total_r += float(reward)
                steps += 1
            successes.append(float(last_info.get("is_success", 0.0)))
            returns.append(total_r)
            lengths.append(steps)
        env.close()
        success_rate = float(np.mean(successes))
        mean_return = float(np.mean(returns))
        mean_len = float(np.mean(lengths))
        self.logger.record("eval/success_rate", success_rate)
        self.logger.record("eval/mean_return", mean_return)
        self.logger.record("eval/mean_ep_length", mean_len)
        if self.verbose:
            print(f"[EVAL] step={self.num_timesteps} success={success_rate:.3f} return={mean_return:.2f} len={mean_len:.1f}")
        if success_rate > self.best_success:
            self.best_success = success_rate
            self.save_path.mkdir(parents=True, exist_ok=True)
            self.model.save(str(self.save_path / "best_model"))
            if self.verbose:
                print(f"[EVAL] saved new best model to {self.save_path / 'best_model.zip'}")
        return True
