"""Environment construction utilities for the two experiment suites.

This module centralizes wrappers so training and evaluation use the same environment
logic, except for intentional differences such as unclipped Breakout evaluation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def register_atari_envs() -> None:
    """Register ALE Atari environments with Gymnasium when ale-py is installed."""
    try:
        import ale_py
        import gymnasium as gym
    except ImportError as exc:
        raise RuntimeError(
            "Atari support is not installed. Run `uv sync` after installing the project dependencies."
        ) from exc

    register_envs = getattr(gym, "register_envs", None)
    if callable(register_envs):
        register_envs(ale_py)


def make_breakout_env(
    *,
    env_id: str,
    seed: int,
    n_envs: int,
    monitor_dir: str | Path | None,
    clip_reward: bool,
    terminal_on_life_loss: bool,
    frame_stack: int = 4,
    render_mode: str | None = None,
):
    """Create the Atari Breakout vector environment used for DQN.

    The two ablation knobs in the report, reward clipping and life-loss termination,
    are passed through `wrapper_kwargs` so the only difference between variants is
    the preprocessing choice under study.
    """
    register_atari_envs()
    try:
        from stable_baselines3.common.env_util import make_atari_env
        from stable_baselines3.common.vec_env import VecFrameStack
    except ImportError as exc:
        raise RuntimeError(
            "Stable-Baselines3 Atari helpers are missing. Run `uv sync` first."
        ) from exc

    wrapper_kwargs = {
        "clip_reward": clip_reward,
        "terminal_on_life_loss": terminal_on_life_loss,
    }
    # Stable-Baselines3 applies standard Atari preprocessing before frame stacking.
    env = make_atari_env(
        env_id,
        n_envs=n_envs,
        seed=seed,
        monitor_dir=str(monitor_dir) if monitor_dir else None,
        wrapper_kwargs=wrapper_kwargs,
        env_kwargs={"render_mode": render_mode} if render_mode else None,
    )
    return VecFrameStack(env, n_stack=frame_stack)


def make_bipedal_env(
    *,
    env_id: str,
    seed: int,
    n_envs: int,
    monitor_dir: str | Path | None,
    hardcore: bool,
    normalize: bool,
    training: bool,
    vecnormalize_path: str | Path | None = None,
    norm_reward: bool = True,
    render_mode: str | None = None,
):
    """Create the BipedalWalker vector environment used for PPO/SAC.

    `hardcore` controls the terrain distribution. `VecNormalize` statistics are
    saved after training and reloaded for evaluation so test returns use the same
    observation scaling learned during training.
    """
    try:
        from stable_baselines3.common.env_util import make_vec_env
        from stable_baselines3.common.vec_env import VecNormalize
    except ImportError as exc:
        raise RuntimeError("Stable-Baselines3 is missing. Run `uv sync` first.") from exc

    env = make_vec_env(
        env_id,
        n_envs=n_envs,
        seed=seed,
        monitor_dir=str(monitor_dir) if monitor_dir else None,
        env_kwargs={
            "hardcore": hardcore,
            **({"render_mode": render_mode} if render_mode else {}),
        },
    )
    if not normalize:
        return env

    if vecnormalize_path:
        # Evaluation reloads normalization statistics from the training run.
        env = VecNormalize.load(str(vecnormalize_path), env)
    else:
        # Training starts with fresh running statistics for observations and rewards.
        env = VecNormalize(env, norm_obs=True, norm_reward=norm_reward, clip_obs=10.0)
    env.training = training
    env.norm_reward = norm_reward if training else False
    return env


def close_env(env: Any) -> None:
    """Close vector environments without masking the original command result."""
    try:
        env.close()
    except Exception:
        pass


def maybe_record_video(
    env: Any,
    *,
    enabled: bool,
    video_folder: str | Path,
    name_prefix: str,
    video_length: int,
):
    """Wrap a VecEnv so the first evaluation rollout is saved as an MP4."""
    if not enabled:
        return env
    try:
        from stable_baselines3.common.vec_env import VecVideoRecorder
    except ImportError as exc:
        raise RuntimeError("Stable-Baselines3 video helpers are missing. Run `uv sync`.") from exc

    Path(video_folder).mkdir(parents=True, exist_ok=True)
    return VecVideoRecorder(
        env,
        video_folder=str(video_folder),
        record_video_trigger=lambda step: step == 0,
        video_length=video_length,
        name_prefix=name_prefix,
    )
