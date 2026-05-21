"""Evaluation routines for saved reinforcement learning models.

Evaluation reloads completed run metadata, reconstructs the correct environment,
rolls out deterministic policies, and writes per-episode rows. The report tables and
figures are computed from these CSV rows.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from .envs import close_env, make_bipedal_env, make_breakout_env, maybe_record_video
from .utils import ensure_dir, read_json, slugify, timestamp


def _load_algo_class(algo: str):
    """Map a metadata algorithm name to the Stable-Baselines3 class."""
    from stable_baselines3 import DQN, PPO, SAC

    classes = {"dqn": DQN, "ppo": PPO, "sac": SAC}
    return classes[algo]


def discover_metadata(results_dir: str | Path, run_id: str | None = None) -> list[dict[str, Any]]:
    """Find completed training runs in the results directory."""
    root = Path(results_dir)
    candidates = sorted(root.glob("runs/*/metadata.json"))
    metadata = [read_json(path) for path in candidates]
    metadata = [item for item in metadata if item.get("status") == "completed"]
    if run_id:
        metadata = [item for item in metadata if item.get("run_id") == run_id]
    return metadata


def evaluate_runs(
    *,
    config: dict[str, Any],
    results_dir: str | Path,
    metadata_items: Iterable[dict[str, Any]],
    n_eval_episodes: int | None,
    device: str,
    record_video: bool = True,
    video_length: int = 2000,
) -> Path:
    """Evaluate trained models and write one timestamped CSV plus evaluation_latest.csv."""
    rows: list[dict[str, Any]] = []
    for metadata in metadata_items:
        # Each metadata item describes one trained model. BipedalWalker models expand
        # to two evaluation environments: normal and hardcore terrain.
        rows.extend(
            evaluate_one_run(
                config=config,
                metadata=metadata,
                n_eval_episodes=n_eval_episodes,
                device=device,
                results_dir=results_dir,
                record_video=record_video,
                video_length=video_length,
            )
        )

    eval_dir = ensure_dir(Path(results_dir) / "evaluations")
    output_path = eval_dir / f"evaluation_{timestamp()}.csv"
    latest_path = eval_dir / "evaluation_latest.csv"
    # A long-form CSV makes later aggregation flexible: tables, violin plots, and
    # seed-level summaries are all derived from the same episode rows.
    fieldnames = [
        "run_id",
        "suite",
        "env_id",
        "algo",
        "variant",
        "seed",
        "train_timesteps",
        "eval_env",
        "episode",
        "return",
        "length",
        "wall_time_sec",
        "model_path",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    pd.DataFrame(rows, columns=fieldnames).to_csv(latest_path, index=False)
    return output_path


def evaluate_one_run(
    *,
    config: dict[str, Any],
    metadata: dict[str, Any],
    n_eval_episodes: int | None,
    device: str,
    results_dir: str | Path,
    record_video: bool,
    video_length: int,
) -> list[dict[str, Any]]:
    """Evaluate one saved run under the appropriate suite-specific protocol."""
    suite = metadata["suite"]
    if suite == "breakout":
        episodes = n_eval_episodes or int(config["breakout"]["eval_episodes"])
        return _evaluate_breakout(
            config, metadata, episodes, device, results_dir, record_video, video_length
        )
    if suite == "bipedal":
        episodes = n_eval_episodes or int(config["bipedal"]["eval_episodes"])
        rows: list[dict[str, Any]] = []
        for eval_name, eval_config in config["bipedal"]["eval_envs"].items():
            rows.extend(
                _evaluate_bipedal(
                    config,
                    metadata,
                    eval_name,
                    eval_config,
                    episodes,
                    device,
                    results_dir,
                    record_video,
                    video_length,
                )
            )
        return rows
    raise ValueError(f"Unknown suite in metadata: {suite}")


def _evaluate_breakout(
    config: dict[str, Any],
    metadata: dict[str, Any],
    episodes: int,
    device: str,
    results_dir: str | Path,
    record_video: bool,
    video_length: int,
) -> list[dict[str, Any]]:
    """Evaluate Breakout as full-game score regardless of training preprocessing."""
    eval_env = "breakout_game_score"
    env = make_breakout_env(
        env_id=config["breakout"]["env_id"],
        seed=int(metadata["seed"]) + 10000,
        n_envs=1,
        monitor_dir=None,
        clip_reward=False,
        terminal_on_life_loss=False,
        frame_stack=int(config["breakout"].get("frame_stack", 4)),
        render_mode="rgb_array" if record_video else None,
    )
    env = _wrap_video(env, metadata, eval_env, results_dir, record_video, video_length)
    try:
        model = _load_algo_class(metadata["algo"]).load(metadata["model_path"], env=env, device=device)
        return _rollout_rows(
            model=model,
            env=env,
            metadata=metadata,
            eval_env=eval_env,
            episodes=episodes,
            max_steps_per_episode=int(
                config["breakout"].get("eval_max_steps_per_episode", 100000)
            ),
        )
    finally:
        close_env(env)


def _evaluate_bipedal(
    config: dict[str, Any],
    metadata: dict[str, Any],
    eval_name: str,
    eval_config: dict[str, Any],
    episodes: int,
    device: str,
    results_dir: str | Path,
    record_video: bool,
    video_length: int,
) -> list[dict[str, Any]]:
    """Evaluate BipedalWalker on one requested terrain using saved normalization."""
    eval_env = f"bipedal_{eval_name}"
    env = make_bipedal_env(
        env_id=config["bipedal"]["env_id"],
        seed=int(metadata["seed"]) + 10000,
        n_envs=1,
        monitor_dir=None,
        hardcore=bool(eval_config["hardcore"]),
        normalize=bool(metadata.get("normalize", True)),
        training=False,
        vecnormalize_path=metadata.get("vecnormalize_path"),
        norm_reward=False,
        render_mode="rgb_array" if record_video else None,
    )
    env = _wrap_video(env, metadata, eval_env, results_dir, record_video, video_length)
    try:
        model = _load_algo_class(metadata["algo"]).load(metadata["model_path"], env=env, device=device)
        return _rollout_rows(
            model=model,
            env=env,
            metadata=metadata,
            eval_env=eval_env,
            episodes=episodes,
            max_steps_per_episode=int(
                eval_config.get(
                    "max_steps_per_episode",
                    config["bipedal"].get("eval_max_steps_per_episode", 5000),
                )
            ),
        )
    finally:
        close_env(env)


def _rollout_rows(
    model,
    env,
    metadata: dict[str, Any],
    eval_env: str,
    episodes: int,
    max_steps_per_episode: int = 5000,
):
    """Roll out a deterministic policy and return one record per completed episode."""
    start = time.time()
    obs = env.reset()
    current_returns = [0.0 for _ in range(env.num_envs)]
    current_lengths = [0 for _ in range(env.num_envs)]
    rows: list[dict[str, Any]] = []
    # The guard prevents a broken wrapper from running forever if episodes never end.
    guard_steps = max(10000, episodes * max_steps_per_episode)
    total_steps = 0

    while len(rows) < episodes and total_steps < guard_steps:
        action, _ = model.predict(obs, deterministic=True)
        obs, rewards, dones, _infos = env.step(action)
        total_steps += env.num_envs
        for env_index in range(env.num_envs):
            current_returns[env_index] += float(rewards[env_index])
            current_lengths[env_index] += 1
            if dones[env_index]:
                # Store raw episode outcomes; report-specific aggregation is handled
                # later in plotting/export code.
                rows.append(
                    {
                        "run_id": metadata["run_id"],
                        "suite": metadata["suite"],
                        "env_id": metadata["env_id"],
                        "algo": metadata["algo"],
                        "variant": metadata["variant"],
                        "seed": metadata["seed"],
                        "train_timesteps": metadata["train_timesteps"],
                        "eval_env": eval_env,
                        "episode": len(rows),
                        "return": current_returns[env_index],
                        "length": current_lengths[env_index],
                        "wall_time_sec": round(time.time() - start, 3),
                        "model_path": metadata["model_path"],
                    }
                )
                current_returns[env_index] = 0.0
                current_lengths[env_index] = 0
                if len(rows) >= episodes:
                    break

    if len(rows) < episodes:
        raise RuntimeError(
            f"Evaluation for {metadata['run_id']} ended after {total_steps} steps with "
            f"{len(rows)}/{episodes} episodes. Check the environment wrapper."
        )
    return rows


def _wrap_video(
    env,
    metadata: dict[str, Any],
    eval_env: str,
    results_dir: str | Path,
    record_video: bool,
    video_length: int,
):
    """Optionally wrap an evaluation environment to save one rollout video."""
    prefix = slugify(f"{metadata['run_id']}_{eval_env}")
    video_folder = Path(results_dir) / "videos" / prefix
    return maybe_record_video(
        env,
        enabled=record_video,
        video_folder=video_folder,
        name_prefix=prefix,
        video_length=video_length,
    )
