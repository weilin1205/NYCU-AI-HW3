"""Training routines for all reported reinforcement learning runs.

Each completed run writes a model checkpoint plus metadata that records the suite,
algorithm, variant, seed, and paths. Evaluation and plotting use this metadata rather
than hard-coded file names, which keeps the experiment pipeline reproducible.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from .envs import close_env, make_bipedal_env, make_breakout_env
from .utils import ensure_dir, make_run_id, resolve_device, write_json


def train_suite(
    *,
    config: dict[str, Any],
    suite: str,
    seeds: list[int],
    device: str,
    results_dir: str | Path,
    timesteps: int | None = None,
    variants: list[str] | None = None,
    algos: list[str] | None = None,
    progress_bar: bool = True,
    sb3_verbose: int = 0,
    log_interval: int = 100,
    checkpoint_freq: int | None = None,
) -> list[dict[str, Any]]:
    """Train all requested experiment runs for a suite or for both suites."""
    device = resolve_device(device)
    if suite == "all":
        metadata: list[dict[str, Any]] = []
        for suite_name in ("breakout", "bipedal"):
            metadata.extend(
                train_suite(
                    config=config,
                    suite=suite_name,
                    seeds=seeds,
                    device=device,
                    results_dir=results_dir,
                    timesteps=timesteps,
                    variants=variants,
                    algos=algos,
                    progress_bar=progress_bar,
                    sb3_verbose=sb3_verbose,
                    log_interval=log_interval,
                    checkpoint_freq=checkpoint_freq,
                )
            )
        return metadata
    if suite == "breakout":
        return _train_breakout(
            config=config,
            seeds=seeds,
            device=device,
            results_dir=results_dir,
            timesteps=timesteps,
            variants=variants,
            progress_bar=progress_bar,
            sb3_verbose=sb3_verbose,
            log_interval=log_interval,
            checkpoint_freq=checkpoint_freq,
        )
    if suite == "bipedal":
        return _train_bipedal(
            config=config,
            seeds=seeds,
            device=device,
            results_dir=results_dir,
            timesteps=timesteps,
            algos=algos,
            variants=variants,
            progress_bar=progress_bar,
            sb3_verbose=sb3_verbose,
            log_interval=log_interval,
            checkpoint_freq=checkpoint_freq,
        )
    raise ValueError(f"Unknown suite: {suite}")


def run_smoke(
    *,
    config: dict[str, Any],
    device: str,
    results_dir: str | Path,
) -> list[dict[str, Any]]:
    """Run tiny trainings that verify Atari, Box2D, DQN, PPO, and SAC wiring."""
    smoke = config.get("smoke", {})
    output = Path(results_dir)
    metadata: list[dict[str, Any]] = []
    metadata.extend(
        _train_breakout(
            config=config,
            seeds=[0],
            device=resolve_device(device),
            results_dir=output,
            timesteps=int(smoke.get("breakout_timesteps", 64)),
            variants=["baseline"],
            progress_bar=False,
            smoke=True,
            sb3_verbose=0,
            log_interval=100,
            checkpoint_freq=None,
        )
    )
    metadata.extend(
        _train_bipedal(
            config=config,
            seeds=[0],
            device=resolve_device(device),
            results_dir=output,
            timesteps=int(smoke.get("bipedal_timesteps", 64)),
            algos=["ppo", "sac"],
            progress_bar=False,
            smoke=True,
            sb3_verbose=0,
            log_interval=100,
            checkpoint_freq=None,
        )
    )
    return metadata


def _train_breakout(
    *,
    config: dict[str, Any],
    seeds: list[int],
    device: str,
    results_dir: str | Path,
    timesteps: int | None,
    variants: list[str] | None,
    progress_bar: bool,
    sb3_verbose: int,
    log_interval: int,
    checkpoint_freq: int | None,
    smoke: bool = False,
) -> list[dict[str, Any]]:
    """Train DQN Breakout runs for each preprocessing variant and seed."""
    from stable_baselines3 import DQN

    suite_config = config["breakout"]
    selected_variants = variants or list(suite_config["variants"].keys())
    metadata_items: list[dict[str, Any]] = []
    for variant in selected_variants:
        if variant not in suite_config["variants"]:
            raise ValueError(f"Unknown Breakout variant {variant!r}")
        variant_config = suite_config["variants"][variant]
        for seed in seeds:
            train_steps = timesteps or int(suite_config["train_timesteps"])
            # One timestamped folder holds every artifact for this condition.
            run_id = make_run_id("breakout", "dqn", variant, seed)
            run_dir = ensure_dir(Path(results_dir) / "runs" / run_id)
            model_path = run_dir / "model.zip"
            checkpoint_dir = ensure_dir(run_dir / "checkpoints")
            monitor_dir = ensure_dir(run_dir / "monitor")
            env = make_breakout_env(
                env_id=suite_config["env_id"],
                seed=seed,
                n_envs=int(suite_config.get("n_envs", 1)),
                monitor_dir=monitor_dir,
                clip_reward=bool(variant_config["clip_reward"]),
                terminal_on_life_loss=bool(variant_config["terminal_on_life_loss"]),
                frame_stack=int(suite_config.get("frame_stack", 4)),
                render_mode=None,
            )
            try:
                hyperparams = dict(suite_config["dqn"])
                if smoke:
                    # Smoke tests shrink buffers and warm-up so a full learn/evaluate
                    # cycle completes quickly on CPU.
                    hyperparams.update(
                        {
                            "buffer_size": 1000,
                            "learning_starts": 8,
                            "batch_size": 16,
                            "target_update_interval": 32,
                        }
                    )
                model = DQN(
                    suite_config["policy"],
                    env,
                    tensorboard_log=str(run_dir / "tensorboard"),
                    seed=seed,
                    verbose=sb3_verbose,
                    device=device,
                    **hyperparams,
                )
                # Metadata makes later evaluation independent of the CLI arguments
                # that originally launched training.
                metadata = _base_metadata(
                    run_id=run_id,
                    suite="breakout",
                    algo="dqn",
                    variant=variant,
                    seed=seed,
                    env_id=suite_config["env_id"],
                    train_timesteps=train_steps,
                    run_dir=run_dir,
                    model_path=model_path,
                )
                metadata.update(
                    {
                        "documented_env_id": suite_config.get("documented_env_id"),
                        "clip_reward": bool(variant_config["clip_reward"]),
                        "terminal_on_life_loss": bool(variant_config["terminal_on_life_loss"]),
                        "frame_stack": int(suite_config.get("frame_stack", 4)),
                        "checkpoint_dir": str(checkpoint_dir),
                    }
                )
                write_json(run_dir / "metadata.json", {**metadata, "status": "running"})
                started = time.time()
                callback = _checkpoint_callback(
                    checkpoint_dir=checkpoint_dir,
                    name_prefix=run_id,
                    checkpoint_freq=checkpoint_freq
                    or int(suite_config.get("checkpoint_freq_timesteps", 250000)),
                    n_envs=int(suite_config.get("n_envs", 1)),
                    save_vecnormalize=False,
                    enabled=not smoke,
                )
                print(
                    f"[train] {run_id}: {train_steps} timesteps on {device}; "
                    f"checkpoints every {checkpoint_freq or suite_config.get('checkpoint_freq_timesteps')}",
                    flush=True,
                )
                model.learn(
                    total_timesteps=train_steps,
                    progress_bar=progress_bar,
                    log_interval=log_interval,
                    callback=callback,
                )
                model.save(str(model_path))
                metadata.update(
                    {
                        "status": "completed",
                        "wall_time_sec": round(time.time() - started, 3),
                    }
                )
                write_json(run_dir / "metadata.json", metadata)
                metadata_items.append(metadata)
            finally:
                close_env(env)
    return metadata_items


def _train_bipedal(
    *,
    config: dict[str, Any],
    seeds: list[int],
    device: str,
    results_dir: str | Path,
    timesteps: int | None,
    algos: list[str] | None,
    variants: list[str] | None = None,
    progress_bar: bool,
    sb3_verbose: int,
    log_interval: int,
    checkpoint_freq: int | None,
    smoke: bool = False,
) -> list[dict[str, Any]]:
    """Train PPO/SAC BipedalWalker runs across terrain variants and seeds."""
    from stable_baselines3 import PPO, SAC

    classes = {"ppo": PPO, "sac": SAC}
    suite_config = config["bipedal"]
    selected_algos = algos or list(suite_config["algorithms"].keys())
    variant_specs = suite_config.get("variants") or {
        "normal": {"hardcore": False, "description": "Train on the flat-terrain distribution."}
    }
    selected_variants = variants or list(variant_specs.keys())
    metadata_items: list[dict[str, Any]] = []
    for algo in selected_algos:
        if algo not in suite_config["algorithms"]:
            raise ValueError(f"Unknown BipedalWalker algorithm {algo!r}")
        algo_config = dict(suite_config["algorithms"][algo])
        n_envs = int(algo_config.pop("n_envs"))
        normalize = bool(algo_config.pop("normalize", True))
        for variant in selected_variants:
            if variant not in variant_specs:
                raise ValueError(f"Unknown BipedalWalker variant {variant!r}")
            variant_config = variant_specs[variant]
            hardcore = bool(variant_config["hardcore"])
            for seed in seeds:
                train_steps = timesteps or int(suite_config["train_timesteps"])
                # The run id records the algorithm, terrain, and random seed.
                run_id = make_run_id("bipedal", algo, variant, seed)
                run_dir = ensure_dir(Path(results_dir) / "runs" / run_id)
                model_path = run_dir / "model.zip"
                checkpoint_dir = ensure_dir(run_dir / "checkpoints")
                vecnormalize_path = run_dir / "vecnormalize.pkl"
                monitor_dir = ensure_dir(run_dir / "monitor")
                env = make_bipedal_env(
                    env_id=suite_config["env_id"],
                    seed=seed,
                    n_envs=n_envs,
                    monitor_dir=monitor_dir,
                    hardcore=hardcore,
                    normalize=normalize,
                    training=True,
                    norm_reward=True,
                    render_mode=None,
                )
                try:
                    smoke_config = _smoke_bipedal_hyperparams(algo)
                    model_kwargs = {**algo_config, **smoke_config} if smoke else algo_config
                    model = classes[algo](
                        suite_config["policy"],
                        env,
                        tensorboard_log=str(run_dir / "tensorboard"),
                        seed=seed,
                        verbose=sb3_verbose,
                        device=device,
                        **model_kwargs,
                    )
                    # VecNormalize statistics are saved with the model so evaluation
                    # observes states on the same scale as training.
                    metadata = _base_metadata(
                        run_id=run_id,
                        suite="bipedal",
                        algo=algo,
                        variant=variant,
                        seed=seed,
                        env_id=suite_config["env_id"],
                        train_timesteps=train_steps,
                        run_dir=run_dir,
                        model_path=model_path,
                    )
                    metadata.update(
                        {
                            "normalize": normalize,
                            "n_envs": n_envs,
                            "hardcore": hardcore,
                            "vecnormalize_path": str(vecnormalize_path) if normalize else None,
                            "checkpoint_dir": str(checkpoint_dir),
                        }
                    )
                    write_json(run_dir / "metadata.json", {**metadata, "status": "running"})
                    started = time.time()
                    callback = _checkpoint_callback(
                        checkpoint_dir=checkpoint_dir,
                        name_prefix=run_id,
                        checkpoint_freq=checkpoint_freq
                        or int(suite_config.get("checkpoint_freq_timesteps", 100000)),
                        n_envs=n_envs,
                        save_vecnormalize=normalize,
                        enabled=not smoke,
                    )
                    print(
                        f"[train] {run_id}: {train_steps} timesteps on {device}; "
                        f"checkpoints every {checkpoint_freq or suite_config.get('checkpoint_freq_timesteps')}",
                        flush=True,
                    )
                    model.learn(
                        total_timesteps=train_steps,
                        progress_bar=progress_bar,
                        log_interval=log_interval,
                        callback=callback,
                    )
                    model.save(str(model_path))
                    if normalize:
                        env.save(str(vecnormalize_path))
                    metadata.update(
                        {
                            "status": "completed",
                            "wall_time_sec": round(time.time() - started, 3),
                        }
                    )
                    write_json(run_dir / "metadata.json", metadata)
                    metadata_items.append(metadata)
                finally:
                    close_env(env)
    return metadata_items


def _smoke_bipedal_hyperparams(algo: str) -> dict[str, Any]:
    """Return tiny hyperparameters that keep smoke tests fast."""
    if algo == "ppo":
        return {"n_steps": 16, "batch_size": 16, "n_epochs": 1}
    if algo == "sac":
        return {"buffer_size": 1000, "learning_starts": 8, "batch_size": 16}
    return {}


def _checkpoint_callback(
    *,
    checkpoint_dir: Path,
    name_prefix: str,
    checkpoint_freq: int,
    n_envs: int,
    save_vecnormalize: bool,
    enabled: bool,
):
    """Create an SB3 checkpoint callback with frequencies measured in env steps."""
    if not enabled or checkpoint_freq <= 0:
        return None
    from stable_baselines3.common.callbacks import CheckpointCallback

    # SB3 callback frequency counts calls to `env.step`, so divide by n_envs to
    # keep checkpoint intervals comparable for vectorized and non-vectorized runs.
    save_freq = max(checkpoint_freq // max(n_envs, 1), 1)
    return CheckpointCallback(
        save_freq=save_freq,
        save_path=str(checkpoint_dir),
        name_prefix=name_prefix,
        save_replay_buffer=False,
        save_vecnormalize=save_vecnormalize,
    )


def _base_metadata(
    *,
    run_id: str,
    suite: str,
    algo: str,
    variant: str,
    seed: int,
    env_id: str,
    train_timesteps: int,
    run_dir: Path,
    model_path: Path,
) -> dict[str, Any]:
    """Build the common metadata fields shared by all training runs."""
    return {
        "run_id": run_id,
        "suite": suite,
        "algo": algo,
        "variant": variant,
        "seed": seed,
        "env_id": env_id,
        "train_timesteps": train_timesteps,
        "run_dir": str(run_dir),
        "model_path": str(model_path),
        "status": "created",
    }
