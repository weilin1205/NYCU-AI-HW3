# AI HW3: Reinforcement Learning Experiments

This repository contains the code and compact result artifacts for a
reinforcement-learning experiment project.

- Atari: `BreakoutNoFrameskip-v4` trained with DQN from pixels.
- Box2D: `BipedalWalker-v3` trained with PPO and SAC.

The code is organized around a command-line tool, `ai-hw3`, that trains models,
evaluates saved checkpoints, and generates result summaries/figures.

## Setup

Use `uv` for environment and package control.

```bash
uv python pin 3.12
uv sync
uv run AutoROM --accept-license
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

This repository is configured for PyTorch CUDA 13.0 wheels through the
`pytorch-cu130` index. If your NVIDIA driver needs CUDA 12.8 wheels instead,
change the PyTorch index in `pyproject.toml` from `cu130` to `cu128`, then rerun
`uv sync`.

## Commands

Run a short wiring check first:

```bash
uv run ai-hw3 smoke --device cpu
```

If you only want to verify the training/evaluation wiring and skip video
recording, use:

```bash
uv run ai-hw3 smoke --device cpu --no-video
```

Run the long experiments on the RTX 5090:

```bash
uv run ai-hw3 train --suite breakout --seeds 0 1 --device cuda --no-progress
uv run ai-hw3 train --suite bipedal --seeds 0 1 2 --device cuda --no-progress
uv run ai-hw3 evaluate --all --n-eval-episodes 30 --device cuda
uv run ai-hw3 plot
```

Useful overrides:

```bash
uv run ai-hw3 train --suite breakout --seeds 0 --variants baseline --timesteps 100000 --device cuda
uv run ai-hw3 train --suite bipedal --seeds 0 --algos ppo --timesteps 100000 --device cuda
```

Long runs write periodic checkpoints under each run directory. The default CLI
keeps SB3 stdout quiet; use `--sb3-verbose 1` only when you want detailed
training tables in the terminal log.

## Output Layout

- `results/runs/<run_id>/`: full model checkpoints and training metadata.
- `results/evaluations/evaluation_latest.csv`: compact per-episode evaluation data.
- `results/plots/`: summary CSVs and result figures generated from evaluation data.
- `results/videos/`: optional recorded rollout videos.
