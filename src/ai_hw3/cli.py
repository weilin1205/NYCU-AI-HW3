"""Command-line interface for the reinforcement learning experiment pipeline.

The CLI is intentionally organized around the report workflow: smoke-test the
environment setup, train models, evaluate saved checkpoints, generate plots, and
export LaTeX assets.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config


def build_parser() -> argparse.ArgumentParser:
    """Define every public command used to reproduce the experiments."""
    parser = argparse.ArgumentParser(
        prog="ai-hw3",
        description="Train, evaluate, and export RL experiments for Breakout and BipedalWalker.",
    )
    parser.add_argument("--config", default="configs/experiments.yaml", help="Experiment YAML path.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    smoke = subparsers.add_parser("smoke", help="Run tiny end-to-end checks.")
    smoke.add_argument("--device", default="cpu", help="cpu, cuda, or auto.")
    smoke.add_argument("--output-dir", default="results/smoke", help="Smoke output directory.")
    smoke.add_argument("--no-video", action="store_true", help="Skip smoke evaluation videos.")

    train = subparsers.add_parser("train", help="Train experiment runs.")
    train.add_argument("--suite", choices=["breakout", "bipedal", "all"], required=True)
    train.add_argument("--seeds", nargs="+", type=int, required=True)
    train.add_argument("--device", default="auto", help="cpu, cuda, or auto.")
    train.add_argument("--output-dir", default=None, help="Defaults to paths.results_dir in config.")
    train.add_argument("--timesteps", type=int, default=None, help="Override configured train timesteps.")
    train.add_argument("--variants", nargs="+", default=None, help="Breakout variants to train.")
    train.add_argument("--algos", nargs="+", default=None, help="Bipedal algorithms to train.")
    train.add_argument("--no-progress", action="store_true", help="Disable SB3 progress bars.")
    train.add_argument("--sb3-verbose", type=int, default=0, help="Stable-Baselines3 verbosity.")
    train.add_argument(
        "--log-interval",
        type=int,
        default=100,
        help="SB3 stdout logging interval; larger values keep nohup logs smaller.",
    )
    train.add_argument(
        "--checkpoint-freq",
        type=int,
        default=None,
        help="Override checkpoint frequency in timesteps.",
    )

    evaluate = subparsers.add_parser("evaluate", help="Evaluate trained models.")
    evaluate.add_argument("--all", action="store_true", help="Evaluate every completed run.")
    evaluate.add_argument("--run-id", default=None, help="Evaluate one run id.")
    evaluate.add_argument("--device", default="auto", help="cpu, cuda, or auto.")
    evaluate.add_argument("--output-dir", default=None, help="Defaults to paths.results_dir in config.")
    evaluate.add_argument("--n-eval-episodes", type=int, default=None)
    evaluate.add_argument("--no-video", action="store_true", help="Skip evaluation video recording.")
    evaluate.add_argument("--video-length", type=int, default=2000, help="Video length in env steps.")

    plot = subparsers.add_parser("plot", help="Create result summaries and figures.")
    plot.add_argument("--output-dir", default=None, help="Defaults to results/plots.")
    plot.add_argument("--evaluation-csv", default=None, help="Defaults to evaluation_latest.csv.")

    export = subparsers.add_parser("export-report-assets", help="Create Overleaf report assets.")
    export.add_argument("--output-dir", default=None, help="Defaults to paths.results_dir in config.")
    export.add_argument("--report-dir", default="report")
    export.add_argument("--evaluation-csv", default=None)

    subparsers.add_parser("show-config", help="Print the loaded YAML config.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and dispatch to the corresponding experiment stage."""
    parser = build_parser()
    args = parser.parse_args(argv)
    config = load_config(args.config)

    if args.command == "show-config":
        import yaml

        print(yaml.safe_dump(config, sort_keys=False))
        return 0

    results_dir = _results_dir(config, getattr(args, "output_dir", None))

    if args.command == "smoke":
        # Smoke runs are deliberately tiny; they check wrappers and dependencies
        # without trying to produce meaningful reinforcement learning results.
        from .evaluate import evaluate_runs
        from .train import run_smoke

        metadata = run_smoke(config=config, device=args.device, results_dir=args.output_dir)
        output_csv = evaluate_runs(
            config=config,
            results_dir=args.output_dir,
            metadata_items=metadata,
            n_eval_episodes=int(config.get("smoke", {}).get("eval_episodes", 1)),
            device=args.device,
            record_video=not args.no_video,
            video_length=512,
        )
        print(f"Smoke finished. Evaluation CSV: {output_csv}")
        return 0

    if args.command == "train":
        # Training writes one timestamped run directory per suite/algo/variant/seed.
        from .train import train_suite

        metadata = train_suite(
            config=config,
            suite=args.suite,
            seeds=args.seeds,
            device=args.device,
            results_dir=results_dir,
            timesteps=args.timesteps,
            variants=args.variants,
            algos=args.algos,
            progress_bar=not args.no_progress,
            sb3_verbose=args.sb3_verbose,
            log_interval=args.log_interval,
            checkpoint_freq=args.checkpoint_freq,
        )
        print(f"Completed {len(metadata)} training run(s). Results directory: {results_dir}")
        return 0

    if args.command == "evaluate":
        # Evaluation always reloads saved models so the reported CSV is independent
        # of any in-memory training state.
        from .evaluate import discover_metadata, evaluate_runs
        from .utils import resolve_device

        if not args.all and not args.run_id:
            parser.error("evaluate requires --all or --run-id")
        metadata = discover_metadata(results_dir, run_id=args.run_id)
        if not metadata:
            raise SystemExit(f"No completed runs found under {Path(results_dir) / 'runs'}")
        output_csv = evaluate_runs(
            config=config,
            results_dir=results_dir,
            metadata_items=metadata,
            n_eval_episodes=args.n_eval_episodes,
            device=resolve_device(args.device),
            record_video=not args.no_video,
            video_length=args.video_length,
        )
        print(f"Evaluation CSV: {output_csv}")
        return 0

    if args.command == "plot":
        # Plotting consumes the evaluation CSV and monitor logs to make report figures.
        from .plotting import plot_evaluations

        evaluation_csv = args.evaluation_csv or Path(results_dir) / "evaluations/evaluation_latest.csv"
        output_dir = args.output_dir or Path(results_dir) / "plots"
        paths = plot_evaluations(evaluation_csv=evaluation_csv, output_dir=output_dir)
        print("Wrote plots/assets:")
        for path in paths:
            print(f"  {path}")
        return 0

    if args.command == "export-report-assets":
        # Export keeps Overleaf support separate from the hand-polished final report.
        from .export import export_report_assets

        paths = export_report_assets(
            results_dir=results_dir,
            report_dir=args.report_dir,
            evaluation_csv=args.evaluation_csv,
        )
        print("Wrote report assets:")
        for path in paths:
            print(f"  {path}")
        return 0

    parser.error(f"Unhandled command: {args.command}")
    return 2


def _results_dir(config: dict, override: str | None) -> Path:
    """Resolve the output root from a CLI override or the YAML config."""
    return Path(override or config.get("paths", {}).get("results_dir", "results"))


if __name__ == "__main__":
    raise SystemExit(main())
