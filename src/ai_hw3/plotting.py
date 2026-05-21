"""Plotting and tabulation for the report.

The plotting functions deliberately start from saved CSV/monitor files instead of
training objects. This mirrors the report workflow: first run experiments, then use
the recorded artifacts to make tables and figures.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .utils import ensure_dir, read_json


# ---------------------------------------------------------------------------
# Evaluation summary
# ---------------------------------------------------------------------------


def summarize_evaluations(evaluation_csv: str | Path) -> pd.DataFrame:
    """Aggregate per-episode evaluation returns into a report table."""
    df = pd.read_csv(evaluation_csv)
    if df.empty:
        raise ValueError(f"No rows found in {evaluation_csv}")
    grouped = (
        df.groupby(["suite", "env_id", "algo", "variant", "eval_env"], as_index=False)
        .agg(
            mean_return=("return", "mean"),
            std_return=("return", "std"),
            min_return=("return", "min"),
            max_return=("return", "max"),
            episodes=("return", "count"),
            mean_length=("length", "mean"),
        )
        .sort_values(["suite", "algo", "variant", "eval_env"])
    )
    grouped["std_return"] = grouped["std_return"].fillna(0.0)
    return grouped


# ---------------------------------------------------------------------------
# Training curves (mean +/- std across seeds, plotted vs env steps)
# ---------------------------------------------------------------------------


def _load_monitor(monitor_dir: Path) -> pd.DataFrame:
    """Read all per-env monitor.csv files in a run, merge by completion time, and
    compute the rolling-100 mean and a cumulative-environment-steps axis."""
    frames = []
    for csv_path in sorted(monitor_dir.glob("*.monitor.csv")):
        try:
            sub = pd.read_csv(csv_path, skiprows=1)
        except Exception:
            continue
        if sub.empty:
            continue
        frames.append(sub)
    if not frames:
        return pd.DataFrame(columns=["r", "l", "t", "cum_steps", "rolling_return"])
    df = pd.concat(frames, ignore_index=True)
    # Episodes from different envs share a wall-clock origin via column `t`
    # (seconds since training started). Sorting by `t` gives the order in which
    # episodes actually finished, which lets a single rolling-100 mean reflect the
    # agent's training experience instead of any single environment's slice.
    df = df.sort_values("t", kind="mergesort").reset_index(drop=True)
    df["cum_steps"] = df["l"].cumsum()
    df["rolling_return"] = df["r"].rolling(100, min_periods=1).mean()
    return df


def _collect_training_runs(results_dir: Path) -> list[dict]:
    """Return one record per completed run with rolling-return curves and metadata."""
    records: list[dict] = []
    for meta_path in sorted(results_dir.glob("runs/*/metadata.json")):
        try:
            meta = read_json(meta_path)
        except Exception:
            continue
        if meta.get("status") != "completed":
            continue
        run_dir = meta_path.parent
        monitor_dir = run_dir / "monitor"
        if not monitor_dir.exists():
            continue
        try:
            df = _load_monitor(monitor_dir)
        except Exception:
            continue
        if df.empty:
            continue
        n_envs = int(meta.get("n_envs", 1))
        # cum_steps is the cumulative episode length summed across all envs in
        # completion-time order, so it already equals total env interactions.
        records.append(
            {
                "run_id": meta["run_id"],
                "suite": meta["suite"],
                "algo": meta["algo"],
                "variant": meta["variant"],
                "seed": int(meta["seed"]),
                "n_envs": n_envs,
                "df": df,
                "max_step": float(df["cum_steps"].max()),
            }
        )
    return records


def _interp_to_grid(steps: np.ndarray, returns: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Interpolate rolling returns onto a common cumulative-steps grid.

    Values past the run's max recorded step are left as NaN so they do not bias
    the cross-seed average when one seed records slightly fewer steps.
    """
    out = np.interp(grid, steps, returns, left=returns[0], right=np.nan)
    out[grid > steps[-1]] = np.nan
    return out


def _aggregate_group(records: list[dict], n_points: int = 400) -> pd.DataFrame:
    """Aggregate one (suite, group) into a grid with mean +/- std across seeds."""
    if not records:
        return pd.DataFrame()
    # Use the longest run as the grid upper bound so we don't truncate any seed.
    max_step = max(r["max_step"] for r in records)
    grid = np.linspace(0.0, max_step, n_points)
    cols = []
    for record in records:
        df = record["df"]
        steps = df["cum_steps"].to_numpy(dtype=float)
        returns = df["rolling_return"].to_numpy(dtype=float)
        cols.append(_interp_to_grid(steps, returns, grid))
    matrix = np.vstack(cols)
    with np.errstate(invalid="ignore"):
        mean = np.nanmean(matrix, axis=0)
        std = np.nanstd(matrix, axis=0)
        # std becomes NaN when only one seed contributes; replace with zero so it
        # plots as a thin line rather than a gap.
        std = np.where(np.isnan(std), 0.0, std)
    return pd.DataFrame({"step": grid, "mean": mean, "std": std})


def _group_label(suite: str, algo: str, variant: str) -> str:
    if suite == "breakout":
        return variant
    return f"{algo.upper()}-{variant}"


def _grouped_records(records: list[dict]) -> dict[tuple, list[dict]]:
    groups: dict[tuple, list[dict]] = {}
    for r in records:
        groups.setdefault((r["suite"], r["algo"], r["variant"]), []).append(r)
    return groups


def plot_training_curves(
    *,
    results_dir: str | Path,
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Plot per-suite rolling-return curves with mean +/- std across seeds."""
    results_dir = Path(results_dir)
    output_dir = ensure_dir(output_dir)
    records = _collect_training_runs(results_dir)
    groups = _grouped_records(records)

    summary_rows = []
    plot_data: dict[str, list[tuple[str, pd.DataFrame]]] = {"breakout": [], "bipedal": []}
    for (suite, algo, variant), recs in groups.items():
        if suite not in plot_data:
            continue
        agg = _aggregate_group(recs)
        if agg.empty:
            continue
        label = _group_label(suite, algo, variant)
        plot_data[suite].append((label, agg))
        last100_means = []
        best_means = []
        max_returns = []
        for r in recs:
            df = r["df"]
            last100_means.append(df["r"].iloc[-100:].mean())
            best_means.append(df["rolling_return"].max())
            max_returns.append(df["r"].max())
        summary_rows.append(
            {
                "suite": suite,
                "group": label,
                "algo": algo,
                "variant": variant,
                "runs": len(recs),
                "last100_mean": float(np.mean(last100_means)),
                "last100_seed_std": float(np.std(last100_means, ddof=0)),
                "best_roll100": float(np.mean(best_means)),
                "max_ep_return": float(np.max(max_returns)),
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values(
        ["suite", "last100_mean"], ascending=[True, False]
    )
    summary_path = output_dir / "training_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    suite_titles = {
        "breakout": "Breakout training (100-episode rolling return)",
        "bipedal": "BipedalWalker training (100-episode rolling return)",
    }
    for ax, suite in zip(axes, ("breakout", "bipedal")):
        entries = sorted(plot_data[suite], key=lambda x: x[0])
        palette = sns.color_palette("tab10", n_colors=max(len(entries), 1))
        for color, (label, agg) in zip(palette, entries):
            ax.plot(agg["step"] / 1e6, agg["mean"], label=label, color=color, linewidth=1.5)
            ax.fill_between(
                agg["step"] / 1e6,
                agg["mean"] - agg["std"],
                agg["mean"] + agg["std"],
                color=color,
                alpha=0.18,
            )
        ax.set_title(suite_titles.get(suite, suite))
        ax.set_xlabel(
            "Logged environment frames (millions)" if suite == "breakout"
            else "Logged environment steps (millions)"
        )
        ax.set_ylabel("Rolling return")
        ax.legend(title="Group", loc="best", fontsize=9)
    fig.tight_layout()
    curves_path = output_dir / "training_curves.png"
    fig.savefig(curves_path, dpi=200)
    plt.close(fig)
    return curves_path, summary_path


# ---------------------------------------------------------------------------
# Evaluation plots: bar chart, violin/box distribution, generalization heatmap
# ---------------------------------------------------------------------------


def _seed_mean_table(df: pd.DataFrame) -> pd.DataFrame:
    """Average episodes within each seed so plots reflect run-to-run variation."""
    return (
        df.groupby(["suite", "algo", "variant", "eval_env", "seed"], as_index=False)
        .agg(mean_return=("return", "mean"), mean_length=("length", "mean"))
    )


def _bar_with_seed_points(
    ax,
    data: pd.DataFrame,
    *,
    order: list[str],
    labels: list[str],
    colors,
    ylabel: str,
    title: str,
) -> None:
    """Draw group means with seed-level points to show run-to-run variation."""
    grouped = data.groupby("plot_group")["mean_return"]
    means = grouped.mean().reindex(order)
    stds = grouped.std().reindex(order).fillna(0.0)
    positions = np.arange(len(order))
    ax.bar(
        positions,
        means.to_numpy(),
        yerr=stds.to_numpy(),
        capsize=4,
        color=colors,
        edgecolor="black",
        linewidth=0.6,
        alpha=0.82,
    )
    for idx, key in enumerate(order):
        points = data[data["plot_group"] == key]["mean_return"].to_numpy()
        if points.size == 0:
            continue
        offsets = np.linspace(-0.08, 0.08, points.size)
        ax.scatter(
            np.full(points.size, positions[idx]) + offsets,
            points,
            s=28,
            color="white",
            edgecolor="black",
            linewidth=0.6,
            zorder=3,
        )
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=10, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.axhline(0, color="black", linewidth=0.8)


def _key_result_panels(df: pd.DataFrame, output_dir: Path) -> Path | None:
    """Create a compact figure that states the main empirical messages."""
    seed_means = _seed_mean_table(df)
    if seed_means.empty:
        return None

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    palette = sns.color_palette("Set2", n_colors=6)

    breakout = seed_means[seed_means["suite"] == "breakout"].copy()
    if not breakout.empty:
        breakout["plot_group"] = breakout["variant"]
        # Panel A answers whether Atari preprocessing changes final game score.
        _bar_with_seed_points(
            axes[0],
            breakout,
            order=["baseline", "no_life_loss_terminal", "no_reward_clip"],
            labels=["baseline", "no life-loss\nterminal", "no reward\nclip"],
            colors=[palette[0], palette[1], palette[2]],
            ylabel="Full-game score",
            title="A. Atari preprocessing changes DQN outcomes",
        )

    bipedal = seed_means[seed_means["suite"] == "bipedal"].copy()
    matched = bipedal[
        (bipedal["variant"] == "normal") & (bipedal["eval_env"] == "bipedal_normal")
    ].copy()
    if not matched.empty:
        matched["plot_group"] = matched["algo"]
        # Panel B compares PPO and SAC only on the matched normal-terrain setting.
        _bar_with_seed_points(
            axes[1],
            matched,
            order=["ppo", "sac"],
            labels=["PPO", "SAC"],
            colors=[palette[3], palette[4]],
            ylabel="Return on normal terrain",
            title="B. SAC reaches the normal-terrain solve region",
        )
        axes[1].axhline(300, color="black", linestyle="--", linewidth=0.9)
        axes[1].text(0.98, 302, "300-point solve line", ha="right", va="bottom", fontsize=8)

    transfer = bipedal[bipedal["variant"] == "normal"].copy()
    if not transfer.empty:
        # Panel C isolates distribution shift by evaluating normal-trained agents
        # on both normal and hardcore terrain.
        transfer["terrain"] = transfer["eval_env"].str.replace("bipedal_", "", regex=False)
        terrain_order = ["normal", "hardcore"]
        x = np.arange(2)
        width = 0.34
        for offset, algo, color in [(-width / 2, "ppo", palette[3]), (width / 2, "sac", palette[4])]:
            sub = transfer[transfer["algo"] == algo]
            grouped = sub.groupby("terrain")["mean_return"]
            means = grouped.mean().reindex(terrain_order)
            stds = grouped.std().reindex(terrain_order).fillna(0.0)
            axes[2].bar(
                x + offset,
                means.to_numpy(),
                width,
                yerr=stds.to_numpy(),
                capsize=4,
                color=color,
                edgecolor="black",
                linewidth=0.6,
                alpha=0.82,
                label=algo.upper(),
            )
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(["normal eval", "hardcore eval"])
        axes[2].set_ylabel("Return after normal-terrain training")
        axes[2].set_title("C. Normal-terrain policies do not transfer")
        axes[2].axhline(0, color="black", linewidth=0.8)
        axes[2].legend(title="Algorithm", fontsize=8, title_fontsize=8)

    fig.tight_layout()
    path = output_dir / "key_result_panels.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def _bar_plot_eval(summary: pd.DataFrame, output_dir: Path) -> list[Path]:
    """Create straightforward mean-return bar plots for each suite."""
    written: list[Path] = []
    for suite, suite_df in summary.groupby("suite"):
        fig, ax = plt.subplots(figsize=(10, 4.5))
        labels = (
            suite_df["algo"].str.upper()
            + " / "
            + suite_df["variant"]
            + "\n"
            + suite_df["eval_env"]
        )
        ax.bar(labels, suite_df["mean_return"], yerr=suite_df["std_return"], capsize=4)
        ax.set_title(f"{suite.capitalize()} evaluation returns (mean $\\pm$ std)")
        ax.set_ylabel("Mean return")
        ax.set_xlabel("Run group")
        ax.tick_params(axis="x", labelrotation=20)
        fig.tight_layout()
        path = output_dir / f"{suite}_evaluation_returns.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        written.append(path)
    return written


def _violin_plot_eval(df: pd.DataFrame, output_dir: Path) -> list[Path]:
    """Plot episode-level return distributions to show variability within groups."""
    written: list[Path] = []
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    for suite, suite_df in df.groupby("suite"):
        suite_df = suite_df.copy()
        if suite == "breakout":
            suite_df["group"] = suite_df["variant"]
            hue = None
            title = "Breakout DQN per-episode return distribution"
        else:
            suite_df["group"] = suite_df["algo"].str.upper() + "-" + suite_df["variant"]
            hue = "eval_env"
            title = "BipedalWalker per-episode return distribution"
        fig, ax = plt.subplots(figsize=(10, 4.5))
        sns.violinplot(
            data=suite_df,
            x="group",
            y="return",
            hue=hue,
            split=False,
            inner="quartile",
            cut=0,
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel("Group")
        ax.set_ylabel("Episode return")
        if hue:
            ax.legend(title="Eval terrain", loc="best")
        ax.tick_params(axis="x", labelrotation=15)
        fig.tight_layout()
        path = output_dir / f"{suite}_evaluation_distribution.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        written.append(path)
    return written


def _generalization_heatmap(df: pd.DataFrame, output_dir: Path) -> Path | None:
    """Plot BipedalWalker train-terrain by eval-terrain mean returns."""
    bipedal = df[df["suite"] == "bipedal"].copy()
    if bipedal.empty:
        return None
    # eval_env values look like "bipedal_normal"/"bipedal_hardcore"; strip the prefix
    bipedal["eval_terrain"] = bipedal["eval_env"].str.replace("bipedal_", "", regex=False)
    grouped = (
        bipedal.groupby(["algo", "variant", "eval_terrain"], as_index=False)
        .agg(mean_return=("return", "mean"), episodes=("return", "count"))
    )
    if grouped.empty:
        return None
    algos = sorted(grouped["algo"].unique())
    terrain_order = ["normal", "hardcore"]
    fig, axes = plt.subplots(1, len(algos), figsize=(4.6 * len(algos), 3.6), squeeze=False)
    for ax, algo in zip(axes[0], algos):
        sub = grouped[grouped["algo"] == algo]
        pivot = (
            sub.pivot(index="variant", columns="eval_terrain", values="mean_return")
            .reindex(index=terrain_order, columns=terrain_order)
        )
        sns.heatmap(
            pivot,
            annot=True,
            fmt=".1f",
            cmap="RdYlGn",
            center=0.0,
            ax=ax,
            cbar=False,
            linewidths=0.5,
            linecolor="white",
        )
        ax.set_title(f"{algo.upper()} mean return")
        ax.set_xlabel("Eval terrain")
        ax.set_ylabel("Train terrain")
    fig.suptitle("BipedalWalker generalization matrix (mean episode return)")
    fig.tight_layout()
    path = output_dir / "bipedal_generalization_heatmap.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_evaluations(
    *,
    evaluation_csv: str | Path,
    output_dir: str | Path,
) -> list[Path]:
    """Create publication-friendly plots and summary CSVs from an evaluation CSV."""
    plots_dir = ensure_dir(output_dir)
    summary = summarize_evaluations(evaluation_csv)
    summary_path = plots_dir / "evaluation_summary.csv"
    summary.to_csv(summary_path, index=False)
    written: list[Path] = [summary_path]

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    written.extend(_bar_plot_eval(summary, plots_dir))

    df = pd.read_csv(evaluation_csv)
    key_panels = _key_result_panels(df, plots_dir)
    if key_panels is not None:
        written.append(key_panels)
    written.extend(_violin_plot_eval(df, plots_dir))
    heatmap = _generalization_heatmap(df, plots_dir)
    if heatmap is not None:
        written.append(heatmap)

    # Training curves are sourced from monitor logs under results/runs.
    results_dir = Path(evaluation_csv).parent.parent
    curves_path, training_summary_path = plot_training_curves(
        results_dir=results_dir, output_dir=plots_dir
    )
    written.extend([curves_path, training_summary_path])
    return written
