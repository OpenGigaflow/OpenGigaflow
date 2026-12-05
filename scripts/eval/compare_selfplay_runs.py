"""Compare selfplay eval runs (seeds, devices) on shared scenarios: spread, per-map score, paired deltas, charts."""

import argparse
from pathlib import Path

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


EPISODE_METRICS_CSV = "episode_metrics.csv"
SCENARIO_KEY = ["map_name", "seed"]
METRICS = (
    "score",
    "num_goals_reached",
    "dnf_rate",
    "collision_rate",
    "offroad_rate",
    "progress_ratio",
    "avg_speed_per_agent",
    "comfort_score",
    "lane_center_rate",
    "driving_direction_score",
    "speed_limit_compliance",
    "multi_lane_score",
    "episode_return",
)
BOOTSTRAP_SAMPLES = 5000
BOOTSTRAP_SEED = 0
CONFIDENCE_PERCENTILES = (2.5, 97.5)
DELTA_EPSILON = 1e-6
MAP_PREFIX = "opendrive__"
SERIES_COLORS = ("#2a78d6", "#eb6834", "#1baf7a")
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID_COLOR = "#e4e3df"
SURFACE_COLOR = "#fcfcfb"
FIGURE_DPI = 150
SCORE_HISTOGRAM_BIN_WIDTH = 0.04


def parse_run(argument):
    label, separator, run_dir = argument.partition("=")
    if not separator or not label or not run_dir:
        raise argparse.ArgumentTypeError(f"expected LABEL=RUN_DIR, got {argument!r}")
    csv_path = Path(run_dir) / EPISODE_METRICS_CSV
    if not csv_path.is_file():
        raise argparse.ArgumentTypeError(f"{csv_path} does not exist")
    return label, csv_path


def load_runs(runs):
    """-> {label: frame indexed by scenario key}, restricted to the scenarios every run shares."""
    frames = {}
    for label, csv_path in runs:
        frame = pd.read_csv(csv_path).set_index(SCENARIO_KEY)
        if frame.index.has_duplicates:
            raise SystemExit(f"{csv_path}: duplicate (map_name, seed) rows")
        frames[label] = frame
    common = None
    for frame in frames.values():
        common = frame.index if common is None else common.intersection(frame.index)
    if len(common) == 0:
        raise SystemExit("runs share no scenarios")
    return {label: frame.loc[common].sort_index() for label, frame in frames.items()}


def bootstrap_interval(values, rng):
    sample_indices = rng.integers(0, len(values), size=(BOOTSTRAP_SAMPLES, len(values)))
    return np.percentile(values[sample_indices].mean(axis=1), CONFIDENCE_PERCENTILES)


def summary_table(frames, rng):
    rows = []
    for metric in METRICS:
        row = {"metric": metric}
        run_means = []
        for label, frame in frames.items():
            row[label] = frame[metric].mean()
            run_means.append(row[label])
        row["mean_of_runs"] = np.mean(run_means)
        row["std_of_runs"] = np.std(run_means, ddof=1) if len(run_means) > 1 else 0.0
        pooled = np.concatenate([frame[metric].to_numpy() for frame in frames.values()])
        row["pooled_ci_low"], row["pooled_ci_high"] = bootstrap_interval(pooled, rng)
        rows.append(row)
    return pd.DataFrame(rows)


def paired_delta_table(frames, rng):
    labels = list(frames)
    baseline_label = labels[0]
    baseline = frames[baseline_label]
    rows = []
    for label in labels[1:]:
        for metric in METRICS:
            delta = (frames[label][metric] - baseline[metric]).to_numpy()
            ci_low, ci_high = bootstrap_interval(delta, rng)
            rows.append(
                {
                    "pair": f"{label} - {baseline_label}",
                    "metric": metric,
                    "mean_delta": delta.mean(),
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "changed_episodes": int((np.abs(delta) > DELTA_EPSILON).sum()),
                    "max_abs_delta": np.abs(delta).max(),
                }
            )
    return pd.DataFrame(rows)


def per_map_table(frames, metric):
    table = pd.DataFrame({label: frame.groupby(level="map_name")[metric].mean() for label, frame in frames.items()})
    table.index = table.index.str.removeprefix(MAP_PREFIX)
    table["mean_of_runs"] = table[list(frames)].mean(axis=1)
    table["std_of_runs"] = table[list(frames)].std(axis=1, ddof=1)
    return table.sort_values("mean_of_runs", ascending=False)


def style_axes(axes):
    axes.set_facecolor(SURFACE_COLOR)
    axes.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    axes.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color(TEXT_SECONDARY)
    axes.tick_params(colors=TEXT_SECONDARY, length=0)


def plot_per_map(per_map, labels, metric, output_path):
    if len(labels) > len(SERIES_COLORS):
        raise SystemExit(f"at most {len(SERIES_COLORS)} runs can be charted, got {len(labels)}")
    figure, axes = plt.subplots(figsize=(9, 4), facecolor=SURFACE_COLOR)
    style_axes(axes)
    group_positions = np.arange(len(per_map))
    bar_width = 0.8 / len(labels)
    for series_idx, label in enumerate(labels):
        offsets = group_positions + (series_idx - (len(labels) - 1) / 2) * bar_width
        axes.bar(offsets, per_map[label], width=bar_width * 0.9, color=SERIES_COLORS[series_idx], label=label)
    axes.set_xticks(group_positions, per_map.index, color=TEXT_PRIMARY)
    axes.set_ylabel(f"mean {metric}", color=TEXT_SECONDARY)
    axes.set_title(f"selfplay_fast {metric} per map", color=TEXT_PRIMARY, loc="left")
    axes.legend(frameon=False, labelcolor=TEXT_PRIMARY, ncols=len(labels), loc="upper right")
    figure.tight_layout()
    figure.savefig(output_path, dpi=FIGURE_DPI, facecolor=SURFACE_COLOR)
    plt.close(figure)


def plot_score_distribution(frames, output_path):
    figure, axes = plt.subplots(figsize=(9, 3.5), facecolor=SURFACE_COLOR)
    style_axes(axes)
    bin_edges = np.arange(0.0, 1.0 + SCORE_HISTOGRAM_BIN_WIDTH, SCORE_HISTOGRAM_BIN_WIDTH)
    for series_idx, (label, frame) in enumerate(frames.items()):
        axes.hist(
            frame["score"], bins=bin_edges, histtype="step", linewidth=2, color=SERIES_COLORS[series_idx], label=label
        )
    axes.set_xlabel("per-episode score (fraction of agents completing all goals)", color=TEXT_SECONDARY)
    axes.set_ylabel("episodes", color=TEXT_SECONDARY)
    axes.set_title("selfplay_fast per-episode score distribution", color=TEXT_PRIMARY, loc="left")
    axes.legend(frameon=False, labelcolor=TEXT_PRIMARY, ncols=len(frames), loc="upper right")
    figure.tight_layout()
    figure.savefig(output_path, dpi=FIGURE_DPI, facecolor=SURFACE_COLOR)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", action="append", type=parse_run, required=True, help="LABEL=EVAL_RUN_DIR; first is baseline"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--no-charts", action="store_true")
    args = parser.parse_args()
    if len(args.run) < 2:
        parser.error("pass at least two --run values")

    frames = load_runs(args.run)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scenario_count = len(next(iter(frames.values())))
    print(f"compared {len(frames)} runs on {scenario_count} shared scenarios\n")

    float_format = lambda value: f"{value:.4f}"
    summary = summary_table(frames, rng)
    summary.to_csv(args.output_dir / "run_summary.csv", index=False)
    print(summary.to_string(index=False, float_format=float_format))

    per_map = per_map_table(frames, "score")
    per_map.to_csv(args.output_dir / "per_map_score.csv")
    print("\nscore per map:")
    print(per_map.to_string(float_format=float_format))

    deltas = paired_delta_table(frames, rng)
    deltas.to_csv(args.output_dir / "paired_deltas.csv", index=False)
    print("\npaired deltas against the first run:")
    print(deltas.to_string(index=False, float_format=float_format))

    if args.no_charts:
        return
    plot_per_map(per_map, list(frames), "score", args.output_dir / "per_map_score.png")
    plot_score_distribution(frames, args.output_dir / "score_distribution.png")


if __name__ == "__main__":
    main()
