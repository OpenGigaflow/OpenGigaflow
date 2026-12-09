"""Mean ± std across training seeds of nuPlan co-sim runs: CLS, per-episode infraction rates and ADE.

Each --group is LABEL=GLOB over run group dirs, one per seed; quote it so the shell does not expand the glob.
Every run needs nuPlan's ADE metric, added at co-sim time with
EXTRA_HYDRA="+simulation_metric/low_level=ego_expert_l2_error_statistics".
"""

import argparse
import glob

import numpy as np
import pandas as pd

import nuplan_run_layout

BRAKE_TAP_LON_JERK_MPS3 = -3.7
BOOTSTRAP_SAMPLES = 20000
BOOTSTRAP_SEED = 0
FINAL_SCORE_ROW = "final_score"
COLUMNS = (
    ("cls", "CLS"),
    ("collision_pct", "Collisions (%)"),
    ("offroad_pct", "Offroad (%)"),
    ("uncomfortable_pct", "Uncomfortable (%)"),
    ("brake_tap_pct", "Brake taps (%)"),
    ("ade_mean_m", "ADE mean (m)"),
    ("ade_median_m", "ADE median (m)"),
)


def metric_column(group_dir, metric_name, column):
    path = nuplan_run_layout.metrics_dir(group_dir) / f"{metric_name}.parquet"
    return pd.read_parquet(path, columns=["scenario_name", column]).set_index("scenario_name")[column]


def run_summary(group_dir):
    aggregated = pd.read_csv(nuplan_run_layout.aggregated_metrics_csv(group_dir))
    if aggregated.iloc[-1]["scenario"] != FINAL_SCORE_ROW:
        raise ValueError(f"{group_dir}: the aggregated metrics end without a {FINAL_SCORE_ROW} row")
    scenarios = aggregated[aggregated["num_scenarios"].isna()].set_index("scenario")
    ade_m = metric_column(group_dir, "ego_expert_L2_error", "avg_ego_expert_L2_error_stat_value")
    lon_jerk = metric_column(group_dir, "ego_lon_jerk", "time_series_values")
    if set(ade_m.index) != set(scenarios.index) or ade_m.isna().any() or set(lon_jerk.index) != set(scenarios.index):
        raise ValueError(f"{group_dir}: ADE or jerk does not cover every scored scenario")
    brake_tap = lon_jerk.map(lambda values: bool((np.asarray(values) < BRAKE_TAP_LON_JERK_MPS3).any()))
    summary = {
        "cls": 100 * aggregated.iloc[-1]["score"],
        "collision_pct": 100 * (scenarios["no_ego_at_fault_collisions"] < 1).mean(),
        "offroad_pct": 100 * (scenarios["drivable_area_compliance"] < 1).mean(),
        "uncomfortable_pct": 100 * (scenarios["ego_is_comfortable"] < 1).mean(),
        "brake_tap_pct": 100 * brake_tap.mean(),
        "ade_mean_m": ade_m.mean(),
        "ade_median_m": ade_m.median(),
    }
    return frozenset(scenarios.index), summary


def parse_groups(group_specs):
    groups = {}
    for spec in group_specs:
        label, _, pattern = spec.partition("=")
        group_dirs = sorted(glob.glob(pattern))
        if not label or not group_dirs:
            raise ValueError(f"--group {spec!r}: expected LABEL=GLOB matching at least one run")
        groups[label] = group_dirs
    return groups


def summarize(groups):
    rows, scenario_sets = [], set()
    for label, group_dirs in groups.items():
        for group_dir in group_dirs:
            scenario_names, summary = run_summary(group_dir)
            scenario_sets.add(scenario_names)
            rows.append({"label": label, "run": group_dir, **summary})
    if len(scenario_sets) != 1:
        raise ValueError("the runs score different scenario sets; compare runs of one split")
    return pd.DataFrame(rows)


def format_cell(values):
    if len(values) == 1:
        return f"{values.iloc[0]:.2f}"
    return f"{values.mean():.2f} ± {values.std(ddof=1):.2f}"


def print_table(table):
    header = ["Run", "Seeds", *(title for _, title in COLUMNS)]
    print("| " + " | ".join(header) + " |")
    print("|" + " --- |" * len(header))
    for label, runs in table.groupby("label", sort=False):
        cells = [format_cell(runs[key]) for key, _ in COLUMNS]
        print("| " + " | ".join([label, str(len(runs)), *cells]) + " |")


def print_comparison(table, baseline_label, candidate_label):
    baseline = table[table["label"] == baseline_label]
    candidate = table[table["label"] == candidate_label]
    if len(baseline) < 2 or len(candidate) < 2:
        raise ValueError(f"--compare needs two labels with at least two runs each: {baseline_label}, {candidate_label}")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    print(f"\n{candidate_label} minus {baseline_label} ({len(candidate)} vs {len(baseline)} runs, 95% bootstrap CI):")
    for key, title in COLUMNS:
        baseline_values, candidate_values = baseline[key].to_numpy(), candidate[key].to_numpy()
        candidate_means = rng.choice(candidate_values, (BOOTSTRAP_SAMPLES, len(candidate_values))).mean(1)
        baseline_means = rng.choice(baseline_values, (BOOTSTRAP_SAMPLES, len(baseline_values))).mean(1)
        low, high = np.percentile(candidate_means - baseline_means, [2.5, 97.5])
        difference = candidate_values.mean() - baseline_values.mean()
        print(f"- {title}: {difference:+.2f} ({low:+.2f} to {high:+.2f})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group", action="append", required=True, metavar="LABEL=GLOB", help="the runs of one setting")
    parser.add_argument("--compare", nargs=2, metavar=("BASELINE", "CANDIDATE"), help="two labels to difference")
    args = parser.parse_args()
    table = summarize(parse_groups(args.group))
    print_table(table)
    if args.compare:
        print_comparison(table, *args.compare)


if __name__ == "__main__":
    main()
