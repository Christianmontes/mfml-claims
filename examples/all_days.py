"""Compare daily lags with seven-day means across all ten forecast schedules."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from claims.comparison import KEY, LINEAR, compare, read_runs, validate
from claims.data import DEFAULT, inputs
from claims.design import DAYS
from claims.iterations import CHECK_LIMIT, flagged, repeat_grids, revised_panel
from claims.run import new_output
from claims.scorecard import DAY_NAMES, ensemble_gains, report


def plot_accuracy(table: pd.DataFrame, path: Path) -> None:
    """Compare the daily linear ensemble to the claims-only forecast on the same weeks."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    gains = ensemble_gains(table)
    values = gains[["all", "before March 21"]].to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("the accuracy chart needs both samples on each forecast day")
    ink, gray = "#14334A", "#506778"
    x = np.arange(len(DAYS), dtype=float)
    x[6:] += 0.6
    fig, ax = plt.subplots(figsize=(12, 5.45))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.70, bottom=0.19)
    fig.text(0.026, 0.905, "How much do daily searches help?", color=ink, size=19, weight="bold")
    fig.text(
        0.026,
        0.843,
        "Reduction in root mean squared error (RMSE) relative to a claims-only autoregression",
        color=gray,
        size=12,
    )
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E1E9EB", linewidth=0.9)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, colors=ink, labelsize=11)
    span = max(10, max(values.max(), 0) - min(values.min(), 0))
    low = min(values.min() - span * 0.13, 0) if values.min() < 0 else 0
    ax.set_ylim(low, max(values.max(), 0) + span * 0.16)
    ax.set_xlim(-0.65, x[-1] + 0.65)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_xticks(x, [name[:3] for name in DAY_NAMES])
    ax.axhline(0, color="#8EA2AB", lw=1.1)
    ax.axvline((x[5] + x[6]) / 2, color="#CAD7DD", lw=1.2)
    for i, (name, color) in enumerate(
        [("2015–2020", "#00796C"), ("Through March 14, 2020", "#A2BDCE")]
    ):
        bars = ax.bar(x + (i - 0.5) * 0.37, values[:, i], width=0.33, color=color, label=name)
        ax.bar_label(
            bars,
            fmt="%.1f",
            padding=3,
            fontsize=9.6,
            color=ink if i == 0 else gray,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.25},
        )
    for center, title in [(x[:6].mean(), "Nowcasts"), (x[6:].mean(), "Backcasts")]:
        ax.text(
            center,
            1.04,
            title,
            transform=ax.get_xaxis_transform(),
            color=ink,
            fontsize=12,
            ha="center",
            weight="bold",
        )
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.017, 0.750),
        bbox_transform=fig.transFigure,
        ncol=2,
        frameon=False,
        labelcolor=ink,
        fontsize=11,
        handlelength=1.3,
    )
    fig.text(
        0.026,
        0.055,
        "The forecast averages Lasso and elastic net. Thursday’s claims release updates "
        "the benchmark. The target week ends on Saturday.",
        fontsize=10.4,
        color=gray,
    )
    try:
        with path.open("xb") as file:
            fig.savefig(file, format="png", facecolor="white", dpi=160)
    finally:
        plt.close(fig)


def plot(table: pd.DataFrame, path: Path) -> None:
    """Compare the two layouts on the same forecast dates and AR benchmark."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    ink, gray = "#14334A", "#687F8C"
    teal, orange = "#00796C", "#BD4A24"
    full = table[table["sample"] == "all"].set_index(["formation", "model"])
    pairs = [full.xs(model, level="model").loc[list(DAYS)] for model in LINEAR[:2]]
    values = np.vstack([pair[["daily_ratio", "mean_ratio"]].to_numpy() for pair in pairs])
    if not np.isfinite(values).all() or values.shape != (20, 2):
        raise ValueError("the chart needs ten pairs for each model")
    left = max(0, np.floor((values.min() - 0.03) * 10) / 10)
    right = max(1.0, np.ceil((values.max() + 0.03) * 10) / 10)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.2), sharey=True)
    fig.subplots_adjust(left=0.212, right=0.97, top=0.72, bottom=0.16, wspace=0.12)
    fig.text(
        0.026,
        0.91,
        "Estimating weekly claims at ten forecast dates",
        fontsize=18,
        weight="bold",
        color=ink,
    )
    fig.legend(
        [
            Line2D([], [], color=teal, marker="o", markersize=8, linestyle="none"),
            Line2D([], [], color=orange, marker="D", markersize=7, linestyle="none"),
        ],
        ["Seven daily lags per search term", "One mean of the same seven days per term"],
        bbox_to_anchor=(0.016, 0.885),
        loc="upper left",
        frameon=False,
        labelcolor=ink,
        fontsize=11,
        ncol=2,
        handletextpad=0.4,
    )
    y = np.arange(len(DAYS))
    for ax, label, pair in zip(axes, ["Lasso", "Elastic net"], pairs, strict=True):
        ax.set_title(label, fontsize=13, weight="bold", loc="left", color=ink, pad=11)
        ax.set_axisbelow(True)
        # A crisis-week forecast can stretch the scale well past the benchmark.
        ax.xaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 2.5, 5, 10]))
        ax.set_xlim(left - 0.008, right + 0.008)
        ax.set_yticks(y, DAY_NAMES)
        ax.set_ylim(len(y) - 0.45, -0.55)
        ax.grid(axis="x", color="#E4EAED")
        ax.axvline(1, lw=1.1, ls="--", color=gray)
        ax.axhline(5.5, lw=1.4, color="#C9D6DC")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors=ink, labelsize=10)
        # A small vertical offset keeps both estimates visible when the scores coincide.
        for i, row in enumerate(pair.itertuples()):
            ax.plot(
                [row.daily_ratio, row.mean_ratio],
                [i - 0.15, i + 0.15],
                color="#B5C5CF",
                lw=1.6,
                zorder=2,
            )
        ax.scatter(pair.daily_ratio, y - 0.15, marker="o", s=50, color=teal, zorder=4)
        ax.scatter(pair.mean_ratio, y + 0.15, marker="D", s=34, color=orange, zorder=3)
    fig.text(
        0.026,
        0.062,
        "RMSE relative to each day's autoregressive benchmark (1.00). Lower values indicate smaller errors.",
        fontsize=10.4,
        color=ink,
    )
    fig.text(
        0.026,
        0.023,
        "2015–2020. The first three nowcasts use 312 weeks and a two-week claims lag. The remaining dates use 313 weeks and a one-week lag.",
        fontsize=9,
        color=gray,
    )
    try:
        with path.open("xb") as file:
            fig.savefig(file, format="png", facecolor="white", dpi=165)
    finally:
        plt.close(fig)


def write_results(frame, config, dest, checks=None, *, compare_paper=False):
    """Report estimates at full precision. Keep solver sensitivity in separate files."""
    table = compare(frame).sort_values(
        ["sample", "formation", "model"],
        key=lambda s: s.map({d: i for i, d in enumerate(DAYS)}) if s.name == "formation" else s,
        ignore_index=True,
    )
    table.to_csv(dest / "comparison.csv", mode="x", index=False)
    (dest / "settings.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    plot_accuracy(table, dest / "accuracy.png")
    plot(table, dest / "ten-days.png")
    full = table[table["sample"] == "all"]
    columns = ["formation", "model", "weeks", "daily_ratio", "mean_ratio"]
    if compare_paper:
        columns.append("paper_ratio")
    print("RMSE relative to the claims-only AR. Lower ratios are better.")
    print(full[columns].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    if compare_paper:
        for name in LINEAR:
            rows = full[full.model == name]
            matched = rows.matches_at_3dp.sum()
            print(f"{name} matches {matched} of {len(rows)} paper ratios at three decimals.")
    affected = flagged(frame).sort_values(KEY)
    affected.to_csv(dest / "iteration_limits.csv", index=False, mode="x")
    print(f"{len(affected)} model searches reached the iteration cap on at least one penalty.")
    revised = None
    if checks is not None and not affected.empty:
        panel = revised_panel(frame, checks)
        checks.sort_values(KEY).to_csv(dest / "rechecks.csv", index=False, mode="x")
        revised = compare(panel)
        revised.to_csv(dest / "higher_limit.csv", index=False, mode="x")
        print(f"{len(checks)} full grids repeated at {CHECK_LIMIT:,} iterations.")
        print(f"{int(checks.new_grid_at_limit.sum())} candidates reached the higher cap.")
    with (dest / "report.md").open("x", encoding="utf-8") as file:
        file.write(report(table, config, affected, checks, revised))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="complete run or disjoint runs by day")
    parser.add_argument("--archive", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path, required=True, help="a new report directory")
    parser.add_argument(
        "--compare-paper",
        action="store_true",
        help="also print the article ratios and match counts",
    )
    parser.add_argument("--check-limits", action="store_true", help="refit grids that hit the cap")
    parser.add_argument("--jobs", type=int, default=1, help="workers for --check-limits")
    args = parser.parse_args()
    if args.jobs < 1 or (not args.check_limits and args.jobs != 1):
        parser.error("--jobs must be positive and applies only with --check-limits")
    frame, config = read_runs(args.runs)
    google, target = inputs(args.archive)
    validate(frame, target)
    dest = new_output(args.output, args.archive)
    checks = None
    if args.check_limits:
        records = []
        with (dest / "rechecks.jsonl").open("x", encoding="utf-8") as journal:
            for batch in repeat_grids(frame, google, target, jobs=args.jobs):
                print(json.dumps(batch, default=str, allow_nan=False), file=journal, flush=True)
                records.extend(batch)
        checks = pd.DataFrame(records)
    write_results(frame, config, dest, checks, compare_paper=args.compare_paper)
    print(f"Saved the comparison in {dest / 'report.md'}")


if __name__ == "__main__":
    main()
