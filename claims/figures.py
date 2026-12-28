"""Rebuild selected descriptive plots from named series in the chosen archive."""

from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from .audit import INDIVIDUAL, _panel, ensembles
from .data import SCALE
from .design import _adjust

INK = "#14334A"
TEAL = "#00796C"
RUST = "#C94925"
GOLD = "#B07802"
PURPLE = "#805CA7"
FORMATION = {
    "Mon_forecast": ("Monday nowcast", INK, "o"),
    "Tue_nowcast": ("Tuesday nowcast", RUST, "s"),
    "Thu_nowcast": ("Thursday nowcast", PURPLE, "^"),
    "Mon_backcast": ("Monday backcast", TEAL, "D"),
}
TERMS = ["file for unemployment", "unemployment office"]


def _panels(rows, cols, title, caption):
    fig, axes = plt.subplots(rows, cols, figsize=(11, 6.8), squeeze=False)
    fig.subplots_adjust(left=0.075, right=0.98, top=0.805, bottom=0.12, wspace=0.14, hspace=0.43)
    fig.text(0.075, 0.94, title, weight="bold", fontsize=17, color=INK)
    fig.text(0.075, 0.037, caption, fontsize=9, color="#425C6C")
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DAE2E7", linewidth=0.75)
        ax.tick_params(length=0, pad=5, colors="#425C6C", labelsize=9)
        ax.spines[:].set_visible(False)
    return fig, axes


def _save(fig, path):
    try:
        fig.savefig(path, facecolor="white", dpi=165)
    finally:
        plt.close(fig)


def _legend(fig, axis):
    handles, labels = axis.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0.065, 0.915),
        frameon=False,
        ncol=len(labels),
        fontsize=9,
        labelcolor=INK,
    )


def _context(dest, searches, target):
    # Descriptive chart only. Its full-sample seasonal adjustment must never
    # enter the forecast pipeline, where each origin has its own STL fit.
    weeks = target.values.index
    subset = searches.loc[weeks[0] - pd.Timedelta("6D") : weeks[-1], TERMS]
    search = _adjust(subset).loc["2020-01-01":]
    search = (search - search.mean()) / search.std(ddof=1)
    search.index = search.index + pd.Timedelta("2D")
    weekly = target.values.loc["2020-01-04":].copy() * SCALE / 1e6
    weekly.index = weekly.index + pd.Timedelta("5D")
    fig, axes = _panels(
        2,
        1,
        "Weekly claims and daily searches in 2020",
        "Series shown on assumed publication dates. The claims bars use revised values. Search volumes are standardized over 2020.",
    )
    ax, bx = axes[:, 0]
    ax.set_title("Initial claims, millions", loc="left", fontsize=11, color=INK)
    ax.bar(weekly.index, weekly, width=5, color=INK)
    bx.set_title("Daily searches, standard deviations", loc="left", fontsize=11, color=INK)
    for term, color in zip(TERMS, (TEAL, RUST), strict=True):
        bx.plot(search.index, search[term], color=color, label=term, linewidth=1.6)
    for axis in (ax, bx):
        axis.set_xlim(pd.Timestamp("2020-01-01"), pd.Timestamp("2021-01-03"))
        axis.xaxis.set_major_locator(mdates.MonthLocator())
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    _legend(fig, bx)
    _save(fig, dest / "figure1.png")


def _forecasts(dest, target, panels, benchmark, source):
    fig, axes = _panels(
        2,
        2,
        "Forecasts as claims surged in spring 2020",
        f"Millions of claims by target Saturday. Bars show revised outcomes. Forecasts use the {source} and equal family weights for the ensemble.",
    )
    y = target.values.loc["2020-03-07":"2020-04-18"] * SCALE / 1e6
    models = {
        "AR benchmark": benchmark,
        "Lasso": panels["LASSO"],
        "Two-layer neural network": panels["NN2"],
        "All-model ensemble": ensembles(panels)["All_by_family"],
    }
    for ax, (title, frame) in zip(axes.flat, models.items(), strict=True):
        ax.bar(y.index, y, color="#D8E3EB", width=4.8, label="Claims")
        for day, (label, color, marker) in FORMATION.items():
            x = frame.loc[y.index, day] * SCALE / 1e6
            ax.plot(
                y.index, x, color=color, marker=marker, markersize=4, label=label, linewidth=1.5
            )
        ax.set_title(title, fontsize=11, loc="left", color=INK)
        ax.set_xticks(y.index, y.index.strftime("%d %b"))
    limits = min(0, *(a.get_ylim()[0] for a in axes.flat)), max(a.get_ylim()[1] for a in axes.flat)
    for ax in axes.flat:
        ax.set_ylim(limits)
    _legend(fig, axes[0, 0])
    _save(fig, dest / "figure2.png")


def _counts(dest, counts, source):
    fig, axes = _panels(
        2,
        2,
        "Predictors selected over time",
        f"Counts as recorded in OutputDF in the {source}. Each forecast has up to 617 candidate predictors. Columns are selected by day name.",
    )
    top = max(x.max().max() for x in counts.values()) * 1.05
    for ax, (day, (label, _, _)) in zip(axes.flat, FORMATION.items(), strict=True):
        for key, name, color in [("ENET", "Elastic net", GOLD), ("LASSO", "Lasso", TEAL)]:
            values = counts[key][day].dropna()
            ax.plot(values.index, values, label=name, color=color, linewidth=1.1)
        ax.set_title(label, fontsize=11, loc="left", color=INK)
        ax.set_ylim(0, top)
        ax.set_xlim(pd.Timestamp("2015-01-01"), pd.Timestamp("2020-12-31"))
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    _legend(fig, axes[0, 0])
    _save(fig, dest / "figure5.png")


def plot(dest, searches, target, root, research):
    """Draw figures after audit() has checked all forecast panels and errors."""
    source = "public download" if research is None else "research archive"
    base = root / "Results" if research is None else research / "Results" / "NSA" / "GT"
    panels, counts = {}, {}
    idx = target.values.index
    for model in INDIVIDUAL:
        folder = base / model
        if model in ("LASSO", "ENET"):
            if research is not None:
                folder = folder / "BIC"
            counts[model] = _panel(folder, "OutputDF", idx)
        panels[model] = _panel(folder, "Forecast", idx)
        if model == "LASSO":
            benchmark = _panel(folder, "ForecastAR", idx)
    _context(dest, searches, target)
    _forecasts(dest, target, panels, benchmark, source)
    _counts(dest, counts, source)
