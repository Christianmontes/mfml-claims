"""Compare separate search days with weekly averages over identical Monday targets."""

import argparse
from pathlib import Path

import pandas as pd

from claims.comparison import compare as compare_days


def compare(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep the original fits. Only the evaluation mask changes across periods."""
    required = pd.date_range("2015-01-03", "2020-12-26", freq="W-SAT")
    if (
        set(frame.formation) != {"Mon_backcast"}
        or set(frame.aggregation) != {"umidas", "mean"}
        or frame.model.isna().any()
        or not frame.groupby("model").aggregation.nunique().eq(2).all()
    ):
        raise ValueError("use a Monday backcast run with both layouts for every model")
    if not pd.DatetimeIndex(frame.target.unique()).sort_values().equals(required):
        raise ValueError("expected all 313 target Saturdays in 2015–2020")
    return compare_days(frame)[
        ["sample", "model", "weeks", "daily_ratio", "mean_ratio", "mean_lower_error"]
    ]


def plot(result: pd.DataFrame, path: Path) -> None:
    """Draw a comparison of the two linear fits. No individual forecasts enter the image."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    if not {"LASSO", "ENET"}.issubset(result.model):
        raise ValueError("the comparison plot requires both LASSO and ENET")
    ink, teal, orange = "#14334A", "#00796C", "#BD4A24"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    fig.subplots_adjust(left=0.11, right=0.97, top=0.65, bottom=0.17, wspace=0.32)
    fig.text(
        0.025, 0.9, "Estimating weekly claims on Monday", fontsize=17, weight="bold", color=ink
    )
    fig.legend(
        [Patch(color=teal), Patch(color=orange)],
        ["Seven daily lags per search term", "One weekly mean per search term"],
        loc="upper left",
        bbox_to_anchor=(0.015, 0.86),
        frameon=False,
        ncol=2,
        labelcolor=ink,
        fontsize=10,
    )
    periods = [("all", "2015–2020"), ("before March 21", "Through March 14, 2020")]
    for ax, (sample, label) in zip(axes, periods, strict=True):
        table = result.loc[result["sample"] == sample].set_index("model")
        table = table.loc[["LASSO", "ENET"]]
        ax.set_title(
            f"{label}  ·  {table.weeks.iloc[0]} weeks", loc="left", fontsize=11, color=ink, pad=12
        )
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E2E9EC")
        ax.axvline(1, color="#758A9A", lw=1, ls="--")
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.50", "0.75", "1.00"])
        ax.set_xlim(0, 1.015)
        ax.set_yticks([1, 0], ["Lasso", "Elastic net"])
        ax.tick_params(length=0, pad=7, colors=ink, labelsize=10)
        for field, offset, color in [("daily_ratio", 0.17, teal), ("mean_ratio", -0.17, orange)]:
            bars = ax.barh([1 + offset, offset], table[field], height=0.28, color=color)
            ax.bar_label(bars, fmt="%.3f", padding=4, color=ink, fontsize=10)
    fig.text(
        0.025,
        0.033,
        "RMSE relative to the autoregressive benchmark (1.00). Lower values indicate smaller errors.",
        fontsize=10,
        color=ink,
    )
    try:
        with path.open("xb") as file:
            fig.savefig(file, format="png", facecolor="white", dpi=165)
    finally:
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="directory with the completed forecasts.csv")
    parser.add_argument(
        "--plot", type=Path, help="save a new PNG for the Lasso and elastic net comparison"
    )
    args = parser.parse_args()
    data = pd.read_csv(args.run / "forecasts.csv", parse_dates=["target"])
    result = compare(data)
    print(result.round(6).to_string(index=False))
    if args.plot:
        plot(result, args.plot)
