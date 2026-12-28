"""Produce a Markdown scorecard for one verified ten-day linear forecast run."""

from __future__ import annotations

import numpy as np

from .comparison import LINEAR
from .design import DAYS

MODEL_NAMES = {"LASSO": "Lasso", "ENET": "Elastic net", "Linear": "Linear ensemble"}
DAY_NAMES = (
    "Monday nowcast",
    "Tuesday nowcast",
    "Wednesday nowcast",
    "Thursday nowcast",
    "Friday nowcast",
    "Saturday nowcast",
    "Sunday backcast",
    "Monday backcast",
    "Tuesday backcast",
    "Wednesday backcast",
)


def _values(table, sample):
    return table.loc[table["sample"] == sample].set_index(["formation", "model"])


def _row(values):
    return "| " + " | ".join(values) + " |"


def _limits(affected, checks, base, sensitivity):
    if affected.empty:
        return "No penalty search reached the iteration cap."
    lines = [
        f"At least one candidate reached 50,000 iterations in {len(affected):,} searches. "
        f"The selected penalty reached that cap in {int(affected.selected_at_limit.sum()):,} "
        "of them. These counts include both layouts."
    ]
    if checks is not None and sensitivity is not None:
        count = int((~np.isclose(checks.alpha, checks.new_alpha, atol=1e-12, rtol=0)).sum())
        revised = _values(sensitivity, "all")
        difference = (
            base[["daily_ratio", "mean_ratio"]] - revised[["daily_ratio", "mean_ratio"]]
        ).abs()
        lines.extend(
            [
                f"We repeated all {len(checks):,} affected searches at "
                f"{int(checks.new_limit.iloc[0]):,} iterations with the same seed and tolerance. "
                f"The selected penalty changed in {count} searches. "
                f"{int(checks.new_grid_at_limit.sum())} candidates reached the higher cap.",
                f"The largest change in an individual prediction was "
                f"{checks.difference.abs().max():,.2f} claims. The largest absolute change in any "
                f"full-sample ratio was {difference.to_numpy().max():.8f}. "
                "The main results retain the original limit.",
            ]
        )
    return "\n\n".join(lines)


def report(table, config, affected, checks=None, sensitivity=None):
    """Use unrounded ratios for comparisons and display four decimals for fresh fits."""
    full = _values(table, "all")
    before = _values(table, "before March 21")
    other = _values(table, "excluding six weeks")
    metadata = config["environment"]
    n = int(full.xs("LASSO", level="model").weeks.sum())
    text = [
        "# Weekly claims at all ten forecast dates",
        f"We fitted Lasso and elastic net with both daily lags and weekly means at {n:,} "
        f"forecast origins. The {4 * n:,} model fits use mfml {metadata['mfml']}, "
        f"seed {config['seed']} and the `{config['scaling']}` scaling rule. "
        "The linear ensemble averages the two predictions for each week before scoring. "
        "All estimates use the public input series. No archived forecast enters estimation.",
        "The forecast dates run from the Monday before the target Saturday through the "
        "following Wednesday. Searches arrive with a two-day delay. Thursday's claims release "
        "changes the latest available claims lag from two weeks to one. The benchmark changes "
        "at the same time. Only the Monday backcast includes the full Sunday-to-Saturday "
        "search window for the target week. Other dates use the latest seven released days.",
        "![Lasso and elastic net with daily lags and seven-day means](ten-days.png)",
        "## Comparison with the paper",
        "Each score is model RMSE divided by the RMSE of the direct autoregression for the "
        "same target dates. Lower values are better. The reference values come from Tables 3 "
        "and 4 of [Borup, Rapach and Schütte (2023)](https://doi.org/10.1016/j.ijforecast.2022.05.005). "
        "Only the daily specification has a published counterpart. The matches below use "
        "the full-precision ratio rounded once to three decimals.",
    ]
    rows = [
        _row(
            [
                "Daily model",
                "Matches",
                "Largest absolute gap",
                "Mean better, full sample",
                "Mean better, early sample",
            ]
        ),
        _row(["---"] + ["---:"] * 4),
    ]
    for model in LINEAR:
        day = full.xs(model, level="model")
        early = before.xs(model, level="model")
        rows.append(
            _row(
                [
                    MODEL_NAMES[model],
                    f"{day.matches_at_3dp.sum()}/10",
                    f"{day.daily_minus_paper.abs().max():.5f}",
                    f"{(day.mean_ratio < day.daily_ratio).sum()}/10",
                    f"{(early.mean_ratio < early.daily_ratio).sum()}/10",
                ]
            )
        )
    text.extend(
        [
            "\n".join(rows),
            "The last two columns count formation days for which a seven-day mean per search "
            "term yields a lower RMSE than separate daily lags. The comparison of input layouts "
            "is an extension. Both use the same seven search dates and select penalties separately. "
            "Averaging preserves one feature per search term and reduces the total number of "
            "predictors from 617 to 89, including the claims lag.",
            "## Results by formation day",
            "**Full** covers January 2015 through December 2020. The first three nowcasts have "
            "312 targets beginning January 10, 2015. The remaining days have 313 beginning January 3. "
            "**Early** ends March 14, 2020 (271 or 272 weeks). **Excluding six** removes only "
            "the six Saturdays from March 21 to April 25, 2020 (306 or 307 weeks). The latter "
            "is a retrospective sensitivity check. These masks change the scoring dates only. "
            "Subsequent training windows still include the surge.",
        ]
    )
    for key in LINEAR:
        text.append("### " + MODEL_NAMES[key])
        rows = [
            _row(
                [
                    "Formation day",
                    "Paper",
                    "Full daily",
                    "Full mean",
                    "Early daily",
                    "Early mean",
                    "Excluding six daily",
                    "Excluding six mean",
                ]
            ),
            _row(["---"] + ["---:"] * 7),
        ]
        for day, name in zip(DAYS, DAY_NAMES, strict=True):
            i = (day, key)
            values = [name, f"{full.at[i, 'paper_ratio']:.3f}"]
            for sample in (full, before, other):
                values.extend(f"{sample.at[i, col]:.4f}" for col in ("daily_ratio", "mean_ratio"))
            rows.append(_row(values))
        text.append("\n".join(rows))
    text.extend(
        [
            "## Solver sensitivity",
            _limits(affected, checks, full, sensitivity),
            "## Interpretation",
            "The numbers above are fresh fits with explicit solver settings. An audit that "
            "scores saved forecasts answers a different question. Penalty grids, software "
            "versions, solver settings and random seeds can affect fresh estimates. The "
            "available records do not establish the cause of every historical discrepancy. "
            "This exercise covers the linear models and their ensemble. It involves no neural "
            "network retraining.",
        ]
    )
    return "\n\n".join(text) + "\n"
