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
        capped = int(checks.new_grid_at_limit.sum())
        penalty_result = (
            "All selected penalties stayed the same."
            if count == 0
            else f"The selected penalty changed in {count} of {len(checks)} searches."
        )
        limit_result = (
            "No candidate reached the higher cap."
            if capped == 0
            else f"Candidates at the higher cap totaled {capped}."
        )
        revised = _values(sensitivity, "all")
        difference = (
            base[["daily_ratio", "mean_ratio"]] - revised[["daily_ratio", "mean_ratio"]]
        ).abs()
        lines.extend(
            [
                f"We repeated all {len(checks):,} affected searches at "
                f"{int(checks.new_limit.iloc[0]):,} iterations with the same seed and tolerance. "
                f"{penalty_result} {limit_result}",
                f"The largest change in an individual prediction was "
                f"{checks.difference.abs().max():,.2f} claims. The largest absolute change in any "
                f"full-sample ratio was {difference.to_numpy().max():.8f}. "
                "The main results retain the original limit.",
            ]
        )
    return "\n\n".join(lines)


def ensemble_gains(table):
    """Return the reduction in RMSE over the same day's AR, as a percentage."""
    linear = table.loc[table.model == "Linear"]
    ratios = linear.pivot(index="formation", columns="sample", values="daily_ratio")
    samples = ["all", "before March 21", "excluding six weeks"]
    return 100 * (1 - ratios.loc[list(DAYS), samples])


def _daily_summary(table, full):
    """Show the forecast calendar and both absolute and relative accuracy."""
    gains = ensemble_gains(table)
    rows = [
        _row(["Forecast day", "Weeks", "AR RMSE", "Daily RMSE", "Full", "Early", "Excluding six"]),
        _row(["---"] + ["---:"] * 6),
    ]
    for day, name in zip(DAYS, DAY_NAMES, strict=True):
        row = full.loc[(day, "Linear"), :]
        rows.append(
            _row(
                [
                    name,
                    str(int(row.weeks)),
                    f"{row.ar_rmse:,.0f}",
                    f"{row.daily_rmse:,.0f}",
                    *(f"{value:.1f}%" for value in gains.loc[day]),
                ]
            )
        )
    return "\n".join(rows)


def _layout_table(model, samples):
    """Pair the two layouts on identical targets in each evaluation period."""
    rows = [
        _row(
            [
                "Forecast day",
                "Full daily",
                "Full mean",
                "Early daily",
                "Early mean",
                "Excluding six daily",
                "Excluding six mean",
            ]
        ),
        _row(["---"] + ["---:"] * 6),
    ]
    for day, name in zip(DAYS, DAY_NAMES, strict=True):
        key = (day, model)
        values = [name]
        for sample in samples:
            values.extend(f"{sample.at[key, col]:.4f}" for col in ("daily_ratio", "mean_ratio"))
        rows.append(_row(values))
    return "\n".join(rows)


def _reference(full):
    """Keep the original published values and single-rounding check available for replication."""
    rows = [
        _row(["Daily model", "Matches", "Largest absolute gap"]),
        _row(["---", "---:", "---:"]),
    ]
    for model in LINEAR:
        day = full.xs(model, level="model")
        rows.append(
            _row(
                [
                    MODEL_NAMES[model],
                    f"{day.matches_at_3dp.sum()}/{len(day)}",
                    f"{day.daily_minus_paper.abs().max():.5f}",
                ]
            )
        )
    # The reference belongs to the daily model only. Keep both versions at
    # their own display precision, and keep the original ratios in the CSV.
    rows.extend(
        [
            "",
            _row(
                [
                    "Forecast day",
                    "Lasso paper",
                    "Lasso fit",
                    "Elastic net paper",
                    "Elastic net fit",
                    "Ensemble paper",
                    "Ensemble fit",
                ]
            ),
            _row(["---"] + ["---:"] * 6),
        ]
    )
    for day, name in zip(DAYS, DAY_NAMES, strict=True):
        values = [name]
        for model in LINEAR:
            row = full.loc[(day, model), :]
            values.extend([f"{row.paper_ratio:.3f}", f"{row.daily_ratio:.4f}"])
        rows.append(_row(values))
    return "\n".join(rows)


def report(table, config, affected, checks=None, sensitivity=None):
    """Summarize forecast accuracy, the averaging experiment and optional replication checks."""
    full = _values(table, "all")
    before = _values(table, "before March 21")
    other = _values(table, "excluding six weeks")
    metadata = config["environment"]
    n = int(full.xs("LASSO", level="model").weeks.sum())
    text = [
        "# Forecasting weekly claims with daily searches",
        "How much can we learn before Thursday’s claims release? For each target week, "
        "we estimate claims on six days while the week is in progress (nowcasts) and "
        "four more days after it ends (backcasts). The target is the revised number "
        "of initial claims for the week ending Saturday.",
        "## How much do daily searches help?",
        "The **daily forecast** averages Lasso and elastic net predictions. Each model "
        "uses seven separate days for each of 88 search terms and the latest available "
        "claims observation. The **autoregression (AR)** uses only the claims lag. "
        "We refit both approaches at each forecast date.",
        "![Reduction in RMSE for the daily ensemble relative to the AR, by forecast day "
        "and evaluation period](accuracy.png)",
        "The first two error columns give full-sample root mean squared error (RMSE) "
        "in claims. The percentages show how much the daily forecast reduced RMSE "
        "relative to that day’s AR. A negative percentage means the AR did better.",
        _daily_summary(table, full),
        "**Full** covers January 2015 through December 2020. **Early** ends March 14, "
        "2020 (271 or 272 weeks). **Excluding six** omits the six Saturdays from March 21 "
        "through April 25, 2020 (306 or 307 weeks). Both checks change only the weeks "
        "used for scoring. Later training windows still contain the surge.",
        "### What changes during the week?",
        "The study allows two calendar days for searches to arrive. Each forecast uses "
        "the latest seven available days. Only the Monday backcast covers the exact "
        "Sunday–Saturday target week. On Thursday the previous week’s initial claims "
        "figure arrives. The claims lag switches from two weeks to one, so the AR "
        "benchmark also changes. The first three nowcasts start on January 10, 2015. "
        "The other seven series start on January 3.",
        "## Daily lags or a seven-day mean?",
        "The paper gives each day a separate input. As an extension we average the "
        "same seven observations within each search term. Including the claims lag, "
        "this reduces the number of predictors from 617 to 89. Each layout selects "
        "its own penalty. The linear ensemble averages predictions before scoring.",
        "![Lasso and elastic net with daily lags and seven-day means](ten-days.png)",
    ]
    counts = [
        _row(["Model", "Full", "Early", "Excluding six"]),
        _row(["---", "---:", "---:", "---:"]),
    ]
    for key in LINEAR:
        totals = []
        for sample in (full, before, other):
            pair = sample.xs(key, level="model")
            totals.append(f"{(pair.mean_ratio < pair.daily_ratio).sum()}/{len(pair)}")
        counts.append(_row([MODEL_NAMES[key], *totals]))
    text.extend(
        [
            "The table counts the forecast days on which the seven-day mean had a lower "
            "RMSE than separate daily inputs. We use unrounded errors for this comparison.",
            "\n".join(counts),
            "The next three tables divide each model’s RMSE by the AR RMSE for the "
            "same weeks. **Lower ratios are better.** For example, 0.75 means 25% lower "
            "RMSE than the AR. Ratios above one favor the AR.",
        ]
    )
    for model in LINEAR:
        text.extend(["### " + MODEL_NAMES[model], _layout_table(model, (full, before, other))])
    text.extend(
        [
            "## Run details",
            f"These are new estimates from the public inputs. At {n:,} forecast origins, "
            f"we made {4 * n:,} model fits using mfml {metadata['mfml']}, seed {config['seed']} "
            f"and the `{config['scaling']}` scaling rule. We used no saved predictions "
            "in estimation and trained no neural networks.",
            "## Solver sensitivity",
            _limits(affected, checks, full, sensitivity),
            "<details>\n<summary>Comparison with the paper</summary>",
            "Only the daily layout has a counterpart in Tables 3 and 4 of "
            "[Borup, Rapach and Schütte (2023)](https://doi.org/10.1016/j.ijforecast.2022.05.005). "
            "The check rounds each full-precision ratio once to three decimals. The "
            "generated `comparison.csv` records each printed value, estimate and difference.",
            _reference(full),
            "</details>",
            "[Forecasting guide](https://github.com/Christianmontes/mfml-claims/blob/main/docs/guide.md) "
            "· [Replication note](https://github.com/Christianmontes/mfml-claims/blob/main/docs/replication.md)",
        ]
    )
    return "\n\n".join(text) + "\n"
