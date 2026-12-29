"""Validate and score fresh Lasso, elastic net and linear-ensemble backtests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from mfml import Target

from .audit import AR_PRINTED, PUBLISHED
from .data import SCALE
from .design import DAYS, WINDOW, Formation, ar_benchmark
from .fit import LAYOUTS, scores

LINEAR = ("LASSO", "ENET", "Linear")
DATES = ("target", "origin", "gt_start", "gt_end", "latest_claims")
KEY = ["formation", "target", "model", "aggregation"]
SHOCK_START = pd.Timestamp("2020-03-21")
SHOCK_END = pd.Timestamp("2020-04-25")


def read_runs(paths: list[Path]) -> tuple[pd.DataFrame, dict]:
    """Accept a single run or disjoint runs from the same model specification."""
    paths = list(paths)
    if not paths:
        raise ValueError("supply at least one completed run")
    frames, seen, common = [], set(), None
    for path in paths:
        info = json.loads((path / "settings.json").read_text(encoding="utf-8"))
        settings = info["settings"]
        names = set(settings["days"])
        if not names or seen & names or not names <= set(DAYS):
            raise ValueError("each formation day must come from exactly one run")
        if set(settings["models"]) != set(LINEAR[:2]) or set(settings["layouts"]) != set(LAYOUTS):
            raise ValueError("select LASSO and ENET with both layouts")
        configuration = {
            "environment": info["environment"],
            "seed": settings["seed"],
            "scaling": settings["scaling"],
        }
        if common is not None and common != configuration:
            raise ValueError("runs must use the same environment, seed and scaling")
        common = configuration
        frame = pd.read_csv(path / "forecasts.csv", parse_dates=list(DATES))
        if (
            set(frame.formation) != names
            or not frame.seed.eq(settings["seed"]).all()
            or not frame.scaling.eq(settings["scaling"]).all()
        ):
            raise ValueError("settings and forecast rows disagree")
        frames.append(frame)
        seen.update(names)
    return pd.concat(frames, ignore_index=True), common


def _equal(left, right, field):
    if not np.allclose(left, right, atol=1e-6, rtol=0):
        raise ValueError(f"{field} does not match the reference values")


def validate(frame: pd.DataFrame, target: Target) -> None:
    """Check all six rows per origin against the public inputs and Table 2 timing."""
    if set(frame.formation) != set(DAYS) or frame[KEY].isna().any().any():
        raise ValueError("expected all ten formation days with complete identifiers")
    if frame.duplicated(KEY).any():
        raise ValueError("duplicate forecast")
    if not np.isfinite(frame[["prediction", "actual", "benchmark", "error"]]).all().all():
        raise ValueError("nonfinite forecasts")
    _equal(frame.prediction - frame.actual, frame.error, "forecast error")
    for pos, name in enumerate(DAYS):
        day = Formation(name)
        group = frame[frame.formation == name]
        expected = target.values.index[day.first :]
        needed = pd.MultiIndex.from_product([expected, LINEAR, LAYOUTS])
        keys = pd.MultiIndex.from_frame(group[KEY[1:]])
        if len(keys) != len(needed) or not keys.isin(needed).all():
            raise ValueError(f"{name} must cover its complete target calendar in both layouts")
        if not (
            group.origin.eq(group.target + day.origin).all()
            and group.gt_end.eq(group.origin - pd.Timedelta(days=2)).all()
            and group.gt_start.eq(group.gt_end - pd.Timedelta(days=6)).all()
            and group.latest_claims.eq(group.target - pd.Timedelta(weeks=day.lag)).all()
            and group.claims_lag.eq(day.lag).all()
            and group.n_train.eq(WINDOW - day.lag).all()
            and group.n_features.eq(group.aggregation.map({"umidas": 617, "mean": 89})).all()
        ):
            raise ValueError(f"unexpected information set for {name}")
        # A separate direct autoregression checks the fitted AR on every date.
        reference = ar_benchmark(target, day)
        _equal(group.actual, group.target.map(reference.actual) * SCALE, "revised claims")
        _equal(group.benchmark, group.target.map(reference.prediction) * SCALE, "AR forecast")
        ar_rmse = np.sqrt(np.mean((reference.actual - reference.prediction) ** 2)) * SCALE
        if round(ar_rmse) != AR_PRINTED[pos]:
            raise ValueError(f"unexpected Table 3 AR RMSE for {name}")
        paired = group.pivot(index=["target", "aggregation"], columns="model", values="prediction")
        _equal(paired.Linear, (paired.LASSO + paired.ENET) / 2, "linear ensemble")


def periods(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Keep the original fits. Only the evaluation mask changes across periods."""
    return {
        "all": frame,
        "before March 21": frame[frame.target < SHOCK_START],
        "excluding six weeks": frame[~frame.target.between(SHOCK_START, SHOCK_END)],
    }


def compare(frame: pd.DataFrame) -> pd.DataFrame:
    """Pair forecasts, divide by the same AR RMSE and compare daily lags with print."""
    if (
        frame[KEY].isna().any().any()
        or set(frame.aggregation) != set(LAYOUTS)
        or not frame.groupby(["formation", "model"]).aggregation.nunique().eq(2).all()
    ):
        raise ValueError("use both layouts for every model and day")
    result = []
    for sample, group in periods(frame).items():
        estimates = scores(group).set_index(["formation", "model", "aggregation"])
        for (day, model), part in group.groupby(["formation", "model"], sort=False):
            daily, mean = (estimates.loc[(day, model, method)] for method in LAYOUTS)
            errors = part.assign(absolute_error=(part.prediction - part.actual).abs())
            paired = errors.pivot(index="target", columns="aggregation", values="absolute_error")
            printed = PUBLISHED.loc[day, model] if sample == "all" and model in LINEAR else None
            result.append(
                {
                    "sample": sample,
                    "formation": day,
                    "model": model,
                    "weeks": len(paired),
                    "ar_rmse": daily.ar_rmse,
                    "daily_rmse": daily.rmse,
                    "mean_rmse": mean.rmse,
                    "daily_ratio": daily.ratio,
                    "mean_ratio": mean.ratio,
                    "mean_lower_error": int((paired["mean"] < paired.umidas).sum()),
                    "paper_ratio": printed,
                    "daily_minus_paper": daily.ratio - printed if printed is not None else None,
                    "matches_at_3dp": round(float(daily.ratio), 3) == printed
                    if printed is not None
                    else None,
                }
            )
    # Keep unmatched periods missing. With an object column, adding NumPy
    # booleans can return True instead of the number of matching ratios.
    return pd.DataFrame(result).astype({"matches_at_3dp": "boolean"})
