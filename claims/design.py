"""Table 2 timing, vintage selection and the legacy rolling-window design."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from mfml import MFMLRegressor, Target, Window, make_features, window_dates
from sklearn.linear_model import LinearRegression

WINDOW = 520
DAYS = (
    "Mon_forecast",
    "Tue_nowcast",
    "Wed_nowcast",
    "Thu_nowcast",
    "Fri_nowcast",
    "Sat_nowcast",
    "Sun_backcast",
    "Mon_backcast",
    "Tue_backcast",
    "Wed_backcast",
)


@dataclass(frozen=True)
class Formation:
    """A prediction day in chronological Table 2 order, relative to Saturday."""

    name: str

    def __post_init__(self):
        if self.name not in DAYS:
            raise ValueError(f"unknown formation {self.name!r}, choose one of {DAYS}")

    @property
    def origin(self) -> pd.Timedelta:
        return pd.Timedelta(days=DAYS.index(self.name) - 5)

    @property
    def lag(self) -> int:
        return 2 if self.origin.days < -2 else 1

    @property
    def first(self) -> int:
        return WINDOW + self.lag - 1


def schedule(saturday) -> pd.DataFrame:
    """Explain one target week using the same selectors as the estimators."""
    t = pd.Timestamp(saturday)
    if t.day_of_week != 5:
        raise ValueError("target must be a week ending Saturday")
    idx = pd.date_range(t - pd.Timedelta("14D"), t + pd.Timedelta("5D"))
    entries = []
    for name in DAYS:
        day = Formation(name)
        row = window_dates(
            idx, pd.DatetimeIndex([t]), window=Window(7, "2D", freq="D"), origin=day.origin
        ).iloc[0]
        j = (t - row.end).days
        entries.append(
            (
                name,
                row.origin,
                row.start,
                row.end,
                7 - abs(j),
                j,
                day.lag,
                t - pd.Timedelta(weeks=day.lag),
            )
        )
    return pd.DataFrame(
        entries,
        columns=[
            "formation",
            "origin",
            "gt_start",
            "gt_end",
            "overlap",
            "j",
            "lag",
            "latest_claims",
        ],
    ).set_index("formation")


def ar_benchmark(target: Target, day: Formation, start=None, end=None) -> pd.DataFrame:
    """Fit the direct, single-lag OLS benchmark on the exact archived sample."""
    estimator = MFMLRegressor(
        LinearRegression(),
        window=None,
        origin=day.origin,
        target_lags=(day.lag,),
        train_size=WINDOW - day.lag,
        lag_vintage="fit",
    )
    if start is None:
        start = target.values.index[day.first]
    return estimator.backtest(None, target, start=start, end=end)


def _adjust(raw: pd.DataFrame) -> pd.DataFrame:
    # Fit once per series *per origin*. Full-sample STL would change the experiment.
    from statsmodels.tsa.seasonal import STL

    adjusted = {}
    for name, series in raw.items():
        fit = STL(series, period=7, seasonal=7).fit()
        adjusted[name] = fit.trend + fit.resid
    return pd.DataFrame(adjusted, index=raw.index)


@dataclass(frozen=True)
class Design:
    train: pd.DataFrame
    labels: pd.Series
    new: pd.DataFrame
    origin: pd.Timestamp
    gt_start: pd.Timestamp
    gt_end: pd.Timestamp


def design_at(
    google: pd.DataFrame,
    target: Target,
    when,
    day: Formation,
    *,
    aggregation="umidas",
    scaling="archive",
    adjust=True,
) -> Design:
    """Return one refit's features. The unknown realization never enters the fit.

    `archive` replicates pandas sample statistics over the origin-available
    window. `train` fits scaling only on the final estimation rows. `none`
    leaves scaling to the calling estimator, useful for pipelines and CV.
    """
    return designs_at(
        google, target, when, day, aggregations=(aggregation,), scaling=scaling, adjust=adjust
    )[aggregation]


def designs_at(
    google: pd.DataFrame,
    target: Target,
    when,
    day: Formation,
    *,
    aggregations=("umidas", "mean"),
    scaling="archive",
    adjust=True,
) -> dict[str, Design]:
    """Share one origin-specific STL fit, then aggregate and scale each layout separately."""
    if scaling not in ("archive", "train", "none"):
        raise ValueError("scaling must be archive, train or none")
    idx = target.values.index
    i = idx.get_loc(pd.Timestamp(when))
    if i < day.first:
        raise ValueError(f"first admissible target for {day.name} is {idx[day.first].date()}")
    selected = idx[i - day.first : i + 1]
    if not selected.equals(pd.date_range(end=selected[-1], periods=day.first + 1, freq="W-SAT")):
        raise ValueError("claims dates must be consecutive Saturdays")
    specs = {a: Window(7, delay="2D", aggregation=a, freq="D") for a in aggregations}
    if not specs:
        raise ValueError("choose at least one aggregation")
    timing = window_dates(
        google.index, selected, window=next(iter(specs.values())), origin=day.origin
    )
    origin = timing.origin.iloc[-1]
    raw = google.loc[timing.start.iloc[0] : timing.end.iloc[-1]]
    if not np.isfinite(raw.to_numpy()).all():
        raise ValueError("incomplete search data within the estimation window")
    daily = _adjust(raw) if adjust else raw
    vintage = target.as_of(origin).loc[selected]
    lag = day.lag
    if vintage.iloc[:-lag].isna().any() or vintage.iloc[-lag:].notna().any():
        raise ValueError("claims release calendar disagrees with Table 2")
    rows = slice(lag, -lag)
    designs = {}
    for name, spec in specs.items():
        x = make_features(daily, selected, window=spec, origin=day.origin)
        x.insert(0, "AR", vintage.shift(lag))
        if scaling != "none":
            reference = x if scaling == "archive" else x.iloc[rows]
            scale = reference.std(ddof=1)
            x = (x - reference.mean()) / scale.mask(scale == 0, 1)
        designs[name] = Design(
            train=x.iloc[rows],
            labels=vintage.iloc[rows],
            new=x.iloc[[-1]],
            origin=origin,
            gt_start=timing.start.iloc[-1],
            gt_end=timing.end.iloc[-1],
        )
    return designs
