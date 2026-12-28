"""Re-estimate the study one forecast origin at a time with the public mfml API."""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from mfml import DenseEnsembleRegressor, ElasticNetBIC, rmse, rmse_ratio
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from .audit import INDIVIDUAL, ensembles
from .data import DEFAULT, SCALE, inputs
from .design import DAYS, Formation, designs_at

LAYERS = {"NN1": (89,), "NN2": (89, 10), "NN3": (89, 10, 3)}
TREES = ("RF", "XGB", "CAT")
MODELS = INDIVIDUAL + TREES
LAYOUTS = ("umidas", "mean")


def estimator(name: str, *, seed=42, members=None, epochs=None):
    """Construct a fresh estimator. BIC uses the grids from the research scripts."""
    if name not in LAYERS and (members is not None or epochs is not None):
        raise ValueError("members and epochs apply only to neural models")
    if name in ("LASSO", "ENET"):
        lasso = name == "LASSO"
        return ElasticNetBIC(
            l1_ratio=1.0 if lasso else 0.5,
            alphas=np.arange(0.001, 0.1, 0.002) if lasso else np.arange(0.001, 0.11, 0.001),
            selection="random",
            random_state=seed,
            tol=1e-7,
            max_iter=50_000,
        )
    if name in LAYERS:
        return DenseEnsembleRegressor(
            hidden_layer_sizes=LAYERS[name],
            l1=0.001,
            members=10 if members is None else members,
            epochs=700 if epochs is None else epochs,
            reduction="mean",
            random_state=seed,
        )
    if name == "RF":
        return RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=1)
    if name == "XGB":
        from xgboost import XGBRegressor

        return XGBRegressor(n_estimators=100, random_state=seed, n_jobs=1)
    if name == "CAT":
        from catboost import CatBoostRegressor

        return CatBoostRegressor(
            iterations=100,
            random_seed=seed,
            thread_count=1,
            verbose=False,
            allow_writing_files=False,
        )
    raise ValueError(f"unknown model {name!r}")


def _at_origin(google, target, date, formation, models, layouts, scaling, seed, members, epochs):
    # Share the expensive rolling STL fit across both layouts and all estimators.
    designs = designs_at(google, target, date, formation, aggregations=layouts, scaling=scaling)
    rows = []
    for layout, data in designs.items():
        ar = LinearRegression().fit(data.train[["AR"]], data.labels)
        benchmark = float(ar.predict(data.new[["AR"]])[0])
        estimates, details = {}, {}
        for name in models:
            options = {"members": members, "epochs": epochs} if name in LAYERS else {}
            fitted = estimator(name, seed=seed, **options).fit(data.train, data.labels)
            estimates[name] = float(fitted.predict(data.new)[0])
            if isinstance(fitted, ElasticNetBIC):
                details[name] = dict(
                    alpha=fitted.alpha_,
                    n_selected=fitted.n_selected_,
                    bic_gap=fitted.bic_gap_,
                    grid_at_limit=int((fitted.n_iter_path_ >= fitted.max_iter).sum()),
                    selected_at_limit=bool(fitted.n_iter_ >= fitted.max_iter),
                )
        if set(INDIVIDUAL) <= estimates.keys():
            estimates.update(ensembles(estimates))
        else:
            if {"LASSO", "ENET"} <= estimates.keys():
                estimates["Linear"] = (estimates["LASSO"] + estimates["ENET"]) / 2
            if LAYERS.keys() <= estimates.keys():
                estimates["ANN"] = sum(estimates[k] for k in LAYERS) / 3

        actual = target.values.at[date]  # scoring only
        if not np.isfinite([*estimates.values(), benchmark, actual]).all():
            raise ValueError(f"nonfinite outcome or estimate for {date}")
        for name, value in estimates.items():
            neural = name in LAYERS or name in ("ANN", "All", "All_by_family")
            rows.append(
                dict(
                    target=date,
                    formation=formation.name,
                    origin=data.origin,
                    gt_start=data.gt_start,
                    gt_end=data.gt_end,
                    claims_lag=formation.lag,
                    latest_claims=data.labels.index[-1],
                    n_train=len(data.labels),
                    n_features=data.train.shape[1],
                    model=name,
                    aggregation=layout,
                    scaling=scaling,
                    seed=seed,
                    members=(10 if members is None else members) if neural else None,
                    epochs=(700 if epochs is None else epochs) if neural else None,
                    prediction=value * SCALE,
                    actual=actual * SCALE,
                    benchmark=benchmark * SCALE,
                    error=(value - actual) * SCALE,
                    **details.get(name, {}),
                )
            )
    return rows


def forecasts(
    root: Path = DEFAULT,
    *,
    start="2020-03-21",
    end=None,
    days=("Mon_backcast",),
    models=("LASSO",),
    layouts=LAYOUTS,
    scaling="archive",
    seed=42,
    members=None,
    epochs=None,
    jobs=1,
) -> Iterator[list[dict]]:
    """Yield one batch per target and formation. Only the three input CSVs are read.

    The default fits Lasso twice for a single Monday backcast. Dates are target
    Saturdays, never forecast-formation dates. Parallel results may arrive out of order.
    """
    for values, choices, what in (
        (days, DAYS, "formation days"),
        (models, MODELS, "models"),
        (layouts, LAYOUTS, "layouts"),
    ):
        if not values or len(set(values)) != len(values) or not set(values) <= set(choices):
            raise ValueError(f"choose unique {what} from {choices}")
    if jobs < 1:
        raise ValueError("jobs must be positive")
    if scaling not in ("archive", "train"):
        raise ValueError("study estimates require archive or train scaling")
    if seed < 0 or seed >= 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    if (members is not None or epochs is not None) and not LAYERS.keys() & set(models):
        raise ValueError("members and epochs apply only to neural models")
    if any(v is not None and v < 1 for v in (members, epochs)):
        raise ValueError("members and epochs must be positive")
    google, target = inputs(root)
    idx = target.values.index
    lo, hi = pd.Timestamp(start), pd.Timestamp(end if end is not None else start)
    if lo not in idx or hi not in idx or hi < lo:
        raise ValueError("choose a valid range of target Saturdays within the claims calendar")
    tasks = []
    for name in days:
        formation = Formation(name)
        dates = idx[formation.first :]
        if hi < dates[0] or lo < idx[Formation("Mon_backcast").first]:
            raise ValueError(f"no evaluable start for {name}. First target is {dates[0].date()}")
        if lo < dates[0]:
            warnings.warn(
                f"{name} starts on {dates[0].date()} because it needs the second claims lag.",
                UserWarning,
                stacklevel=2,
            )
        tasks.extend((date, formation) for date in dates[(dates >= lo) & (dates <= hi)])
    # Longer post-shock fits first. Limit nested BLAS threads in each worker.
    tasks.sort(key=lambda t: t[0], reverse=True)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        yield from Parallel(n_jobs=min(jobs, len(tasks)), return_as="generator_unordered")(
            delayed(_at_origin)(
                google, target, date, day, models, layouts, scaling, seed, members, epochs
            )
            for date, day in tasks
        )


def scores(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute full-precision RMSEs and ratios for one run in original claims units."""
    keys = ["formation", "model", "aggregation"]
    if frame.empty or frame.duplicated([*keys, "target"]).any():
        raise ValueError("expected one prediction per target, formation, model and layout")
    if not np.isfinite(frame[["actual", "prediction", "benchmark"]]).all().all():
        raise ValueError("incomplete forecasts")
    for _, panel in frame.groupby("formation"):
        counts = panel.groupby(["model", "aggregation"]).size()
        if not counts.eq(panel.target.nunique()).all():
            raise ValueError("models and layouts must cover the same target dates")
        for field in ("actual", "benchmark"):
            spread = panel.groupby("target")[field].agg(["min", "max"])
            if not np.allclose(spread["min"], spread["max"], rtol=0, atol=1e-6):
                raise ValueError(f"{field} differs across models on the same origin")
    result = []
    for (formation, model, layout), part in frame.groupby(keys, sort=False):
        result.append(
            dict(
                formation=formation,
                model=model,
                aggregation=layout,
                n=len(part),
                rmse=rmse(part.actual, part.prediction),
                ar_rmse=rmse(part.actual, part.benchmark),
                ratio=rmse_ratio(part.actual, part.prediction, part.benchmark),
            )
        )
    return pd.DataFrame(result)
