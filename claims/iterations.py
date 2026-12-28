"""Recheck entire penalty grids that reached the study's iteration limit."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config

from .comparison import KEY, LINEAR
from .data import SCALE
from .design import Formation, designs_at
from .fit import estimator

CHECK_LIMIT = 500_000


def flagged(frame: pd.DataFrame) -> pd.DataFrame:
    """Include every affected grid, even if its winning candidate finished early."""
    fits = frame[frame.model.isin(LINEAR[:2])]
    counts = fits.grid_at_limit
    if (
        counts.isna().any()
        or not counts.ge(0).all()
        or not (counts % 1 == 0).all()
        or not fits.selected_at_limit.isin([True, False]).all()
        or (fits.selected_at_limit.eq(True) & counts.eq(0)).any()
    ):
        raise ValueError("invalid or missing iteration diagnostics")
    return fits.loc[counts.gt(0)].copy()


def _repeat(google, target, day, date, fits):
    windows = list(fits.aggregation.unique())
    designs = designs_at(
        google,
        target,
        date,
        Formation(day),
        aggregations=windows,
        scaling=fits.scaling.iloc[0],
    )
    result = []
    for row in fits.itertuples():
        data = designs[row.aggregation]
        fit = estimator(row.model, seed=int(row.seed)).set_params(max_iter=CHECK_LIMIT)
        fit.fit(data.train, data.labels)
        checked = float(fit.predict(data.new)[0]) * SCALE
        result.append(
            {
                **{field: getattr(row, field) for field in KEY},
                "seed": row.seed,
                "scaling": row.scaling,
                "grid_at_limit": int(row.grid_at_limit),
                "selected_at_limit": bool(row.selected_at_limit),
                "alpha": row.alpha,
                "prediction": row.prediction,
                "new_limit": CHECK_LIMIT,
                "new_alpha": fit.alpha_,
                "new_prediction": checked,
                "difference": checked - row.prediction,
                "max_iterations": int(fit.n_iter_path_.max()),
                "selected_iterations": int(fit.n_iter_),
                "new_grid_at_limit": int((fit.n_iter_path_ >= CHECK_LIMIT).sum()),
            }
        )
    return result


def repeat_grids(frame, google, target, *, jobs=1) -> Iterator[list[dict]]:
    """Refit capped grids with the original seed, training window and penalty grid."""
    if jobs < 1:
        raise ValueError("jobs must be positive")
    affected = flagged(frame)
    if affected.empty:
        return
    if affected.seed.nunique() != 1 or affected.scaling.nunique() != 1:
        raise ValueError("expected one seed and scaling rule")
    groups = affected.groupby(["formation", "target"], sort=False)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        yield from Parallel(n_jobs=min(jobs, len(groups)), return_as="generator_unordered")(
            delayed(_repeat)(google, target, day, date, fits) for (day, date), fits in groups
        )


def revised_panel(frame: pd.DataFrame, checks: pd.DataFrame) -> pd.DataFrame:
    """Construct a separate sensitivity panel without editing the original forecasts."""
    affected = flagged(frame).set_index(KEY).sort_index()
    if affected.empty and checks.empty:
        return frame.copy()
    if checks.empty or checks.duplicated(KEY).any():
        raise ValueError("expected exactly one recheck per affected grid")
    checked = checks.set_index(KEY).sort_index()
    if not checked.index.equals(affected.index):
        raise ValueError("iteration checks must cover all and only the affected grids")
    if (
        not checked.new_limit.eq(CHECK_LIMIT).all()
        or not np.isfinite(checked.new_prediction).all()
        or not np.allclose(checked.prediction, affected.prediction, rtol=0, atol=1e-6)
        or not np.allclose(checked.alpha, affected.alpha, rtol=0, atol=1e-12)
        or not checked.seed.eq(affected.seed).all()
        or not checked.scaling.eq(affected.scaling).all()
    ):
        raise ValueError("iteration check and original fit disagree")
    # Average the new predictions before scoring. The archival panel stays intact.
    panel = frame.set_index(KEY).copy()
    panel.loc[checked.index, "prediction"] = checked.new_prediction
    result = panel.reset_index()
    models = result.pivot(
        index=["formation", "target", "aggregation"], columns="model", values="prediction"
    )
    mean = (models.LASSO + models.ENET) / 2
    mask = result.model == "Linear"
    idx = pd.MultiIndex.from_frame(result.loc[mask, ["formation", "target", "aggregation"]])
    result.loc[mask, "prediction"] = mean.reindex(idx).to_numpy()
    result["error"] = result.prediction - result.actual
    return result
