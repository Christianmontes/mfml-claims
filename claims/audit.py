"""Rescore the public forecasts, independently refit the AR and compare Tables 3 and 4."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from mfml import cssed, rmse, rmse_ratio

from .data import SCALE, inputs, verify
from .design import DAYS, WINDOW, Formation, ar_benchmark

INDIVIDUAL = ("LASSO", "ENET", "NN1", "NN2", "NN3")
GROUPS = ("Linear", "ANN", "All")
AR_PRINTED = [551_450] * 3 + [345_001] * 7
# Transcribed from the paper to separate comparison targets from estimates.
# Chronological rows follow Table 2. Columns are Tables 3 (models) and 4 (ensembles).
PUBLISHED = pd.DataFrame(
    [
        [0.767, 0.767, 0.752, 0.748, 0.763, 0.766, 0.749, 0.748],
        [0.686, 0.692, 0.708, 0.712, 0.681, 0.689, 0.698, 0.685],
        [0.634, 0.622, 0.728, 0.639, 0.619, 0.626, 0.644, 0.621],
        [0.678, 0.651, 0.769, 0.620, 0.628, 0.660, 0.688, 0.666],
        [0.587, 0.575, 0.694, 0.658, 0.579, 0.579, 0.627, 0.589],
        [0.531, 0.526, 0.573, 0.580, 0.461, 0.526, 0.509, 0.487],
        [0.504, 0.472, 0.487, 0.494, 0.470, 0.486, 0.451, 0.426],
        [0.443, 0.433, 0.428, 0.408, 0.503, 0.437, 0.388, 0.389],
        [0.443, 0.463, 0.390, 0.349, 0.455, 0.451, 0.373, 0.395],
        [0.494, 0.506, 0.423, 0.364, 0.435, 0.498, 0.393, 0.430],
    ],
    index=DAYS,
    columns=INDIVIDUAL + GROUPS,
)


def ensembles(predictions):
    """Combine point predictions before scoring. Include both historical weightings."""
    linear = (predictions["LASSO"] + predictions["ENET"]) / 2
    ann = (predictions["NN1"] + predictions["NN2"] + predictions["NN3"]) / 3
    return {
        "Linear": linear,
        "ANN": ann,
        "All": sum(predictions[m] for m in INDIVIDUAL) / 5,
        "All_by_family": (linear + ann) / 2,
    }


def _panel(directory, filename, index):
    frame = pd.read_csv(directory / f"{filename}.csv", index_col=0, parse_dates=True)
    if not frame.index.equals(index) or set(frame.columns) != set(DAYS):
        raise ValueError(f"unmatched calendar or formation names in {directory / filename}")
    return frame.loc[:, list(DAYS)]


def audit(root: Path, *, research: Path | None = None) -> pd.DataFrame:
    """Audit the public files, or a separately supplied research forecast tree."""
    verify(root, inputs_only=research is not None)
    google, target = inputs(root)
    y = target.values
    if research is not None:
        # The research CSVs include two additional weeks before the public sample.
        original = research / "Data"
        checks = (
            ("Google/Google.csv", google),
            ("UnemploymentClaims/ClaimsNSA.csv", (y * SCALE).to_frame()),
            ("UnemploymentClaims/ClaimsNSA_first.csv", (target.first_release * SCALE).to_frame()),
        )
        for path, aligned in checks:
            data = pd.read_csv(original / path, index_col=0, parse_dates=True)
            pd.testing.assert_frame_equal(
                data.loc[aligned.index], aligned, check_freq=False, atol=1e-8, rtol=0
            )
    predictions = {}
    replicated = {}
    benchmark = pd.DataFrame(index=y.index, columns=DAYS, dtype=float)
    for name in DAYS:
        day = Formation(name)
        # Within each lag the dates, target vintages and direct OLS fit coincide.
        if day.lag not in replicated:
            replicated[day.lag] = ar_benchmark(target, day).prediction
        benchmark[name] = replicated[day.lag]
    reference_errors = benchmark.sub(y, axis=0)
    if research is not None:
        # Meanfore in the research code drops the first raw row and the
        # unknown tail. Its last available observation is preliminary.
        n_mean = WINDOW - 1
        available_mean = y.rolling(n_mean).mean() + (target.first_release - y) / n_mean
        historical_mean = pd.DataFrame(
            {name: available_mean.shift(Formation(name).lag) for name in DAYS}
        ).where(benchmark.notna())
    for model in INDIVIDUAL:
        if research is None:
            directory = root / "Results" / model
        else:
            directory = research / "Results" / "NSA" / "GT" / model
            if model in ("LASSO", "ENET"):
                directory = directory / "BIC"
        prediction = _panel(directory, "Forecast", y.index)
        if not prediction.isna().equals(benchmark.isna()):
            raise ValueError(f"{model} forecast coverage differs from the benchmark")
        predictions[model] = prediction
        expected = {
            "ForecastAR": benchmark,
            "Forecast_error": prediction.sub(y, axis=0),
            "ForecastErrorAR": reference_errors,
        }
        if research is not None:
            mean_errors = historical_mean.sub(y, axis=0)
            expected["Forecast_mean"] = historical_mean
            expected["ForecastError_mean"] = mean_errors
            computed_r2 = 1 - expected["Forecast_error"].pow(2).sum() / mean_errors.pow(2).sum()
            stored_r2 = pd.read_csv(directory / "Results.csv", index_col=0).loc["R2OoS", list(DAYS)]
            np.testing.assert_allclose(computed_r2, stored_r2, atol=1e-10, rtol=0)
        for file, values in expected.items():
            np.testing.assert_allclose(
                _panel(directory, file, y.index),
                values,
                atol=1e-10,
                rtol=0,
                err_msg=f"{model}/{file}",
            )
        stored_ratios = pd.read_csv(directory / "Results.csv", index_col=0).loc["RMSE"]
        stored_cssed = _panel(directory, "CSSED", y.index)
        for day in DAYS:
            score = rmse_ratio(y, prediction[day], benchmark[day])
            np.testing.assert_allclose(score, stored_ratios[day], atol=1e-9, rtol=0)
            path = cssed(y, prediction[day], benchmark[day]).reindex(y.index, fill_value=0)
            np.testing.assert_allclose(path, stored_cssed[day], atol=1e-9, rtol=0)
    predictions.update(ensembles(predictions))
    if research is not None:
        for model, folder in (("Linear", "Linear"), ("ANN", "NN"), ("All_by_family", "All")):
            directory = research / "Results" / "NSA" / "GT" / "Ensemble" / folder
            stored = _panel(directory, "Forecasts", y.index)
            np.testing.assert_allclose(stored, predictions[model], atol=1e-10, rtol=0)
    rows = []
    for i, day in enumerate(DAYS):
        base = benchmark[day]
        ar_rmse = rmse(y, base) * SCALE
        # Descriptive extensions. Keep the original error paths and evaluation sample.
        last_release = target.first_release.shift(Formation(day).lag).where(base.notna())
        last_rmse = rmse(y, last_release) * SCALE
        shock = (y.index >= "2020-03-21") & (y.index <= "2020-04-25")
        before = y.index < "2020-03-21"
        squared = reference_errors[day].pow(2)
        shock_share = squared.loc[shock].sum() / squared.sum()
        for model, pred in predictions.items():
            ratio = rmse_ratio(y, pred[day], base)
            printed = PUBLISHED.loc[day, "All" if model == "All_by_family" else model]
            rows.append(
                {
                    "source": "public" if research is None else "research",
                    "formation": day,
                    "model": model,
                    "n": int(base.count()),
                    "ar_rmse": ar_rmse,
                    "paper_ar_rmse": AR_PRINTED[i],
                    "ar_matches": round(ar_rmse) == AR_PRINTED[i],
                    "rmse": rmse(y, pred[day]) * SCALE,
                    "archive_ratio": ratio,
                    "paper_ratio": printed,
                    "difference": ratio - printed,
                    "matches_at_3dp": round(ratio, 3) == printed,
                    "last_release_rmse": last_rmse,
                    "ratio_vs_last_release": rmse_ratio(y, pred[day], last_release),
                    "ar_shock_share": shock_share,
                    "ratio_before_shock": rmse_ratio(y[before], pred[day][before], base[before]),
                    "ratio_outside_shock": rmse_ratio(y[~shock], pred[day][~shock], base[~shock]),
                }
            )
    return pd.DataFrame(rows)


def summary(report: pd.DataFrame, *, compare_paper: bool = False) -> str:
    """Display archived forecasts by day and optionally check the published ratios."""
    scores = report.pivot(index="formation", columns="model", values="archive_ratio")
    columns = [*INDIVIDUAL, "Linear", "ANN", "All_by_family", "All"]
    lines = [
        f"Weekly claims forecasts from the {report.source.iloc[0]} archive",
        "RMSE relative to the refitted claims-only AR. Values below one favor the model.",
        scores.loc[list(DAYS), columns].round(3).to_string(),
        "Linear averages Lasso and elastic net. ANN averages the three neural forecasts.",
        "All_by_family weights those two averages equally. All weights each model equally.",
    ]
    if compare_paper:
        counts = report.groupby("model", sort=False).matches_at_3dp.sum()
        family_count = counts.drop("All").sum()
        equal_count = counts.drop("All_by_family").sum()
        ar_count = report.drop_duplicates("formation").ar_matches.sum()
        lines.extend(
            [
                "Matches to the printed table at three decimals (out of ten)",
                counts.to_string(),
                f"Tables 3 and 4 combined have {family_count}/80 matches with family weights "
                f"and {equal_count}/80 with equal model weights.",
                f"AR benchmark RMSEs match {ar_count}/10 formation days to whole claims.",
            ]
        )
    return "\n".join(lines)
