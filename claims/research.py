"""Main Tables 5 and 6 require the authors' macro and instrument files."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from mfml import conditional_accuracy, rmse_ratio

from .audit import GROUPS, INDIVIDUAL, _panel
from .data import SCALE, inputs
from .design import DAYS, Formation

# Comparison targets only. Table 5 rows follow DAYS, columns follow MODELS.
# Table 6 lists each model's Wald statistic and slope for four conditions.
TABLES = json.loads(Path(__file__).with_name("reference.json").read_text(encoding="utf-8"))
MODELS = INDIVIDUAL + GROUPS


def research_panels(root, index, ic):
    result = {}
    for model in MODELS:
        if model in GROUPS:
            path = root / "Ensemble" / ("NN" if model == "ANN" else model)
            result[model] = _panel(path, "Forecasts", index)
        else:
            directory = root / model
            if model in ("LASSO", "ENET"):
                directory = directory / ic
            result[model] = _panel(directory, "Forecast", index)
    return result


def _stringency(index: pd.Series) -> pd.Series:
    """Inferred Table 6 rule. Start at zero and carry the last direction across ties."""
    if not np.isfinite(index).all():
        raise ValueError("the weekly stringency index must be complete")
    change = index.diff()
    return change.gt(0).astype(float).where(change.ne(0)).ffill().fillna(0.0)


def _conditions(research, y, predictions):
    root = research / "Data" / "Instruments" / "New"
    q = pd.read_csv(root / "Instruments.csv", index_col=0, parse_dates=True)
    index = y.index[Formation("Mon_backcast").first :]
    if not q.index.equals(index) or not np.isfinite(q[["Deaths", "SI", "WI"]].to_numpy()).all():
        raise ValueError("unmatched or incomplete weekly conditions")
    # HC3, the exact log offset and the handling of an unchanged SI are inferred.
    conditions = {
        "UI": y.loc[index],
        "log deaths": np.log(q.Deaths + 1e-10),
        "stringency": _stringency(q.SI),
        "workplace": q.WI,
    }

    def read(name):
        frame = pd.read_csv(root / f"{name}.csv", index_col=0, parse_dates=True)
        return frame.loc[index, "Mon_backcast"] / SCALE

    benchmark = read("AR")
    archived = _panel(research / "Results" / "NSA" / "GT" / "LASSO" / "BIC", "ForecastAR", y.index)
    np.testing.assert_allclose(benchmark, archived.loc[index, "Mon_backcast"], atol=1e-10, rtol=0)
    for j, (model, file) in enumerate(
        zip(
            MODELS,
            ("Lasso", "ENET", "NN1", "NN2", "NN3", "linear_Ens", "NL_ens", "All_ens"),
            strict=True,
        )
    ):
        forecast = read(file)
        np.testing.assert_allclose(
            forecast, predictions[model].loc[index, "Mon_backcast"], atol=1e-10, rtol=0
        )
        if not np.isfinite(forecast).all() or not np.isfinite(benchmark).all():
            raise ValueError("incomplete Monday forecasts")
        for k, (name, series) in enumerate(conditions.items()):
            result = conditional_accuracy(
                y.loc[index], forecast, benchmark, series, covariance="HC3"
            )
            for h, stat in enumerate(("wald", "slope")):
                yield {
                    "table": "6",
                    "formation": "Mon_backcast",
                    "model": model,
                    "statistic": f"{name} {stat}",
                    "n": result.n,
                    "archive": getattr(result, stat),
                    "paper": TABLES["6"][j][2 * k + h],
                    "status": "inferred specification",
                }


def research_tables(root: Path, research: Path) -> pd.DataFrame:
    """Compare like-named GT and macro forecasts and run the Monday loss regressions."""
    _, target = inputs(root)
    y = target.values
    result = research / "Results" / "NSA"
    gt = research_panels(result / "GT", y.index, "BIC")
    macro = research_panels(result / "MacroFinOnly", y.index, "ERIC")
    rows = []
    for i, day in enumerate(DAYS):
        dates = y.index[Formation(day).first :]
        for j, model in enumerate(MODELS):
            prediction, reference = gt[model][day], macro[model][day]
            if any(not series.dropna().index.equals(dates) for series in (prediction, reference)):
                raise ValueError(f"incomplete coverage for {model} on {day}")
            rows.append(
                dict(
                    table="5",
                    formation=day,
                    model=model,
                    statistic="RMSE ratio",
                    n=len(dates),
                    archive=rmse_ratio(y, prediction, reference),
                    paper=TABLES["5"][i][j],
                    status="archived GT and macro forecasts",
                )
            )
    rows.extend(_conditions(research, y, gt))
    report = pd.DataFrame(rows)
    report["difference"] = report.archive - report.paper
    report["matches"] = [
        round(r.archive, 2 if r.table == "6" else 3) == r.paper for r in report.itertuples()
    ]
    return report
