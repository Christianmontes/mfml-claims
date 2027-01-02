# Forecast weekly claims with mfml

This guide follows one target week from the release calendar to a forecast. Then it shows how to change the estimator, fit a complete backtest and explore the saved forecasts.

[Calendar](#choose-a-forecast-day) · [Python example](#backtest-a-model-in-python) · [Models](#choose-an-estimator) · [Ten days](#run-all-ten-forecast-days) · [Archived forecasts](#score-the-archived-forecasts)

## Get the data

Use a virtual environment with Python 3.10 or later. Open a terminal in the repository root and run

```sh
python -m pip install -e .
python -m claims fetch
```

The first command installs `mfml==0.1.0` from PyPI. The [data loader](../claims/data.py) checks the [GitHub release ZIP](https://github.com/Christianmontes/mfml-claims/releases/download/claims-data-v1/ForUpload.zip) against its pinned SHA-256 digest and checks the 37 input, forecast and diagnostic CSVs against a [manifest](../claims/sha256.json). It stores them in `.cache/ForUpload` and never runs downloaded code. Only three time series files enter a fresh fit. The archive exercise also reads the saved predictions.

- With a local copy of the release or the original study ZIP, run `python -m claims fetch --zip ForUpload.zip`. With an unpacked copy, pass `--archive PATH` to `fetch`, `fit` or `reproduce`.
- For a local [Jupyter notebook](../claims.ipynb), install `python -m pip install -e ".[notebook]"` and select that environment as the kernel. You can also [open it in Colab](https://colab.research.google.com/github/Christianmontes/mfml-claims/blob/main/claims.ipynb).
- For the package versions used in the ten-day run, see the [Python 3.11 constraints](../constraints-py311.txt). To use `mfml` in your own project, see [PyPI](https://pypi.org/project/mfml/).

## Choose a forecast day

```sh
python -m claims calendar 2020-03-21
```

The date argument is always a **target Saturday**. The first six rows are nowcasts made during that week. The last four are backcasts made before the first release. Here are four of the ten rows.

| Day name in the code | Forecast made | Search window | Latest claims week |
| --- | --- | --- | --- |
| `Mon_forecast` | Mon, Mar 16 | Mar 8–14 | Mar 7 |
| `Thu_nowcast` | Thu, Mar 19 | Mar 11–17 | Mar 14 |
| `Mon_backcast` | Mon, Mar 23 | Mar 15–21 | Mar 14 |
| `Wed_backcast` | Wed, Mar 25 | Mar 17–23 | Mar 14 |

On Monday, March 23 the search window covers the whole target week. On Wednesday, March 25 the two newest search dates fall in the next week. The target stays fixed. The following command fits both linear models on both dates.

```sh
python -m claims fit --start 2020-03-21 --days Mon_backcast Wed_backcast --models LASSO ENET --layout both
```

Read `gt_end` as the date of the last usable search and `latest_claims` as the week of the last available claims release. The models use only the claims values available when fitted. `actual` is the later revised outcome used to evaluate the predictions.

## Backtest a model in Python

This short Ridge example uses the released search panel and the last twelve weeks of 2020. A seven-day window combines **daily inputs** with a **weekly target**. The two-day offset after Saturday sets the forecast date. The two-day delay in `Window` determines which searches have arrived by then. These settings are independent.

```python
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mfml import MFMLRegressor, Window, rmse
from claims.data import DEFAULT, SCALE, inputs

searches, claims = inputs(DEFAULT)
model = MFMLRegressor(
    make_pipeline(StandardScaler(), Ridge(alpha=10)),
    window=Window(7, delay="2D", freq="D"),
    origin="2D",  # Monday after the target Saturday
    target_lags=(1,),
    lag_vintage="fit",  # claims history available at the time of each refit
    train_size=519,
)
start = claims.values.index[-12]
result = model.backtest(searches, claims, start=start)
print("RMSE in claims", SCALE * rmse(result.actual, result.prediction))
```

Compare seven daily lags with a single weekly mean for each search term. Only the aggregation changes.

```python
model.set_params(window=Window(7, delay="2D", freq="D", aggregation="mean"))
averaged = model.backtest(searches, claims, start=start)
print("Mean-window RMSE in claims", SCALE * rmse(averaged.actual, averaged.prediction))
```

The first design has **617 predictors** and the second has **89**, including the lagged claims value. Swap the pipeline for another cloneable regressor, or use the [random forest example](../examples/custom_model.py) with the study's seasonal adjustment.

Run `python -m examples.quickstart` for the [complete script](../examples/quickstart.py), including prediction beyond the end of the weekly outcomes. Ridge is a teaching example. The main Lasso and elastic net fits re-estimate seasonal adjustment at every forecast date and select the penalty using BIC.

## Choose an estimator

| Estimator | `--models` values | Installation |
| --- | --- | --- |
| Lasso and elastic net | `LASSO ENET` | Included |
| Neural networks with one to three hidden layers | `NN1 NN2 NN3` | `python -m pip install -e ".[neural]"` |
| Random forest | `RF` | Included |
| XGBoost and CatBoost | `XGB CAT` | `python -m pip install -e ".[boosting]"` |

The paper uses the first two rows with seven daily lags per term (`--layout umidas`). The tree models, Ridge and the seven-day mean (`--layout mean`) are extensions. Pass `--layout both` to evaluate both designs on the same dates. For the linear models, `--scaling train` fits the scaler to training rows only. The default `archive` setting includes the current predictor row as described in the [estimation details](replication.md#release-calendar-and-estimation).

Run `python -m examples.custom_model` to use a random forest. The [script](../examples/custom_model.py) calls `designs_at` to obtain the features, training labels and one prediction row. Replace the forest with a regressor that implements `fit` and `predict`. For a model that needs standardized inputs, use a scikit-learn pipeline with `scaling="none"` in `designs_at`.

## Run a Monday backtest

To try four weeks, use `--start 2020-12-05 --end 2020-12-26` in the first command and omit the second. The plotting script requires all 313 weeks. The full run fits two models with two layouts per week. Use a new directory for each run.

```sh
python -m claims fit --start 2015-01-03 --end 2020-12-26 --days Mon_backcast --models LASSO ENET --layout both --jobs 4 --output runs/monday
python -m examples.monday_results runs/monday --plot runs/monday/comparison.png
```

The output includes dated forecasts, scores, settings and a progress log. The following calculation uses the saved weekly predictions to recover the full-sample daily ensemble result. `Linear` is the average of Lasso and elastic net at each date.

```python
import pandas as pd
from mfml import rmse, rmse_ratio

forecasts = pd.read_csv("runs/monday/forecasts.csv")
daily = forecasts.query(
    "formation == 'Mon_backcast' and model == 'Linear' and aggregation == 'umidas'"
)
ratio = rmse_ratio(daily.actual, daily.prediction, daily.benchmark)
print(f"RMSE across {len(daily)} weeks = {rmse(daily.actual, daily.prediction):,.0f} claims")
print(f"Reduction relative to the AR = {1 - ratio:.1%}")
```

In our run, RMSE was 150,663 claims, a 56.3% reduction. The [Monday results](replication.md#new-monday-backcasts) include two additional evaluation periods. A shorter run will give different numbers.

## Run all ten forecast days

From the repository root, fit both layouts and then score them with the [comparison script](../examples/all_days.py).

```sh
python -m claims fit --start 2015-01-03 --end 2020-12-26 --all-days --models LASSO ENET --layout both --jobs 4 --output runs/linear
python -m examples.all_days runs/linear --output runs/all-days --check-limits --jobs 2
```

Each output folder must be new. Fitting takes hours on a typical workstation. Choose `--jobs` to suit the computer. Every completed origin is recorded in `progress.jsonl`. The [report](ten-days.md) uses each run’s `forecasts.csv` and `settings.json`. To combine completed runs covering disjoint days, use `python -m examples.all_days runs/monday runs/other-nine --output runs/combined`. All runs must have the same seed, scaling rule and software environment.

The optional `--check-limits` repeats every penalty grid where at least one candidate reached the 50,000-iteration cap, including grids whose winning candidate stopped sooner. It allows up to 500,000 iterations, with the original seed, tolerance and penalty grid. Omit both `--check-limits` and its `--jobs 2` to score just the original fits. The primary estimates stay unchanged either way.

| Report file | Contents |
| --- | --- |
| `report.md`, `accuracy.png`, `ten-days.png` | Forecast errors, timing, sensitivity checks and charts of the daily forecast and averaging experiment |
| `comparison.csv` | Unrounded RMSEs in claims, ratios, paper values, differences and sample sizes for all three evaluation periods |
| `settings.json` | Versions, seed and scaling rule shared by the estimation runs |
| `iteration_limits.csv` | Original fits where at least one candidate reached its limit |
| `rechecks.csv`, `higher_limit.csv` | Repeated fits and separately recomputed scores, including new ensemble predictions, when the optional check finds affected grids |

Model fitting reads no archived predictions or selected penalties. For a different experiment, use `--layout umidas` with `claims fit` for the paper layout alone. A run with all three networks computes their average. With all five paper models it also computes both combined ensembles. The ten-day comparison requires just the two linear models and both layouts.

## Score the archived forecasts

To explore the individual models and ensembles without training networks, run

```sh
python -m claims reproduce --figures --output runs/public
```

Open `runs/public/report.md`. This command re-estimates the autoregressive benchmark, reads the archived forecasts and forms the ensembles before scoring. The `AR RMSE` column is in claims. The other columns are ratios, so 0.75 means 25% less root mean squared error than the AR.

The report includes the 88 search terms, calendar, individual and ensemble accuracy tables and three figures. The [replication note](replication.md#inputs-and-commands) describes each file and the optional paper comparisons.

## A restricted MIDAS example

The paper keeps seven separate daily values per term. A simple mean gives every day the same weight. A restricted mixed data sampling (MIDAS) regression offers a third option. It estimates the shape of the lag weights from the training weeks. Run this [example](../examples/midas.py) on the public data with

```sh
python -m examples.midas
```

The example fits one Monday backcast for the week ending March 21, 2020. It uses the study's two-day delay, claims vintages and rolling seasonal adjustment. The regression has an intercept, a separate coefficient on the latest released claims value and one slope per search term. Each of the 88 terms has its own effect, but all terms share the same seven weights. With $j=0$ for the newest available day, the weights are

$$
w_j(\theta) = \frac{\exp(-\theta j)}{\sum_{k=0}^6\exp(-\theta k)}.
$$

A positive value of $\theta$ favors recent days. A negative value favors earlier days. Zero gives exactly the equal-weight design. We evaluate 41 values from −1 to 1, fit the slopes by least squares at each value and keep the fit with the smallest training error. The withheld week's outcome plays no part in this choice. We apply the weights to the adjusted levels before scaling so that differences in the daily standard deviations do not change the intended weights.

For this example the selected $\theta$ was −0.15, giving the earliest day a weight of 0.214 and the latest day a weight of 0.087. One backcast cannot establish which method forecasts better. The shared curve is a teaching extension, defined in this repository. It contributes no forecasts to the ten-day comparison.

[Project overview](../README.md) · [Ten-day results](ten-days.md) · [Estimation details](replication.md#model-settings) · [Run the tests](replication.md#verification)
