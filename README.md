# Nowcasting weekly US unemployment claims with daily searches

**It’s Monday. How many initial unemployment claims were filed last week?** The first official estimate arrives on Thursday. This project uses 88 daily Google Trends series and the [`mfml` Python package](https://pypi.org/project/mfml/) to estimate weekly US claims before that release.

[Open in Colab](https://colab.research.google.com/github/Christianmontes/mfml-claims/blob/main/claims.ipynb) · [Read the notebook](claims.ipynb) · [Download the study data](https://github.com/Christianmontes/mfml-claims/releases/download/claims-data-v1/ForUpload.zip) · [Explore all ten forecast days](docs/ten-days.md) · [Read the paper](https://doi.org/10.1016/j.ijforecast.2022.05.005)

## Make your first backcast

[Download the repository](https://github.com/Christianmontes/mfml-claims/archive/refs/heads/main.zip) or clone it. From the project root, use a Python 3.10+ virtual environment and run

```sh
python -m pip install -e .
python -m claims fetch
python -m claims fit --start 2020-03-21 --models LASSO ENET --layout both
```

The first command installs `mfml==0.1.0` from PyPI and the study dependencies. The second downloads the [versioned GitHub release](https://github.com/Christianmontes/mfml-claims/releases/tag/claims-data-v1) and verifies the ZIP and all 37 required CSVs. The last fits Lasso and elastic net for one week and prints the forecasts, the claims-only benchmark and the revised outcome.

The date in `--start` identifies the **week ending Saturday, March 21, 2020**. We make the backcast on Monday, March 23. With the study’s two-day search delay, we can use searches through Saturday. The latest published claims figure covers the week ending March 14. The first estimate for March 21 arrives on Thursday, March 26.

A *nowcast* estimates claims while the week is in progress. A *backcast* estimates them after the week ends and before publication. Run `python -m claims calendar 2020-03-21` to see which observations are available on each of the ten dates.

## How much do searches help?

We refitted Lasso and elastic net with `mfml` and averaged their predictions. Across **313 Monday backcasts** in 2015–2020, this forecast had a root mean squared error (RMSE) of **150,663 claims**, compared with **345,001** for an autoregression using only past claims. That is a **56.3% reduction**. In the sample ending March 14, 2020, before the surge in claims, the reduction was **16.3%**.

![RMSE reduction for the daily Lasso and elastic net ensemble at six nowcast and four backcast dates. The full-sample gain peaks at 56.3% on the Monday backcast.](docs/accuracy.png)

These estimates use the released data and the study’s timing assumptions. Six weeks in spring 2020 account for about 97% of the benchmark’s squared error. [Explore the results](docs/ten-days.md) with those weeks included or excluded, and see how the results change when each search term enters as a seven-day mean.

## Try mixed-frequency modeling with mfml

Here the predictors are daily and the outcome is weekly. The paper keeps seven separate daily values per term. With the claims lag, that gives **617 predictors**. Setting `aggregation="mean"` uses the same dates and reduces the design to **89 predictors**. Averaging is an extension of the paper.

```python
from mfml import Window

daily = Window(7, delay="2D", freq="D")
averaged = Window(7, delay="2D", freq="D", aggregation="mean")
```

Use `python -m examples.quickstart` to backtest both windows and predict a week beyond the outcome sample. The [Python walkthrough](docs/guide.md#backtest-a-model-in-python) shows how to plug either window into `MFMLRegressor`. To use `mfml` with your own data, install `python -m pip install mfml` and start with the [weekly and quarterly examples on PyPI](https://pypi.org/project/mfml/).

## Explore the project

| Question | Starting point |
| --- | --- |
| How do I change the forecast day and inspect the released data? | [Interactive notebook](claims.ipynb) |
| How do I fit a different estimator? | [Random forest example](examples/custom_model.py) · [Model options](docs/guide.md#choose-an-estimator) |
| Can the model learn the weights on the seven days? | [Restricted MIDAS example](examples/midas.py) |
| How do I fit all ten forecast days? | [Full backtest](docs/guide.md#run-all-ten-forecast-days) |
| How do I explore the published models without retraining neural networks? | [Score the archived forecasts](docs/guide.md#score-the-archived-forecasts) |

The [forecasting guide](docs/guide.md) covers the calendar, revisions, estimators and saved outputs. The [replication note](docs/replication.md) connects the results to the paper’s tables and records the historical settings.

## Citation

Daniel Borup, David E. Rapach and Erik Christian Montes Schütte (2023). [Mixed-frequency machine learning: Nowcasting and backcasting weekly initial claims with daily internet search volume data](https://doi.org/10.1016/j.ijforecast.2022.05.005). *International Journal of Forecasting*, 39(3), 1122–1144.

Please cite the paper and record your `mfml` version, repository commit and data snapshot. The library is MIT-licensed. The article, data and historical replication materials retain their own terms.
