# Nowcasting weekly US unemployment claims with daily searches

**Can daily searches help estimate the number of people filing for unemployment before the weekly release?** This repository uses the [`mfml` Python package](https://pypi.org/project/mfml/) to study that question with 88 Google Trends series. It accompanies [Borup, Rapach and Schütte (2023), *International Journal of Forecasting*](https://doi.org/10.1016/j.ijforecast.2022.05.005).

Start with the [walkthrough notebook](claims.ipynb), [open it in Colab](https://colab.research.google.com/github/Christianmontes/mfml-claims/blob/main/claims.ipynb) or try the [short Python example](examples/quickstart.py). The [replication guide](docs/replication.md) explains the sample, timing and differences from the printed results.

## Try mfml

For your own data, install the library with `python -m pip install mfml`. The [PyPI introduction](https://pypi.org/project/mfml/) explains mixed-frequency regression and walks through quarterly and weekly forecasts using simulated data. The documentation release `0.1.0.post1` has the same forecasting code as the study's pinned version.

For the claims study, use Python 3.10 or later in a virtual environment. From the root of this checkout, run

```sh
python -m pip install -e .
python -m claims fetch
python -m examples.quickstart
```

The first command installs **mfml 0.1.0 from PyPI** along with the study dependencies. The second downloads the authors' public archive and verifies the 37 input and forecast CSVs used here. If you have the ZIP already, use `python -m claims fetch --zip ForUpload.zip`. To use the notebook in a Jupyter editor, install `python -m pip install -e ".[notebook]"` in the same environment.

## What did we know on Monday?

For the week ending Saturday, March 21, 2020, the Monday backcast was made on March 23. With a two-day release delay, searches through March 21 were available. The latest claims estimate covered the week ending March 14. The March 21 outcome was first released on Thursday, March 26.

```sh
python -m claims calendar 2020-03-21
```

Here is a short backtest on the downloaded data. It fits Ridge and standardizes predictors separately at each forecast date. The last twelve weeks illustrate the API. The replication below adds the paper's rolling seasonal adjustment and penalty selection.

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

The first design has **617 predictors** and the second has **89**, including the lagged claims value. Swap the pipeline for another cloneable regressor, or use the [random forest example](examples/custom_model.py) with the study's seasonal adjustment.

## Can the model learn the daily weights?

The paper uses the unrestricted MIDAS layout. Each search day has its own column. An equal-weight mean compresses those columns to one number per term. A restricted MIDAS regression can learn how quickly the weights rise or fall across the seven days.

```sh
python -m examples.midas
```

This [worked extension](docs/replication.md#a-restricted-midas-example) estimates a common weight curve on past weeks, a separate effect for each of the 88 terms and one coefficient on the latest released claims value. It uses the study's search delay and revision rules. The example is independent of the paper's tables.

## Does averaging help?

**It depends on when you forecast.** Over 2015–2020, keeping the seven daily values separate gave both Lasso and elastic net a lower root mean squared error (RMSE) from Monday through Friday of the target week. One seven-day mean per search term did better on Saturday and on all four backcast days. Their equal-weight ensemble followed the same pattern.

![For Lasso and elastic net, daily lags have lower RMSE Monday to Friday. Seven-day means have lower RMSE on Saturday and all four backcast days.](docs/ten-days.png)

This comparison uses `mfml 0.1.0` to fit both designs at 3,127 forecast origins. Averaging is an extension of the paper. The result changes with the evaluation period. For example, on Monday backcasts, daily lags performed better for both models through March 14, 2020.

See [all ten days and three evaluation periods](docs/ten-days.md), [what happened in April 2020](docs/replication.md#when-averaging-hurts) or [run the experiment](#fit-new-models). The daily fits and their ensemble match 22 of 30 printed ratios at three decimals. The [replication guide](docs/replication.md#new-estimates-for-all-ten-days) distinguishes these new estimates from scores calculated using archived forecasts.

## Reproduce the main forecast tables

```sh
python -m claims reproduce --figures --output runs/public
```

Open `runs/public/report.md` for Tables 3 and 4 and the figures. The command also exports the search terms, the information calendar and an unrounded comparison with the paper. It independently refits the autoregression and scores the saved forecasts, so you can run it without training neural networks.

The public download and the original research files contain different linear forecasts. Some scores differ from the printed paper. The [verification note](docs/replication.md#what-matches-the-paper) separates those comparisons from new fits and explains the role of software versions and random seeds.

## Fit new models

Start with one target week. The two specifications use the same search dates and claims releases.

```sh
python -m claims fit --start 2020-03-21 --models LASSO ENET --layout both
```

To compare the two layouts on all ten forecast days, run

```sh
python -m claims fit --start 2015-01-03 --end 2020-12-26 --all-days --models LASSO ENET --layout both --jobs 4 --output runs/linear
python -m examples.all_days runs/linear --output runs/all-days --check-limits --jobs 2
```

The first command estimates 12,508 models and can take several hours. The second checks every forecast date and writes `runs/all-days/report.md`, the chart and unrounded scores. Its optional `--check-limits --jobs 2` repeats penalty searches that hit the iteration limit. See [the full instructions](docs/replication.md#repeat-the-ten-day-comparison) to combine finished runs without fitting any dates twice.

For just the 313 Monday backcasts, use

```sh
python -m claims fit --start 2015-01-03 --end 2020-12-26 --days Mon_backcast --models LASSO ENET --layout both --jobs 4 --output runs/monday
python -m examples.monday_results runs/monday --plot runs/monday/comparison.png
```

Each output directory must be new. A fit records the settings, weekly predictions, RMSE ratios and a journal of completed forecasts. For the paper's daily layout alone use `--layout umidas`.

| Model | Command-line name | Installation |
| --- | --- | --- |
| Lasso and elastic net with BIC | `LASSO`, `ENET` | Included |
| One-, two- and three-layer neural ensembles | `NN1`, `NN2`, `NN3` | `python -m pip install -e ".[neural]"` |
| Random forest | `RF` | Included |
| XGBoost and CatBoost | `XGB`, `CAT` | `python -m pip install -e ".[boosting]"` |

The paper uses the two linear models and three networks. Ridge, trees and weekly means are extensions. See [settings and examples](docs/replication.md#model-settings) before running the expensive neural specifications.

## Citation

Daniel Borup, David E. Rapach and Erik Christian Montes Schütte (2023). [Mixed-frequency machine learning: Nowcasting and backcasting weekly initial claims with daily internet search volume data](https://doi.org/10.1016/j.ijforecast.2022.05.005). *International Journal of Forecasting*, 39(3), 1122–1144.

Please record the `mfml` version, this repository's commit and the data snapshot with your results. The [library](https://pypi.org/project/mfml/) is MIT-licensed. The article, data and historical replication materials retain their own terms.
