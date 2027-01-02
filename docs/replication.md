# Replication note for weekly initial claims

This note documents how the study uses [`mfml`](https://pypi.org/project/mfml/) and the data from [Borup, Rapach and Schütte (2023)](https://doi.org/10.1016/j.ijforecast.2022.05.005). Start with the [notebook](../claims.ipynb) for one week, the [forecasting guide](guide.md) for commands or the [results](ten-days.md) for all ten forecast days.

| Exercise | Source of predictions | Where to look |
| --- | --- | --- |
| New forecasts | Fit Lasso and elastic net at each date using the public inputs | [Ten-day experiment](#new-estimates-for-all-ten-days) |
| Archived forecasts | Read the saved individual predictions, refit the claims-only benchmark and form ensembles | [Files and figures](#inputs-and-commands) |
| Printed results | Compare each source with the published tables, rounding only at the end | [Reference checks](#what-matches-the-paper) |

## Release calendar and estimation

The weekly series contains 833 Saturdays from January 15, 2005 through December 26, 2020. The Google Trends panel contains 5,846 daily observations per term from January 1, 2005 through January 2, 2021. Estimates are fitted in units of 100,000 claims. Output predictions, errors and absolute RMSEs are converted back to claims.

1. **Set the forecast date.** Offsets run from five days before the target Saturday through four days after it. The public file calls the Monday nowcast `Mon_forecast`. The following Monday is `Mon_backcast`. Run `python -m claims calendar 2020-03-21` to see all ten names.
2. **Apply the delays.** `mfml.Window(7, delay="2D", freq="D")` selects the most recent seven released search days. Two calendar days implement the study's allowance for a reporting delay of up to 36 hours. `mfml.Target` makes the preliminary claims figure available on Thursday (Saturday + 5 days) and replaces it a week later (+ 12 days). The first three nowcasts use the second claims lag. All later forecasts use the first lag.
3. **Re-estimate seasonal adjustment.** At each forecast date, [the design code](../claims/design.py) cuts off the raw panel at the last available search day and refits a weekly STL to each term, using period and seasonal span 7. The trend and residual enter `mfml.make_features`. The descriptive Figure 1 uses a separate full-sample transformation that never enters a forecast.
4. **Build the estimation sample.** The 520-week design leaves 518 or 519 usable rows after the lag and release restrictions. The two-week lag gives 312 forecast targets from January 10, 2015. The one-week lag gives 313 from January 3. Each refit uses the claims revisions available then. The last available claim is still preliminary. Scoring uses revised claims.
5. **Scale and fit.** The default archive convention uses sample standard deviations across the available design, including the current predictor row. The unknown target never enters the fit. Use `--scaling train` for training-only scaling. Separate lags are ordered from oldest to newest. Means use those same seven days after seasonal adjustment. Both layouts keep the claims lag.

The study is a retrospective exercise with release delays. The fixed search panel uses overlap factors estimated from whole blocks. The saved construction took a mean of daily ratios, while the article describes a ratio of overlap means. We keep the supplied panel intact. Reconstructing the exact search vintages seen in real time would require additional historical snapshots.

### How we check the claims-only benchmark

The benchmark regresses weekly claims on a single lag and a constant. For a Monday nowcast, the latest published value covers the week ending two Saturdays before the target. For a Monday backcast, it covers the immediately preceding week. The [calendar tests](../tests/test_comparison.py) build both regressions independently in claims units, replace the most recent available label with its preliminary value and check every prediction against `mfml`. The [ten-day validation](../claims/comparison.py) checks all 3,127 dates, including their search cutoffs, target vintages, sample sizes and ensemble weights.

## New estimates for all ten days

The [ten-day results table](ten-days.md) evaluates Lasso, elastic net and their equal-weight forecast against a claims-only autoregression. We refit both linear models using the public inputs and the released `mfml==0.1.0` package. Each model sees either seven separate daily observations per search term or one mean of the same observations. The daily version corresponds to the paper. The mean is an extension. We score each version against the same direct autoregression on the same weeks.

The exercise spans 3,127 forecast origins from 2015 through 2020. On Monday, Tuesday and Wednesday during the target week, 312 target Saturdays are eligible. On the other seven days, 313 are eligible. We estimate four models at each origin, one for each combination of estimator and layout. The 12,508 fits yield 18,762 predictions after adding the two linear ensembles. Each ensemble is the mean of the two models' predictions for a single layout. No network is trained.

Use the [commands below](#repeat-the-ten-day-comparison) to generate the report. The code checks every release cutoff, recomputes the autoregression, and requires a complete calendar for every model and layout. The early sample ends on March 14, 2020. A separate sensitivity check drops the six weeks of the initial surge from the evaluation only. All later refits retain those observations.

## New Monday backcasts

The [paired example](../examples/monday_results.py) compares daily lags with a seven-day mean using only the verified public inputs. For each of 313 target Saturdays we fitted both models and both layouts from scratch with `mfml 0.1.0`, seed 42, the research grids and archive scaling. All 1,252 fits used the same rolling STL and release rules. Each layout selects its own penalty. None of the candidate fits reached the iteration cap.

Each number below is model RMSE divided by the refitted AR RMSE on the same dates. The evaluation periods reuse the same forecasts. The six weeks in the last row run from March 21 through April 25, 2020.

| Evaluation period | Weeks | Lasso, days | Lasso, mean | Elastic net, days | Elastic net, mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Jan 3, 2015 through Dec 26, 2020 | 313 | 0.4424 | 0.3752 | 0.4334 | 0.3828 |
| Through Mar 14, 2020 | 272 | 0.8422 | 0.8609 | 0.8373 | 0.8567 |
| Excluding the six weeks | 307 | 0.9438 | 0.7580 | 0.8524 | 0.6990 |

Over all 313 weeks, the mean specification had lower absolute error in 171 weeks for Lasso and 181 for elastic net. The linear ensemble averaged the two model forecasts and had ratios of 0.4367 with daily lags and 0.3779 with means. This is a package extension. The paper's tables continue to use unrestricted daily lags.

![Monday backcasts with daily observations and weekly means for the full and early periods](monday.png)

As a separate check, we refitted both linear models at all ten formation dates for a single target week ending March 21, 2020. All 20 selected daily-layout penalties matched the research files. For that week, the absolute forecast differences were at most 62.13 claims.

## When averaging hurts

A weekly mean can be closer in most weeks yet have a larger RMSE. The Lasso mean forecast beat daily lags in absolute error on 189 of 312 Tuesdays. Its full-sample RMSE was still 1.7645 times the autoregression’s, compared with 0.6864 for daily lags. Squaring the errors gives large misses much more weight.

The week ending **April 4, 2020** accounts for 78.7% of the Tuesday mean Lasso’s total squared error and 86.4% of the Wednesday mean Lasso’s. The Tuesday forecast used searches through March 29 and the Wednesday forecast used searches through March 30. Both still used preliminary claims for March 21. The next claims release was April 2. On each date, 85 of the 88 seasonally adjusted search averages exceeded their own maxima in the 518 training weeks. The regressions had to extrapolate well beyond their previous observations.

| Forecast made | Lasso, daily | Lasso, mean | Elastic net, daily | Elastic net, mean | Revised outcome |
| --- | ---: | ---: | ---: | ---: | ---: |
| March 31 | 6.14 | 21.41 | 5.82 | 22.43 | 6.16 |
| April 1 | 7.51 | 25.00 | 6.70 | 22.41 | 6.16 |

All values in this example are millions of claims. These mean forecasts come from the extension. The [article](https://doi.org/10.1016/j.ijforecast.2022.05.005) uses separate days. The extreme misses remain in the full-sample results. Excluding the six surge weeks from scoring preserves the full-sample ordering across forecast days. Ending the evaluation before the surge changes it.

To inspect these forecasts from the public inputs, run the following command.

```sh
python -m claims fit --start 2020-04-04 --days Tue_nowcast Wed_nowcast --models LASSO ENET --layout both
```

The following check compares each seven-day average with its own training history before variable selection.

```python
from claims.data import DEFAULT, inputs
from claims.design import Formation, design_at

searches, claims = inputs(DEFAULT)
for day in ("Tue_nowcast", "Wed_nowcast"):
    design = design_at(searches, claims, "2020-04-04", Formation(day), aggregation="mean")
    history = design.train.drop(columns="AR")
    latest = design.new.loc[:, history.columns].iloc[0]
    print(day, int((latest > history.max()).sum()), "of", history.shape[1])
```

## Model settings

The [model factory](../claims/fit.py) calls `mfml.ElasticNetBIC` with L1 shares of 1 and 0.5. The Lasso grid goes from 0.001 through 0.099 in steps of 0.002. The elastic net grid goes from 0.001 through 0.109 in steps of 0.001. The new fits use randomized coordinate updates, seed 42, tolerance `1e-7` and a cap of 50,000 iterations. Forecast rows record the selected penalty, nonzero count, BIC gap and iteration-limit diagnostics.

`mfml.DenseEnsembleRegressor` implements NN1, NN2 and NN3 with hidden widths (89), (89, 10) and (89, 10, 3). The paper specification averages ten networks of 700 epochs each, with L1 penalty 0.001. No single configuration is known to have generated all archived forecasts. To check installation on one date, use a small run.

```sh
python -m pip install -e ".[neural]"
python -m claims fit --models NN1 NN2 NN3 --members 1 --epochs 1 --layout umidas
```

One epoch checks execution only. Its predictions have no role in the results above. For trees, use

```sh
python -m pip install -e ".[boosting]"
python -m claims fit --models RF XGB CAT --layout both
```

## A restricted MIDAS example

The paper uses unrestricted daily lags. The [worked MIDAS extension](guide.md#a-restricted-midas-example) fits a common lag-weight curve on the training data. Its weights and forecasts are separate from the results reported above.

## Repeat the ten-day comparison

The [backtest instructions](guide.md#run-all-ten-forecast-days) cover the full estimation, combining disjoint runs and checking solver limits. With a complete run already in `runs/linear`, use the following command to display the published ratios beside the new estimates.

```sh
python -m examples.all_days runs/linear --output runs/with-reference --compare-paper
```

Both `examples.all_days` and `claims reproduce` keep the unrounded estimates, paper values, differences and match flags in `comparison.csv`. Their reports include a collapsible comparison. The `--compare-paper` option also prints the reference checks in the terminal. It changes no estimates.

## Inputs and commands

The [reader](../claims/data.py) downloads [ForUpload.zip](https://github.com/Christianmontes/mfml-claims/releases/download/claims-data-v1/ForUpload.zip) from the [study data release](https://github.com/Christianmontes/mfml-claims/releases/tag/claims-data-v1), verifies the ZIP and extracts only the CSVs listed in the [SHA-256 manifest](../claims/sha256.json). It never executes downloaded code. Files stay in `.cache/ForUpload` unless you pass `--archive PATH`. A changed file fails verification. Keep your original archive and choose a new directory for a fresh download.

```sh
python -m pip install -e .
python -m claims fetch
python -m claims reproduce --figures --compare-paper --output runs/public
```

The release contains all 69 original CSVs, seven historical scripts and the readme. It omits generated Python caches.

For an offline run, use `python -m claims fetch --zip ForUpload.zip` or point `--archive` at a verified, unpacked folder. Fitting a new model needs only the three input CSVs. The archive comparison also needs the saved forecasts, errors and diagnostics.

| Output | How it is constructed |
| --- | --- |
| `table1.csv` | All 88 search terms, using the spelling and order of the input columns |
| `table2.csv` | Ten information sets for the week ending March 21, 2020 |
| `table3.csv`, `table4.csv` | Individual and ensemble RMSEs relative to the refitted AR |
| `comparison.csv`, `report.md` | Full comparison and a readable summary |
| `figure1.png` | Two standardized search series and revised claims aligned to their assumed release dates |
| `figure2.png` | Revised claims and named model forecasts for March 7 through April 18, 2020 |
| `figure5.png` | The archived predictor counts from the linear forecast files used for scoring |

The charts are new renderings. The plotting code selects each formation by column name. AR curves coincide when two days have the same released claims history. For Figure 5 the plotting script in the older workspace used ERIC files. Here the plotted counts come from the corresponding forecast archive. The separate variable-importance and ALE analysis is outside this forecast replication. Historical labels and importance calculations could not all be reconciled, so we do not claim to reproduce those panels or Table 7.

### Optional working-archive checks

Authors with the original research folder can run

```sh
python -m claims reproduce --research PATH_TO_RESEARCH --compare-paper --output runs/research
```

This path should contain `Data` and `Results`. The command verifies that the estimation inputs agree with the public data, then uses the working forecasts for Tables 3–4. Table 5 compares each search forecast with the corresponding macro-financial forecast. The stored linear fits use BIC for search predictors and ERIC for macro predictors. Table 6 calls `mfml.conditional_accuracy` for 313 Monday backcasts. The reconstruction uses HC3 covariance, claims in units of 100,000, log(deaths + 1e-10), workplace closures and the direction of weekly stringency. Flat weeks retain the preceding direction, starting at zero. These choices recover the printed statistics. Significance stars are outside the comparison.

## What matches the paper

The public download and the authors' working archive share the same estimation inputs and saved neural forecasts. Their linear forecasts differ. The following counts compare **saved forecasts** with the paper, after independently re-estimating the AR benchmark. Each ratio is rounded once to three decimals. Table 6 is checked at two decimals.

| Published quantity | Public download | Working archive |
| --- | ---: | ---: |
| AR benchmark RMSEs, rounded to whole claims | 10/10 | 10/10 |
| Table 3, five individual models | 38/50 | 49/50 |
| Table 4, three ensembles with equal family weights for the combined forecast | 16/30 | 30/30 |
| Table 5, search versus macro forecasts | Inputs unavailable | 71/80 |
| Table 6, slopes and Wald statistics | Inputs unavailable | 64/64 |

Both archives give 0.687 for the Thursday NN2 nowcast. The paper reports 0.620. The source of that discrepancy is unknown. The linear fitting scripts also used different penalty grids. For **fresh estimates**, software versions, optimizer behavior and random seeds can affect the results. The historical records do not identify every setting or the cause of each difference.

The combined ensemble in the working files gives each model family half the weight. The paper describes an equal average of the five models. We compute both from forecasts before scoring. The output labels these alternatives `All_by_family` and `All`. With equal model weights, 51 of 80 public ratios and 69 of 80 working-archive ratios match across Tables 3 and 4.

The `comparison.csv` file gives the estimate, printed value, signed difference, sample size and match flag. It also reports performance against the last released claims observation and outside the six high-error weeks from March 21 through April 25, 2020. Those weeks account for about 97% of the AR benchmark's squared error. The sensitivity checks use the same forecasts on different evaluation samples.

### Comparing the same 30 ratios

The table below counts the ten daily-lag ratios per model that agree with the article to three decimals. The two archive rows score saved forecasts. The third row estimates the models again, including penalty selection at every origin.

| Source | Lasso | Elastic net | Linear ensemble | Total |
| --- | ---: | ---: | ---: | ---: |
| Public download | 1/10 | 8/10 | 3/10 | 12/30 |
| Authors’ working archive | 10/10 | 10/10 | 10/10 | 30/30 |
| New fits with `mfml 0.1.0` | 5/10 | 9/10 | 8/10 | 22/30 |

The largest gap in the new estimates is the Lasso Sunday backcast at 0.49824 versus 0.504 in Table 3. We compare unrounded estimates with the article after rounding once. For example, the Wednesday elastic net backcast of 0.505492 rounds to 0.505 at three decimals, even though its four-decimal display is 0.5055. The article reports 0.506.

Of 12,508 fits, 143 Lasso searches reached the iteration cap on at least one penalty. These included 14 daily designs and 129 mean designs. Repeating every affected search with a tenfold iteration limit left all selected penalties unchanged. None of the 180 ratios across designs, models, days and evaluation periods changed at four decimals. The [report](ten-days.md#solver-sensitivity) reports the largest changes in claims and in relative RMSE.

## Verification

The numerical checks use Python 3.11 and the [pinned scientific packages](../constraints-py311.txt). To repeat them, run

```sh
python -m pip install -c constraints-py311.txt -e ".[dev]"
python -m claims fetch
python -m pytest -q
```

The tests cover all ten calendars, unavailable revisions, lag order, the direct AR benchmark, archive integrity and model settings. They also check that the MIDAS example recovers a known weight curve, that zero gives the usual means and that solver rechecks preserve the original panel. Tests that require unavailable inputs or optional libraries are marked as skipped. Set `MFML_RESEARCH` to the working archive to include the author checks.

[Study overview](../README.md) · [Forecasting guide](guide.md) · [Ten-day results](ten-days.md)
