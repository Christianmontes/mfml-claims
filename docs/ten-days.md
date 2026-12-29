# Forecasting weekly claims with daily searches

How much can we learn before Thursday’s claims release? For each target week, we estimate claims on six days while the week is in progress (nowcasts) and four more days after it ends (backcasts). The target is the revised number of initial claims for the week ending Saturday.

## How much do daily searches help?

The **daily forecast** averages Lasso and elastic net predictions. Each model uses seven separate days for each of 88 search terms and the latest available claims observation. The **autoregression (AR)** uses only the claims lag. We refit both approaches at each forecast date.

![Reduction in RMSE for the daily ensemble relative to the AR, by forecast day and evaluation period](accuracy.png)

The first two error columns give full-sample root mean squared error (RMSE) in claims. The percentages show how much the daily forecast reduced RMSE relative to that day’s AR. A negative percentage means the AR did better.

| Forecast day | Weeks | AR RMSE | Daily RMSE | Full | Early | Excluding six |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Monday nowcast | 312 | 551,450 | 422,191 | 23.4% | 21.3% | -2.7% |
| Tuesday nowcast | 312 | 551,450 | 379,716 | 31.1% | 21.5% | 23.0% |
| Wednesday nowcast | 312 | 551,450 | 345,136 | 37.4% | 25.5% | 33.8% |
| Thursday nowcast | 313 | 345,001 | 227,804 | 34.0% | 24.1% | 12.8% |
| Friday nowcast | 313 | 345,001 | 199,813 | 42.1% | 22.2% | 15.4% |
| Saturday nowcast | 313 | 345,001 | 181,141 | 47.5% | 22.5% | 8.1% |
| Sunday backcast | 313 | 345,001 | 166,532 | 51.7% | 16.2% | 6.9% |
| Monday backcast | 313 | 345,001 | 150,663 | 56.3% | 16.3% | 11.2% |
| Tuesday backcast | 313 | 345,001 | 155,426 | 54.9% | 15.0% | 8.6% |
| Wednesday backcast | 313 | 345,001 | 171,763 | 50.2% | 12.1% | 7.9% |

**Full** covers January 2015 through December 2020. **Early** ends March 14, 2020 (271 or 272 weeks). **Excluding six** omits the six Saturdays from March 21 through April 25, 2020 (306 or 307 weeks). Both checks change only the weeks used for scoring. Later training windows still contain the surge.

### What changes during the week?

The study allows two calendar days for searches to arrive. Each forecast uses the latest seven available days. Only the Monday backcast covers the exact Sunday–Saturday target week. On Thursday the previous week’s initial claims figure arrives. The claims lag switches from two weeks to one, so the AR benchmark also changes. The first three nowcasts start on January 10, 2015. The other seven series start on January 3.

## Daily lags or a seven-day mean?

The paper gives each day a separate input. As an extension we average the same seven observations within each search term. Including the claims lag, this reduces the number of predictors from 617 to 89. Each layout selects its own penalty. The linear ensemble averages predictions before scoring.

![Lasso and elastic net with daily lags and seven-day means](ten-days.png)

The table counts the forecast days on which the seven-day mean had a lower RMSE than separate daily inputs. We use unrounded errors for this comparison.

| Model | Full | Early | Excluding six |
| --- | ---: | ---: | ---: |
| Lasso | 5/10 | 4/10 | 5/10 |
| Elastic net | 5/10 | 4/10 | 5/10 |
| Linear ensemble | 5/10 | 3/10 | 5/10 |

The next three tables divide each model’s RMSE by the AR RMSE for the same weeks. **Lower ratios are better.** For example, 0.75 means 25% lower RMSE than the AR. Ratios above one favor the AR.

### Lasso

| Forecast day | Full daily | Full mean | Early daily | Early mean | Excluding six daily | Excluding six mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Monday nowcast | 0.7670 | 0.9535 | 0.7954 | 0.7198 | 0.9707 | 1.6761 |
| Tuesday nowcast | 0.6864 | 1.7645 | 0.7983 | 0.7248 | 0.7588 | 1.5111 |
| Wednesday nowcast | 0.6337 | 2.0810 | 0.7533 | 0.6776 | 0.6815 | 1.7776 |
| Thursday nowcast | 0.6779 | 1.0970 | 0.7918 | 0.7729 | 0.8977 | 1.5858 |
| Friday nowcast | 0.5865 | 0.7036 | 0.8085 | 0.8122 | 0.8523 | 0.9824 |
| Saturday nowcast | 0.5305 | 0.5064 | 0.7964 | 0.8639 | 0.9138 | 0.7572 |
| Sunday backcast | 0.4982 | 0.4223 | 0.8452 | 0.8685 | 0.9326 | 0.7543 |
| Monday backcast | 0.4424 | 0.3752 | 0.8422 | 0.8609 | 0.9438 | 0.7580 |
| Tuesday backcast | 0.4418 | 0.3497 | 0.8460 | 0.8613 | 0.9220 | 0.7576 |
| Wednesday backcast | 0.4934 | 0.3984 | 0.8803 | 0.9195 | 0.9297 | 0.7480 |

### Elastic net

| Forecast day | Full daily | Full mean | Early daily | Early mean | Excluding six daily | Excluding six mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Monday nowcast | 0.7672 | 0.9180 | 0.7832 | 0.7013 | 1.1142 | 1.3843 |
| Tuesday nowcast | 0.6923 | 1.8055 | 0.7757 | 0.7177 | 0.8049 | 1.5283 |
| Wednesday nowcast | 0.6219 | 1.8122 | 0.7404 | 0.6745 | 0.6551 | 1.7576 |
| Thursday nowcast | 0.6510 | 1.0561 | 0.7405 | 0.7774 | 0.8586 | 1.5564 |
| Friday nowcast | 0.5747 | 0.6791 | 0.7577 | 0.8182 | 0.8501 | 0.9693 |
| Saturday nowcast | 0.5257 | 0.5004 | 0.7630 | 0.8444 | 0.9403 | 0.7397 |
| Sunday backcast | 0.4719 | 0.4168 | 0.8374 | 0.8604 | 0.9493 | 0.7223 |
| Monday backcast | 0.4334 | 0.3828 | 0.8373 | 0.8567 | 0.8524 | 0.6990 |
| Tuesday backcast | 0.4629 | 0.3654 | 0.8582 | 0.8516 | 0.9210 | 0.7112 |
| Wednesday backcast | 0.5055 | 0.3962 | 0.8815 | 0.9149 | 0.9285 | 0.8080 |

### Linear ensemble

| Forecast day | Full daily | Full mean | Early daily | Early mean | Excluding six daily | Excluding six mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Monday nowcast | 0.7656 | 0.9335 | 0.7873 | 0.7070 | 1.0266 | 1.4924 |
| Tuesday nowcast | 0.6886 | 1.7818 | 0.7847 | 0.7188 | 0.7695 | 1.4864 |
| Wednesday nowcast | 0.6259 | 1.9434 | 0.7448 | 0.6747 | 0.6615 | 1.7566 |
| Thursday nowcast | 0.6603 | 1.0760 | 0.7590 | 0.7743 | 0.8715 | 1.5683 |
| Friday nowcast | 0.5792 | 0.6907 | 0.7784 | 0.8133 | 0.8464 | 0.9734 |
| Saturday nowcast | 0.5250 | 0.5028 | 0.7755 | 0.8493 | 0.9192 | 0.7409 |
| Sunday backcast | 0.4827 | 0.4193 | 0.8378 | 0.8631 | 0.9307 | 0.7370 |
| Monday backcast | 0.4367 | 0.3779 | 0.8372 | 0.8560 | 0.8880 | 0.7243 |
| Tuesday backcast | 0.4505 | 0.3561 | 0.8498 | 0.8553 | 0.9140 | 0.7304 |
| Wednesday backcast | 0.4979 | 0.3963 | 0.8789 | 0.9151 | 0.9214 | 0.7642 |

## Run details

These are new estimates from the public inputs. At 3,127 forecast origins, we made 12,508 model fits using mfml 0.1.0, seed 42 and the `archive` scaling rule. We used no saved predictions in estimation and trained no neural networks.

## Solver sensitivity

At least one candidate reached 50,000 iterations in 143 searches. The selected penalty reached that cap in 63 of them. These counts include both layouts.

We repeated all 143 affected searches at 500,000 iterations with the same seed and tolerance. All selected penalties stayed the same. No candidate reached the higher cap.

The largest change in an individual prediction was 76.17 claims. The largest absolute change in any full-sample ratio was 0.00000079. The main results retain the original limit.

<details>
<summary>Comparison with the paper</summary>

Only the daily layout has a counterpart in Tables 3 and 4 of [Borup, Rapach and Schütte (2023)](https://doi.org/10.1016/j.ijforecast.2022.05.005). The check rounds each full-precision ratio once to three decimals. The generated `comparison.csv` records each printed value, estimate and difference.

| Daily model | Matches | Largest absolute gap |
| --- | ---: | ---: |
| Lasso | 5/10 | 0.00576 |
| Elastic net | 9/10 | 0.00051 |
| Linear ensemble | 8/10 | 0.00330 |

| Forecast day | Lasso paper | Lasso fit | Elastic net paper | Elastic net fit | Ensemble paper | Ensemble fit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Monday nowcast | 0.767 | 0.7670 | 0.767 | 0.7672 | 0.766 | 0.7656 |
| Tuesday nowcast | 0.686 | 0.6864 | 0.692 | 0.6923 | 0.689 | 0.6886 |
| Wednesday nowcast | 0.634 | 0.6337 | 0.622 | 0.6219 | 0.626 | 0.6259 |
| Thursday nowcast | 0.678 | 0.6779 | 0.651 | 0.6510 | 0.660 | 0.6603 |
| Friday nowcast | 0.587 | 0.5865 | 0.575 | 0.5747 | 0.579 | 0.5792 |
| Saturday nowcast | 0.531 | 0.5305 | 0.526 | 0.5257 | 0.526 | 0.5250 |
| Sunday backcast | 0.504 | 0.4982 | 0.472 | 0.4719 | 0.486 | 0.4827 |
| Monday backcast | 0.443 | 0.4424 | 0.433 | 0.4334 | 0.437 | 0.4367 |
| Tuesday backcast | 0.443 | 0.4418 | 0.463 | 0.4629 | 0.451 | 0.4505 |
| Wednesday backcast | 0.494 | 0.4934 | 0.506 | 0.5055 | 0.498 | 0.4979 |

</details>

[Forecasting guide](https://github.com/Christianmontes/mfml-claims/blob/main/docs/guide.md) · [Replication note](https://github.com/Christianmontes/mfml-claims/blob/main/docs/replication.md)
