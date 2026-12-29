# Weekly claims at all ten forecast dates

We fitted Lasso and elastic net with both daily lags and weekly means at 3,127 forecast origins. The 12,508 model fits use mfml 0.1.0, seed 42 and the `archive` scaling rule. The linear ensemble averages the two predictions for each week before scoring. All estimates use the public input series. No archived forecast enters estimation.

The forecast dates run from the Monday before the target Saturday through the following Wednesday. Searches arrive with a two-day delay. Thursday's claims release changes the latest available claims lag from two weeks to one. The benchmark changes at the same time. Only the Monday backcast includes the full Sunday-to-Saturday search window for the target week. Other dates use the latest seven released days.

![Lasso and elastic net with daily lags and seven-day means](ten-days.png)

## Comparison with the paper

Each score is model RMSE divided by the RMSE of the direct autoregression for the same target dates. Lower values are better. The reference values come from Tables 3 and 4 of [Borup, Rapach and Schütte (2023)](https://doi.org/10.1016/j.ijforecast.2022.05.005). Only the daily specification has a published counterpart. The matches below use the full-precision ratio rounded once to three decimals.

| Daily model | Matches | Largest absolute gap | Mean better, full sample | Mean better, early sample |
| --- | ---: | ---: | ---: | ---: |
| Lasso | 5/10 | 0.00576 | 5/10 | 4/10 |
| Elastic net | 9/10 | 0.00051 | 5/10 | 4/10 |
| Linear ensemble | 8/10 | 0.00330 | 5/10 | 3/10 |

The last two columns count formation days for which a seven-day mean per search term yields a lower RMSE than separate daily lags. The comparison of input layouts is an extension. Both use the same seven search dates and select penalties separately. Averaging preserves one feature per search term and reduces the total number of predictors from 617 to 89, including the claims lag.

## Results by formation day

**Full** covers January 2015 through December 2020. The first three nowcasts have 312 targets beginning January 10, 2015. The remaining days have 313 beginning January 3. **Early** ends March 14, 2020 (271 or 272 weeks). **Excluding six** removes only the six Saturdays from March 21 to April 25, 2020 (306 or 307 weeks). The latter is a retrospective sensitivity check. These masks change the scoring dates only. Subsequent training windows still include the surge.

### Lasso

| Formation day | Paper | Full daily | Full mean | Early daily | Early mean | Excluding six daily | Excluding six mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Monday nowcast | 0.767 | 0.7670 | 0.9535 | 0.7954 | 0.7198 | 0.9707 | 1.6761 |
| Tuesday nowcast | 0.686 | 0.6864 | 1.7645 | 0.7983 | 0.7248 | 0.7588 | 1.5111 |
| Wednesday nowcast | 0.634 | 0.6337 | 2.0810 | 0.7533 | 0.6776 | 0.6815 | 1.7776 |
| Thursday nowcast | 0.678 | 0.6779 | 1.0970 | 0.7918 | 0.7729 | 0.8977 | 1.5858 |
| Friday nowcast | 0.587 | 0.5865 | 0.7036 | 0.8085 | 0.8122 | 0.8523 | 0.9824 |
| Saturday nowcast | 0.531 | 0.5305 | 0.5064 | 0.7964 | 0.8639 | 0.9138 | 0.7572 |
| Sunday backcast | 0.504 | 0.4982 | 0.4223 | 0.8452 | 0.8685 | 0.9326 | 0.7543 |
| Monday backcast | 0.443 | 0.4424 | 0.3752 | 0.8422 | 0.8609 | 0.9438 | 0.7580 |
| Tuesday backcast | 0.443 | 0.4418 | 0.3497 | 0.8460 | 0.8613 | 0.9220 | 0.7576 |
| Wednesday backcast | 0.494 | 0.4934 | 0.3984 | 0.8803 | 0.9195 | 0.9297 | 0.7480 |

### Elastic net

| Formation day | Paper | Full daily | Full mean | Early daily | Early mean | Excluding six daily | Excluding six mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Monday nowcast | 0.767 | 0.7672 | 0.9180 | 0.7832 | 0.7013 | 1.1142 | 1.3843 |
| Tuesday nowcast | 0.692 | 0.6923 | 1.8055 | 0.7757 | 0.7177 | 0.8049 | 1.5283 |
| Wednesday nowcast | 0.622 | 0.6219 | 1.8122 | 0.7404 | 0.6745 | 0.6551 | 1.7576 |
| Thursday nowcast | 0.651 | 0.6510 | 1.0561 | 0.7405 | 0.7774 | 0.8586 | 1.5564 |
| Friday nowcast | 0.575 | 0.5747 | 0.6791 | 0.7577 | 0.8182 | 0.8501 | 0.9693 |
| Saturday nowcast | 0.526 | 0.5257 | 0.5004 | 0.7630 | 0.8444 | 0.9403 | 0.7397 |
| Sunday backcast | 0.472 | 0.4719 | 0.4168 | 0.8374 | 0.8604 | 0.9493 | 0.7223 |
| Monday backcast | 0.433 | 0.4334 | 0.3828 | 0.8373 | 0.8567 | 0.8524 | 0.6990 |
| Tuesday backcast | 0.463 | 0.4629 | 0.3654 | 0.8582 | 0.8516 | 0.9210 | 0.7112 |
| Wednesday backcast | 0.506 | 0.5055 | 0.3962 | 0.8815 | 0.9149 | 0.9285 | 0.8080 |

### Linear ensemble

| Formation day | Paper | Full daily | Full mean | Early daily | Early mean | Excluding six daily | Excluding six mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Monday nowcast | 0.766 | 0.7656 | 0.9335 | 0.7873 | 0.7070 | 1.0266 | 1.4924 |
| Tuesday nowcast | 0.689 | 0.6886 | 1.7818 | 0.7847 | 0.7188 | 0.7695 | 1.4864 |
| Wednesday nowcast | 0.626 | 0.6259 | 1.9434 | 0.7448 | 0.6747 | 0.6615 | 1.7566 |
| Thursday nowcast | 0.660 | 0.6603 | 1.0760 | 0.7590 | 0.7743 | 0.8715 | 1.5683 |
| Friday nowcast | 0.579 | 0.5792 | 0.6907 | 0.7784 | 0.8133 | 0.8464 | 0.9734 |
| Saturday nowcast | 0.526 | 0.5250 | 0.5028 | 0.7755 | 0.8493 | 0.9192 | 0.7409 |
| Sunday backcast | 0.486 | 0.4827 | 0.4193 | 0.8378 | 0.8631 | 0.9307 | 0.7370 |
| Monday backcast | 0.437 | 0.4367 | 0.3779 | 0.8372 | 0.8560 | 0.8880 | 0.7243 |
| Tuesday backcast | 0.451 | 0.4505 | 0.3561 | 0.8498 | 0.8553 | 0.9140 | 0.7304 |
| Wednesday backcast | 0.498 | 0.4979 | 0.3963 | 0.8789 | 0.9151 | 0.9214 | 0.7642 |

## Solver sensitivity

At least one candidate reached 50,000 iterations in 143 searches. The selected penalty reached that cap in 63 of them. These counts include both layouts.

We repeated all 143 affected searches at 500,000 iterations with the same seed and tolerance. The selected penalty changed in 0 searches. 0 candidates reached the higher cap.

The largest change in an individual prediction was 76.17 claims. The largest absolute change in any full-sample ratio was 0.00000079. The main results retain the original limit.

## Interpretation

The numbers above are fresh fits with explicit solver settings. An audit that scores saved forecasts answers a different question. Penalty grids, software versions, solver settings and random seeds can affect fresh estimates. The available records do not establish the cause of every historical discrepancy. This exercise covers the linear models and their ensemble. It involves no neural network retraining.
