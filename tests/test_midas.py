"""The custom restricted MIDAS example is separate from the paper estimates."""

import numpy as np
import pandas as pd
import pytest
from mfml import MFMLRegressor, Target, Window, make_features
from sklearn.linear_model import LinearRegression

from examples.midas import SharedMIDAS


def test_recover_shared_shape_and_keep_claims_lag_separate():
    rng = np.random.default_rng(42)
    dates = pd.date_range("2020-01-05", periods=7 * 90, freq="D")
    x = pd.DataFrame(rng.normal(size=(len(dates), 2)), index=dates, columns=["a", "b"])
    # The two terms have opposite slopes and share an exponentially rising lag profile.
    weights = 2.0 ** np.arange(7)
    weights /= weights.sum()
    indices = x.to_numpy().reshape(-1, 7, 2).transpose(0, 2, 1) @ weights
    y = np.zeros(90)
    for i in range(1, len(y)):
        y[i] = 2 + 0.4 * y[i - 1] + indices[i] @ [3.0, -0.5]
    weeks = dates[6::7]
    outcome = Target(pd.Series(y, index=weeks), delay="5D")
    curve = SharedMIDAS(grid=(-np.log(2), 0.0, np.log(2)))
    model = MFMLRegressor(
        curve, window=Window(7, delay="2D", freq="D"), origin="2D", target_lags=(1,), train_size=52
    )
    forecasts = model.backtest(x, outcome, start=weeks[-4])
    np.testing.assert_allclose(forecasts.prediction, y[-4:], rtol=0, atol=1e-10)
    model.fit(x, outcome, as_of=weeks[-1] + pd.Timedelta("2D"))
    np.testing.assert_allclose(model.estimator_.weights_, weights)
    np.testing.assert_allclose(model.estimator_.line_.coef_, [0.4, 3.0, -0.5])


def test_zero_theta_matches_mfml_means_and_rejects_mixed_term_order():
    rng = np.random.default_rng(2)
    dates = pd.date_range("2021-01-03", periods=7 * 32, freq="D")
    x = pd.DataFrame(rng.normal(size=(len(dates), 3)), index=dates, columns=["a", "b", "c"])
    weeks = dates[6::7]
    lags = make_features(x, weeks, window=Window(7, freq="D"))
    means = make_features(x, weeks, window=Window(7, freq="D", aggregation="mean"))
    ar = rng.normal(size=len(weeks))
    for panel in [lags, means]:
        panel.insert(0, "AR", ar)
    y = rng.normal(size=30)
    curve = SharedMIDAS(grid=(0,)).fit(lags.iloc[:30], y)
    line = LinearRegression().fit(means.iloc[:30], y)
    np.testing.assert_allclose(curve.predict(lags.iloc[30:]), line.predict(means.iloc[30:]))
    with pytest.raises(ValueError, match="order"):
        SharedMIDAS().fit(lags.drop(columns="a_l0"), y)
    with pytest.raises(ValueError, match="same terms"):
        curve.predict(lags.rename(columns={"a_l0": "another_l0"}))
    with pytest.raises(ValueError, match="claims lag"):
        SharedMIDAS().fit(lags.drop(columns="AR"), y)
    with pytest.raises(ValueError, match="grid"):
        SharedMIDAS(grid=()).fit(lags.iloc[:30], y)
