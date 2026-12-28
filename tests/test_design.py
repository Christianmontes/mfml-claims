import numpy as np
import pandas as pd
import pytest
from mfml import MFMLRegressor, Target, Window, make_features
from sklearn.linear_model import LinearRegression

from claims.data import inputs
from claims.design import DAYS, Formation, design_at, schedule


def test_table_two_calendar():
    t = pd.Timestamp("2020-03-21")
    table = schedule(t)
    assert table.index.tolist() == list(DAYS)
    assert table.overlap.tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 6, 5]
    assert table.j.tolist() == list(range(7, -3, -1))
    assert table.lag.tolist() == [2] * 3 + [1] * 7
    assert table.gt_start.tolist() == pd.date_range("2020-03-08", periods=10).tolist()
    assert table.gt_end.tolist() == pd.date_range("2020-03-14", periods=10).tolist()
    assert (table.gt_end + pd.Timedelta("2D") == table.origin).all()
    assert (table.latest_claims + pd.Timedelta("5D") <= table.origin).all()
    assert (table.latest_claims + pd.Timedelta("12D") > table.origin).all()
    with pytest.raises(ValueError, match="Saturday"):
        schedule("2020-03-20")


@pytest.mark.parametrize("name", DAYS)
def test_complete_toy_window_and_vintage_invariance(name):
    day = Formation(name)
    idx = pd.date_range("2005-01-15", periods=540, freq="W-SAT")
    y = pd.Series(np.arange(len(idx), dtype=float), index=idx)
    target = Target(y, "5D", y - 0.25, "12D")
    daily = pd.date_range("2005-01-01", idx[-1] + pd.Timedelta("7D"), freq="D")
    X = pd.DataFrame({"a": np.arange(len(daily), dtype=float), "b": 1.0}, index=daily)
    date = idx[530]
    design = design_at(X, target, date, day, scaling="none", adjust=False)
    lag = day.lag
    assert design.train.shape == (520 - lag, 15)
    assert design.new.index[0] == date
    assert design.new.AR.iloc[0] == design.labels.iloc[-1] == 530 - lag - 0.25
    assert design.train.AR.iloc[-1] == 530 - 2 * lag
    assert design.train.index[-1] == idx[530 - lag]
    direct = MFMLRegressor(
        LinearRegression(),
        window=Window(7, delay="2D", freq="D"),
        origin=day.origin,
        target_lags=(lag,),
        train_size=520 - lag,
        lag_vintage="fit",
    )
    train_X, train_y = direct.training_data(X, target, as_of=design.origin)
    pd.testing.assert_frame_equal(train_X.rename(columns={f"y_lag_{lag}": "AR"}), design.train)
    pd.testing.assert_series_equal(train_y, design.labels)
    expected_end = date + day.origin - pd.Timedelta("2D")
    expected = X.loc[expected_end - pd.Timedelta("6D") : expected_end].a
    np.testing.assert_array_equal(design.new.iloc[0, 1:8], expected)
    X.loc[X.index > expected_end] += 1e5
    future = y.copy()
    future.loc[design.labels.index[-1] :] += 1e5
    alt = design_at(
        X, Target(future, "5D", y - 0.25, "12D"), date, day, scaling="none", adjust=False
    )
    pd.testing.assert_frame_equal(alt.train, design.train)
    pd.testing.assert_series_equal(alt.labels, design.labels)
    pd.testing.assert_frame_equal(alt.new, design.new)
    mean = design_at(X, target, date, day, aggregation="mean", scaling="none", adjust=False)
    assert mean.new.a_mean.iloc[0] == expected.mean()
    train = design_at(X, target, date, day, scaling="train", adjust=False)
    np.testing.assert_allclose(train.train.mean(), 0, atol=1e-12)
    np.testing.assert_allclose(train.train.b_l0, 0)


@pytest.mark.archive
def test_all_833_weeks_match_independent_positional_reshape(archive):
    x, y = inputs(archive)
    idx = y.values.index
    assert len(idx) == 833
    assert x.shape == (5846, 88)
    for offset, name in enumerate(DAYS):
        start = x.index.get_loc(idx[0]) + offset - 7 - 6
        block = x.iloc[start : start + 7 * len(idx)].to_numpy().reshape(len(idx), 7, 88)
        reference = block.transpose(0, 2, 1).reshape(len(idx), 616)
        new = make_features(x, idx, window=Window(7, "2D", freq="D"), origin=Formation(name).origin)
        np.testing.assert_array_equal(new.to_numpy(), reference)


@pytest.mark.archive
def test_seasonal_design_with_archived_inputs(archive):
    pytest.importorskip("statsmodels")
    x, y = inputs(archive)
    design = design_at(x, y, "2020-03-21", Formation("Mon_forecast"))
    assert design.train.shape == (518, 617)
    assert design.gt_end == pd.Timestamp("2020-03-14")
    assert design.labels.iloc[-1] == y.first_release.loc["2020-03-07"]
    assert design.new.columns.tolist()[1:8] == [f"unemployment_l{i}" for i in range(6, -1, -1)]
    assert np.isfinite(design.train.to_numpy()).all()
