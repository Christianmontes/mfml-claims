"""Backtest on the real claims series, then predict an unseen Saturday.

Run python -m claims fetch, then python -m examples.quickstart.
This short example uses the released search panel directly. For the paper's
rolling seasonal adjustment and BIC grid use python -m claims fit.
"""

import pandas as pd
from mfml import MFMLRegressor, Window, rmse, window_dates
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from claims.data import DEFAULT, SCALE, inputs


def main():
    searches, claims = inputs(DEFAULT)
    weeks = claims.values.index
    monday = "2D"  # two days after the target Saturday
    window = Window(7, delay="2D", freq="D")
    print(window_dates(searches.index, weeks[-1:], window=window, origin=monday))
    model = MFMLRegressor(
        make_pipeline(StandardScaler(), Ridge(alpha=10)),
        window=window,
        origin=monday,
        target_lags=(1,),
        train_size=519,
        lag_vintage="fit",
    )
    for layout in ("umidas", "mean"):
        model.set_params(window=Window(7, delay="2D", freq="D", aggregation=layout))
        history = model.backtest(searches, claims, start=weeks[-12])
        error = rmse(history.actual, history.prediction) * SCALE

        # The next target has no entry in the outcome series.
        future = pd.DatetimeIndex([weeks[-1] + pd.Timedelta(weeks=1)])
        as_of = future[0] + pd.Timedelta(monday)
        model.fit(searches, claims, as_of=as_of)
        forecast = model.predict(searches, future).iloc[0] * SCALE
        print(
            f"{layout:6s}  {model.n_features_in_:3d} predictors  "
            f"12-week RMSE {error:,.0f} claims  "
            f"estimate for {future[0].date()} as of {as_of.date()} = {forecast:,.0f}"
        )


if __name__ == "__main__":
    main()
