"""Use any sklearn regressor on the study's origin-specific seasonally adjusted data."""

from sklearn.ensemble import RandomForestRegressor

from claims.data import DEFAULT, SCALE, inputs
from claims.design import Formation, designs_at


def main():
    searches, claims = inputs(DEFAULT)
    when = "2020-03-21"
    # A forest needs no standardization. Use an sklearn pipeline for other models.
    frames = designs_at(searches, claims, when, Formation("Mon_backcast"), scaling="none")
    for layout, data in frames.items():
        model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1)
        model.fit(data.train, data.labels)
        forecast = model.predict(data.new)[0] * SCALE
        print(
            f"{layout} at {data.origin.date()} uses searches through {data.gt_end.date()} "
            f"and claims through {data.labels.index[-1].date()}. Forecast = {forecast:,.0f}."
        )
    print(f"Revised outcome = {claims.values.loc[when] * SCALE:,.0f} claims.")


if __name__ == "__main__":
    main()
