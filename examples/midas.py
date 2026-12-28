"""Fit one restricted MIDAS lag curve across all 88 searches for a Monday backcast.

Run python -m claims fetch, then python -m examples.midas. This teaching example
extends the paper. It uses ordinary least squares and leaves the claims lag separate.
"""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression
from sklearn.utils.validation import check_is_fitted

from claims.data import DEFAULT, SCALE, inputs
from claims.design import Formation, designs_at


def _blocks(X):
    """Split off claims. Keep the seven released days for each search term together."""
    if X.columns[0] not in ("AR", "y_lag_1", "y_lag_2"):
        raise ValueError("the first column must be the published claims lag")
    names = [name.removesuffix("_l6") for name in X.columns[1::7]]
    expected = [f"{term}_l{j}" for term in names for j in range(6, -1, -1)]
    if not names or not X.columns.is_unique or list(X.columns[1:]) != expected:
        raise ValueError("expected seven lags per term in order from l6 to l0")
    ar = X.iloc[:, 0].to_numpy(dtype=float)
    daily = X.iloc[:, 1:].to_numpy(dtype=float).reshape(len(X), len(names), 7)
    return ar, daily


class SharedMIDAS(RegressorMixin, BaseEstimator):
    """Estimate a common exponential curve and one slope per term on training rows."""

    def __init__(self, *, grid=None):
        self.grid = grid

    def fit(self, X, y):
        ar, daily = _blocks(X)
        grid = np.linspace(-1, 1, 41) if self.grid is None else np.asarray(self.grid, dtype=float)
        if grid.ndim != 1 or not grid.size or not np.isfinite(grid).all():
            raise ValueError("grid must contain finite values")
        y = np.asarray(y, dtype=float)
        if y.shape != (len(X),):
            raise ValueError("expected one outcome per training week")
        age = np.arange(6, -1, -1)  # mfml puts the oldest day first.
        best = np.inf
        for theta in grid:
            scores = -theta * age
            weights = np.exp(scores - scores.max())
            weights /= weights.sum()
            indices = np.column_stack((ar, daily @ weights))
            line = LinearRegression().fit(indices, y)
            loss = np.sum((y - line.predict(indices)) ** 2)
            if loss < best:
                self.theta_, self.weights_, self.line_ = theta, weights, line
                best = loss
        self.feature_names_in_ = X.columns.to_numpy()
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        check_is_fitted(self, "line_")
        if not np.array_equal(X.columns, self.feature_names_in_):
            raise ValueError("use the same terms and lags as in training")
        ar, daily = _blocks(X)
        return self.line_.predict(np.column_stack((ar, daily @ self.weights_)))


def main():
    searches, claims = inputs(DEFAULT)
    when = "2020-03-21"
    # Compute one rolling seasonal adjustment and apply weights before any scaling.
    frames = designs_at(searches, claims, when, Formation("Mon_backcast"), scaling="none")
    lags, mean = frames["umidas"], frames["mean"]
    baseline = LinearRegression().fit(mean.train, mean.labels)
    restricted = SharedMIDAS().fit(lags.train, lags.labels)

    print(f"Backcast on {lags.origin.date()} for the week ending {when}.")
    print(f"Search window from {lags.gt_start.date()} to {lags.gt_end.date()}.")
    print(f"Estimated theta = {restricted.theta_:.2f}")
    print("Weights from oldest to newest", restricted.weights_.round(4))
    print(f"Equal weights = {baseline.predict(mean.new)[0] * SCALE:,.0f} claims")
    print(f"Shared MIDAS = {restricted.predict(lags.new)[0] * SCALE:,.0f} claims")


if __name__ == "__main__":
    main()
