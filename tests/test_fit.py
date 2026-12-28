import json

import numpy as np
import pandas as pd
import pytest
from mfml import DenseEnsembleRegressor, ElasticNetBIC, Target

from claims import fit, run
from claims.fit import estimator, forecasts, scores
from examples.monday_results import compare, plot


def test_specifications_and_seeds():
    for name, mix, size in (("LASSO", 1.0, 50), ("ENET", 0.5, 109)):
        fit_model = estimator(name, seed=7)
        assert isinstance(fit_model, ElasticNetBIC)
        assert fit_model.l1_ratio == mix and len(fit_model.alphas) == size
        assert fit_model.selection == "random" and fit_model.random_state == 7
        assert fit_model.max_iter == 50_000 and fit_model.tol == 1e-7
    for i, widths in enumerate(((89,), (89, 10), (89, 10, 3)), start=1):
        network = estimator(f"NN{i}")
        assert isinstance(network, DenseEnsembleRegressor)
        assert network.hidden_layer_sizes == widths
        assert (network.members, network.epochs, network.reduction) == (10, 700, "mean")
    assert estimator("NN2", epochs=1, members=2).epochs == 1
    assert estimator("NN2", epochs=1, members=2).members == 2
    assert estimator("RF", seed=9).random_state == 9


@pytest.mark.parametrize(
    "options",
    [
        dict(jobs=0),
        dict(scaling="none"),
        dict(days=[]),
        dict(models=["NN4"]),
        dict(layouts=["mean", "mean"]),
        dict(epochs=5),
        dict(models=["NN2"], members=0),
        dict(seed=-1),
    ],
)
def test_reject_ignored_or_invalid_options(options):
    with pytest.raises(ValueError):
        next(forecasts(**options))


def toy():
    rng = np.random.default_rng(42)
    dates = pd.date_range("2005-01-01", periods=3900, freq="D")
    idx = pd.date_range("2005-01-15", periods=540, freq="W-SAT")
    x = pd.DataFrame({"a": rng.normal(size=len(dates))}, index=dates)
    y = pd.Series(4 + x.a.rolling(7).mean().loc[idx] * 0.4, index=idx)
    return x, Target(y, delay="5D", first_release=y - 0.05, revision_delay="12D")


def test_fresh_fit_without_saved_forecasts(tmp_path, monkeypatch):
    x, y = toy()
    monkeypatch.setattr(fit, "inputs", lambda root: (x, y))
    dates = y.values.index[-2:]
    dest = tmp_path / "new"
    data = run.run(
        tmp_path / "archive",
        output=dest,
        start=dates[0],
        end=dates[1],
        models=["LASSO", "ENET"],
        seed=27,
    )
    assert len(data) == 12
    assert set(data.model) == {"LASSO", "ENET", "Linear"}
    assert set(data.n_features) == {2, 8}
    assert data.n_train.eq(519).all()
    assert (data.origin == data.gt_end + pd.Timedelta("2D")).all()
    assert (data.target == data.latest_claims + pd.Timedelta("7D")).all()
    np.testing.assert_allclose(data.error, data.prediction - data.actual, atol=1e-8)
    pred = data.pivot(index=["target", "aggregation"], columns="model", values="prediction")
    np.testing.assert_allclose(pred.Linear, (pred.LASSO + pred.ENET) / 2)
    assert len(scores(data)) == 6
    assert len(pd.read_csv(dest / "forecasts.csv")) == 12
    settings = json.loads((dest / "settings.json").read_text())
    assert settings["settings"]["seed"] == 27 and settings["environment"]["mfml"] == "0.1.0"
    assert len((dest / "progress.jsonl").read_text().splitlines()) == 2
    with pytest.raises(ValueError, match="one prediction"):
        scores(pd.concat([data, data.iloc[:1]]))
    with pytest.raises(ValueError, match="same target dates"):
        scores(data.iloc[1:])
    changed = data.copy()
    changed.loc[0, "actual"] += 1
    with pytest.raises(ValueError, match="actual differs"):
        scores(changed)


def test_interrupted_run_keeps_completed_batches(tmp_path, monkeypatch):
    def interrupt(*args, **kwargs):
        yield [{"target": "2020-03-21", "prediction": 150_000}]
        raise KeyboardInterrupt

    monkeypatch.setattr(run, "forecasts", interrupt)
    path = tmp_path / "results"
    with pytest.raises(KeyboardInterrupt):
        run.run(output=path)
    assert json.loads((path / "progress.jsonl").read_text())[0]["prediction"] == 150_000
    assert not (path / "forecasts.csv").exists()


def test_paired_evaluation_uses_the_same_313_target_weeks(tmp_path):
    weeks = pd.date_range("2015-01-03", "2020-12-26", freq="W-SAT")
    frame = pd.DataFrame(
        {
            "target": weeks,
            "formation": "Mon_backcast",
            "model": "LASSO",
            "actual": 10,
            "prediction": 8,
            "aggregation": "umidas",
            "benchmark": 6,
        }
    )
    paired = pd.concat([frame, frame.assign(aggregation="mean", prediction=9)], ignore_index=True)
    result = compare(paired)
    assert result.weeks.tolist() == [313, 272, 307]
    assert result.mean_lower_error.tolist() == result.weeks.tolist()
    assert result.daily_ratio.eq(0.5).all() and result.mean_ratio.eq(0.25).all()
    with pytest.raises(ValueError, match="same target dates"):
        compare(paired.iloc[1:])
    with pytest.raises(ValueError, match="both layouts"):
        compare(frame)
    with pytest.raises(ValueError, match="both layouts for every model"):
        compare(pd.concat([paired, frame.assign(model="ENET")]))

    chart = tmp_path / "monday.png"
    with pytest.raises(ValueError, match="both LASSO and ENET"):
        plot(result, chart)
    both = pd.concat([result, result.assign(model="ENET")], ignore_index=True)
    plot(both, chart)
    assert chart.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    with pytest.raises(FileExistsError):
        plot(both, chart)


@pytest.mark.archive
def test_fresh_real_monday(archive):
    batch = next(forecasts(archive, start="2020-03-21"))
    assert [r["n_features"] for r in batch] == [617, 89]
    np.testing.assert_allclose([r["alpha"] for r in batch], [0.019, 0.015])
    np.testing.assert_allclose([r["prediction"] for r in batch], [939594, 1043633], atol=10)
    assert batch[0]["benchmark"] == pytest.approx(batch[1]["benchmark"])
    assert batch[0]["actual"] == pytest.approx(2_914_107)


@pytest.mark.optional
@pytest.mark.parametrize(
    "name,library", [("XGB", "xgboost"), ("CAT", "catboost"), ("NN1", "tensorflow")]
)
def test_optional_regressors(name, library):
    pytest.importorskip(library)
    x, y = toy()
    options = dict(epochs=1, members=1) if name == "NN1" else {}
    model = estimator(name, **options)
    data = x.iloc[:50]
    model.fit(data, y.values.iloc[:50].to_numpy())
    assert np.isfinite(model.predict(data[:2])).all()
