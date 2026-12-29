"""Checks for the full ten-day comparison. All forecasts in this file are synthetic."""

import json

import numpy as np
import pandas as pd
import pytest
from mfml import Target

from claims import comparison, iterations
from claims.audit import AR_PRINTED
from claims.comparison import KEY, compare, read_runs, validate
from claims.data import SCALE, inputs
from claims.design import DAYS, Formation, ar_benchmark
from claims.iterations import CHECK_LIMIT, flagged, revised_panel
from claims.scorecard import ensemble_gains
from examples.all_days import write_results


@pytest.mark.archive
def test_direct_ar_from_published_vintages_for_every_week(archive):
    """Independent OLS in original claims units, without the package's lag builder."""
    _, target = inputs(archive)
    final = target.values.to_numpy() * SCALE
    preliminary = target.first_release.to_numpy() * SCALE
    for lag, day in [(2, "Mon_forecast"), (1, "Thu_nowcast")]:
        predictions = []
        for i in range(519 + lag, len(final)):
            # At any of the ten origins only the newest available label is preliminary.
            rows = np.arange(i - 519, i - lag + 1)
            labels = final[rows].copy()
            labels[-1] = preliminary[i - lag]
            design = np.column_stack((np.ones(len(rows)), final[rows - lag]))
            intercept, slope = np.linalg.lstsq(design, labels, rcond=None)[0]
            predictions.append(intercept + slope * preliminary[i - lag])
        fitted = ar_benchmark(target, Formation(day))
        assert fitted.index.equals(target.values.index[519 + lag :])
        np.testing.assert_allclose(fitted.prediction * SCALE, predictions, rtol=0, atol=1e-6)


@pytest.fixture(scope="module")
def panels():
    weeks = pd.date_range("2005-01-15", "2020-12-26", freq="W-SAT")
    target = Target(pd.Series(2.0, index=weeks))
    frames = []
    for pos, name in enumerate(DAYS):
        day = Formation(name)
        dates = weeks[day.first :]
        origin = dates + day.origin
        for model, daily in [("LASSO", 0.4), ("ENET", 0.6), ("Linear", 0.5)]:
            for aggregation in ("umidas", "mean"):
                error = AR_PRINTED[pos] * (daily if aggregation == "umidas" else daily - 0.1)
                frames.append(
                    pd.DataFrame(
                        {
                            "formation": name,
                            "origin": origin,
                            "target": dates,
                            "gt_end": origin - pd.Timedelta("2D"),
                            "gt_start": origin - pd.Timedelta("8D"),
                            "latest_claims": dates - pd.Timedelta(weeks=day.lag),
                            "claims_lag": day.lag,
                            "n_train": 520 - day.lag,
                            "n_features": 617 if aggregation == "umidas" else 89,
                            "actual": 2 * SCALE,
                            "prediction": 2 * SCALE + error,
                            "benchmark": 2 * SCALE + AR_PRINTED[pos],
                            "error": error,
                            "model": model,
                            "aggregation": aggregation,
                            "scaling": "archive",
                            "seed": 42,
                            "alpha": 0.011,
                            "grid_at_limit": 0,
                            "selected_at_limit": False,
                        }
                    )
                )
    return pd.concat(frames, ignore_index=True), target


@pytest.fixture
def benchmark(monkeypatch):
    def direct(target, day):
        y = target.values.iloc[day.first :]
        return pd.DataFrame(
            {"actual": y, "prediction": y + AR_PRINTED[DAYS.index(day.name)] / SCALE}
        )

    monkeypatch.setattr(comparison, "ar_benchmark", direct)


def test_all_ten_schedules_and_samples(panels, benchmark):
    frame, target = panels
    validate(frame, target)
    assert len(frame) == 3127 * 6
    ratios = compare(frame)
    assert len(ratios) == 90
    for name, sizes in [
        ("all", [312] * 3 + [313] * 7),
        ("before March 21", [271] * 3 + [272] * 7),
        ("excluding six weeks", [306] * 3 + [307] * 7),
    ]:
        section = ratios[(ratios["sample"] == name) & (ratios.model == "Linear")]
        assert section.weeks.tolist() == sizes
        assert section.mean_lower_error.tolist() == sizes
        np.testing.assert_allclose(section.daily_ratio, 0.5)
        np.testing.assert_allclose(section.mean_ratio, 0.4)
    assert ratios.paper_ratio.count() == 30
    assert ratios.matches_at_3dp.count() == 30
    day = ratios[(ratios.formation == "Mon_backcast") & (ratios.model == "LASSO")]
    assert day.paper_ratio.iloc[0] == 0.443
    assert day.daily_minus_paper.iloc[0] == pytest.approx(-0.043)


def test_reject_incomplete_calendar_or_changed_timing(panels, benchmark):
    frame, target = panels
    with pytest.raises(ValueError, match="complete target calendar"):
        validate(frame.iloc[1:], target)
    with pytest.raises(ValueError, match="duplicate"):
        validate(pd.concat([frame, frame.iloc[:1]]), target)
    with pytest.raises(ValueError, match="ten formation"):
        validate(frame[frame.formation != "Sun_backcast"], target)
    bad = frame.copy()
    bad.loc[0, "gt_end"] += pd.Timedelta("1D")
    with pytest.raises(ValueError, match="information set"):
        validate(bad, target)
    bad = frame.copy()
    bad.loc[0, "benchmark"] += 1
    with pytest.raises(ValueError, match="AR forecast"):
        validate(bad, target)
    bad = frame.copy()
    bad.loc[0, ["prediction", "error"]] += 1
    with pytest.raises(ValueError, match="linear ensemble"):
        validate(bad, target)


def test_accept_disjoint_batches_and_reject_mixed_settings(tmp_path, panels):
    frame, _ = panels
    paths = []
    for day in ("Mon_forecast", "Mon_backcast"):
        folder = tmp_path / day
        paths.append(folder)
        folder.mkdir()
        frame[frame.formation == day].to_csv(folder / "forecasts.csv", index=False)
        settings = {
            "days": [day],
            "models": ["LASSO", "ENET"],
            "layouts": ["umidas", "mean"],
            "scaling": "archive",
            "seed": 42,
            "jobs": len(paths),
        }
        config = {"settings": settings, "environment": {"mfml": "0.1.0"}}
        (folder / "settings.json").write_text(json.dumps(config), encoding="utf-8")
    both, info = read_runs(paths)
    assert len(both) == (312 + 313) * 6
    assert info["seed"] == 42
    with pytest.raises(ValueError, match="exactly one"):
        read_runs([*paths, paths[-1]])
    config["settings"]["seed"] = 43
    (paths[-1] / "settings.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="environment, seed"):
        read_runs(paths)


def test_checks_include_nonwinning_capped_penalties_and_recompute_ensemble(panels, monkeypatch):
    frame, _ = panels
    sub = frame[frame.target == "2020-12-26"].copy().reset_index(drop=True)
    sub.loc[0, "grid_at_limit"] = 1
    sub.loc[1, ["grid_at_limit", "selected_at_limit"]] = [2, True]
    affected = flagged(sub)
    assert len(affected) == 2

    def repeat(google, target, day, date, fits):
        return [
            {
                **{name: row[name] for name in KEY},
                "prediction": row.prediction,
                "new_prediction": row.prediction + 100,
                "alpha": row.alpha,
                "new_limit": CHECK_LIMIT,
                "seed": row.seed,
                "scaling": row.scaling,
            }
            for _, row in fits.iterrows()
        ]

    monkeypatch.setattr(iterations, "_repeat", repeat)
    checks = pd.DataFrame(next(iterations.repeat_grids(sub, None, None)))
    original = sub.copy()
    checked = revised_panel(sub, checks)
    pd.testing.assert_frame_equal(original, sub)
    diff = checked.prediction - original.prediction
    np.testing.assert_allclose(diff.iloc[:6], [100, 100, 0, 0, 50, 50])
    assert diff.iloc[6:].eq(0).all()
    with pytest.raises(ValueError, match="cover all"):
        revised_panel(sub, checks.iloc[1:])
    with pytest.raises(ValueError, match="original fit disagree"):
        revised_panel(sub, checks.assign(seed=1234))


def test_exports_are_fresh_and_include_all_periods(panels, tmp_path, monkeypatch, capsys):
    frame, _ = panels
    # Only the full sample has published values. Two matches must sum to 2,
    # even with the missing entries from the other evaluation periods.
    printed = comparison.PUBLISHED.copy()
    printed["LASSO"] = 0.5
    printed.loc[list(DAYS[:2]), "LASSO"] = 0.4
    monkeypatch.setattr(comparison, "PUBLISHED", printed)
    settings = {"seed": 42, "environment": {"mfml": "0.1.0"}, "scaling": "archive"}
    write_results(frame, settings, tmp_path)
    note = (tmp_path / "report.md").read_text(encoding="utf-8")
    console = capsys.readouterr().out
    assert "daily_ratio" in console and "mean_ratio" in console
    assert "paper_ratio" not in console and "matches" not in console
    main, details = note.split("<details>")
    assert "| Lasso | 2/10 |" in details
    assert "| Monday backcast | 0.500 | 0.4000 |" in details
    assert "| Elastic net | 0/10 |" in details
    assert "| Lasso | 10/10 | 10/10 | 10/10 |" in main
    assert "Largest absolute gap" not in main
    assert "| Monday backcast | 313 | 345,001 | 172,500 | 50.0% |" in main
    assert "3,127 forecast origins" in note and "12,508 model fits" in note
    assert "| Monday backcast | 0.4000 | 0.3000 |" in note
    assert (tmp_path / "accuracy.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert "No penalty search reached the iteration cap" in note
    assert (tmp_path / "ten-days.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    table = pd.read_csv(tmp_path / "comparison.csv")
    assert len(table) == 90
    assert table.loc[table.model == "LASSO", "matches_at_3dp"].sum() == 2
    assert pd.read_csv(tmp_path / "iteration_limits.csv").empty
    with pytest.raises(FileExistsError):
        write_results(frame, settings, tmp_path)


def test_daily_gains_keep_the_calendar_and_the_correct_denominator(panels):
    table = compare(panels[0]).sample(frac=1, random_state=17)
    key = table.model.eq("Linear") & table.formation.eq("Thu_nowcast")
    table.loc[key & table["sample"].eq("all"), "daily_ratio"] = 1.15
    table.loc[key & table["sample"].eq("before March 21"), "daily_ratio"] = 0.85
    gains = ensemble_gains(table)
    assert gains.index.tolist() == list(DAYS)
    np.testing.assert_allclose(gains.loc["Thu_nowcast"], [-15, 15, 50])
    np.testing.assert_allclose(gains.loc["Mon_backcast"], [50, 50, 50])


def test_sensitivity_results_leave_the_main_scores_unchanged(panels, tmp_path, capsys):
    frame = panels[0].copy()
    frame.loc[0, "grid_at_limit"] = 1
    frame.loc[0, "selected_at_limit"] = True
    fits = flagged(frame)
    repeat = fits.assign(
        new_limit=CHECK_LIMIT,
        new_alpha=0.013,
        new_prediction=fits.prediction + 120.0,
        difference=120.0,
        new_grid_at_limit=0,
    )
    settings = {"seed": 42, "environment": {"mfml": "0.1.0"}, "scaling": "archive"}
    write_results(frame, settings, tmp_path, repeat, compare_paper=True)
    assert "LASSO matches 0 of 10" in capsys.readouterr().out
    original = pd.read_csv(tmp_path / "comparison.csv")
    updated = pd.read_csv(tmp_path / "higher_limit.csv")
    keys = ["sample", "formation", "model"]
    delta = (updated.set_index(keys).daily_ratio - original.set_index(keys).daily_ratio).abs()
    assert (delta > 1e-10).sum() == 6  # Lasso and Linear on each of the three samples.
    np.testing.assert_allclose(original.loc[original.model == "LASSO", "daily_ratio"], 0.4)
    note = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "120.00 claims" in note and "500,000 iterations" in note
