import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from claims.__main__ import parse_args
from claims.audit import audit, ensembles, summary
from claims.report import forecast_table, write_report
from claims.research import _stringency, research_tables


def test_ensemble_weights_and_no_partial_substitution():
    pred = dict(LASSO=3, ENET=7, NN1=1, NN2=2, NN3=3)
    scores = ensembles(pred)
    assert scores == {"Linear": 5, "ANN": 2, "All": 3.2, "All_by_family": 3.5}
    pred["NN1"] = np.nan
    assert np.isnan(ensembles(pred)["All"])


def test_stringency_retains_the_last_direction_on_flat_weeks():
    si = pd.Series([3, 3, 4, 4, 5, 5, 4, 4, 3, 3, 5])
    assert _stringency(si).tolist() == [0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1]
    with pytest.raises(ValueError, match="complete"):
        _stringency(pd.Series([0, np.nan, 2]))


@pytest.mark.archive
def test_archive_replay_and_refitted_ar(archive, tmp_path):
    report = audit(archive)
    rows = report.loc[report.model == "LASSO"]
    assert rows.n.sum() == 3127
    np.testing.assert_allclose(
        rows.ar_rmse, [551450.415663] * 3 + [345000.631162] * 7, atol=1e-5, rtol=0
    )
    assert report.loc[report.model == "NN2", "n"].sum() == 3127
    assert report.loc[report.model != "All", "matches_at_3dp"].sum() == 54
    assert report.loc[report.model != "All_by_family", "matches_at_3dp"].sum() == 51
    discrepancy = report.loc[(report.model == "NN2") & (report.formation == "Thu_nowcast")].iloc[0]
    assert discrepancy.archive_ratio == pytest.approx(0.687448, abs=1e-6)
    assert discrepancy.paper_ratio == 0.620
    assert (report.archive_ratio < 1).all()
    # These use target vintages available on each day and the fixed six-week interval.
    np.testing.assert_allclose(
        rows.last_release_rmse / rows.ar_rmse, [0.8207] * 3 + [0.7564] * 7, atol=5e-5
    )
    np.testing.assert_allclose(rows.ar_shock_share, [0.9737] * 3 + [0.969] * 7, atol=5e-5)
    np.testing.assert_allclose(rows.ratio_vs_last_release, rows.rmse / rows.last_release_rmse)
    assert rows.ratio_before_shock.lt(1).all()
    assert rows.ratio_outside_shock.between(0, 1).all()
    assert forecast_table(report, individual=True).shape == (10, 7)
    combined = forecast_table(report, individual=False)
    assert combined.columns.tolist() == ["n", "ar_rmse", "Linear", "ANN", "All_by_family", "All"]
    assert combined.loc["Mon_backcast", "All_by_family"] != combined.loc["Mon_backcast", "All"]

    # A short forecast summary is the default. The diagnostics stay available
    # in the saved file and on request at the command line.
    display = summary(report)
    assert "RMSE relative to" in display and "matches" not in display
    assert "54/80 matches" in summary(report, compare_paper=True)
    assert not parse_args(["reproduce"]).compare_paper
    assert parse_args(["reproduce", "--compare-paper"]).compare_paper
    write_report(tmp_path, report, None)
    note = (tmp_path / "report.md").read_text(encoding="utf-8")
    main, details = note.split("<details>")
    assert "150,032 claims" in main and "345,001 claims" in main
    assert "Table 3" in main and "Table 4" in main and "54 of 80" not in main
    assert "54 of 80" in details and "comparison.csv" in details
    exported = pd.read_csv(tmp_path / "comparison.csv")
    pd.testing.assert_frame_equal(report, exported, check_dtype=False)


@pytest.mark.research
def test_author_comparisons(archive):
    workspace = os.environ.get("MFML_RESEARCH")
    if not workspace:
        pytest.skip("set MFML_RESEARCH to the original working archive")
    result = audit(archive, research=Path(workspace))
    assert result.loc[result.model != "All", "matches_at_3dp"].sum() == 79
    extra = research_tables(archive, Path(workspace))
    assert extra.groupby("table").size().to_dict() == {"5": 80, "6": 64}
    assert extra.groupby("table").matches.sum().to_dict() == {"5": 71, "6": 64}
    assert extra.loc[extra.table == "6", "n"].eq(313).all()
