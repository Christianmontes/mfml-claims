"""Export forecast accuracy, the release calendar and replication checks."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .audit import INDIVIDUAL, audit
from .data import DEFAULT, inputs
from .design import DAYS, schedule
from .research import research_tables
from .run import environment, new_output


def forecast_table(report: pd.DataFrame, *, individual: bool) -> pd.DataFrame:
    """Keep the chronology of Table 2 even when the source columns run backwards."""
    models = INDIVIDUAL if individual else ("Linear", "ANN", "All_by_family", "All")
    values = report.pivot(index="formation", columns="model", values="archive_ratio")
    ar = report.drop_duplicates("formation").set_index("formation")[["n", "ar_rmse"]]
    return ar.join(values.loc[:, list(models)]).loc[list(DAYS)]


def _markdown(frame):
    headers = ["Day", "Weeks", "AR RMSE", *frame.columns[2:]]
    out = ["| " + " | ".join(headers) + " |", "| --- |" + " ---: |" * (len(headers) - 1)]
    for day, row in frame.iterrows():
        label = "Mon nowcast" if day == "Mon_forecast" else day.replace("_", " ")
        values = [
            label,
            str(int(row.n)),
            f"{row.ar_rmse:,.0f}",
            *(f"{v:.3f}" for v in row.iloc[2:]),
        ]
        out.append("| " + " | ".join(values) + " |")
    return "\n".join(out)


def write_report(dest, report, extra):
    """Write all scores at full precision. Only the Markdown display rounds them."""
    data = report[report.model != "All"]
    source = "public download" if report.source.iloc[0] == "public" else "research archive"
    monday = report.loc[(report.formation == "Mon_backcast") & (report.model == "Linear")].iloc[0]
    text = [
        "# Weekly initial claims",
        f"These forecasts come from the {source}. We refit the claims-only autoregression "
        "(AR) with `mfml` and combine the archived model predictions before scoring. "
        "The [search terms](table1.csv) and [release calendar](table2.csv) describe the inputs.",
        f"On the Monday after the target week, the linear ensemble had a root mean squared "
        f"error (RMSE) of **{monday.rmse:,.0f} claims** over {monday.n} weeks. "
        f"The AR had an RMSE of **{monday.ar_rmse:,.0f} claims**. "
        f"Their ratio was **{monday.archive_ratio:.3f}**.",
        "The AR column reports RMSE in claims. The other columns divide each model’s RMSE "
        "by the AR error on the same weeks. Values below one favor the model. Thursday’s "
        "release changes the latest available claims lag from two weeks to one.",
    ]
    verification = [
        "<details>\n<summary>Comparison with the paper</summary>",
        f"At three decimals, {data.matches_at_3dp.sum()} of {len(data)} forecast ratios match "
        "Tables 3 and 4 when each model family receives half the weight. "
        "The [unrounded comparison](comparison.csv) gives each difference.",
    ]
    for table, heading in [(3, "Individual models"), (4, "Ensembles")]:
        frame = forecast_table(report, individual=table == 3)
        frame.to_csv(dest / f"table{table}.csv", mode="x")
        text.extend([f"## Table {table} · {heading}", _markdown(frame)])
    text.append(
        "`Linear` averages Lasso and elastic net. `ANN` averages the three neural forecasts. "
        "`All_by_family` gives these two averages equal weight. `All` gives each of the five "
        "individual forecasts one fifth of the weight."
    )
    text.append(
        f"The six weeks from March 21 to April 25, 2020 account for {monday.ar_shock_share:.1%} "
        "of the AR’s squared error on Monday backcasts. The linear ensemble’s RMSE ratio "
        f"through March 14 was {monday.ratio_before_shock:.3f}. "
        "The [scores by day](comparison.csv) also include results excluding the six weeks "
        "and a comparison with the latest published claims figure."
    )
    report.to_csv(dest / "comparison.csv", mode="x", index=False)
    if extra is not None:
        for key, group in extra.groupby("table", sort=False):
            group.to_csv(dest / f"table{key}.csv", mode="x", index=False)
            verification.append(
                f"[Table {key}](table{key}.csv) matches {group.matches.sum()} of {len(group)} "
                "entries at the precision shown in the paper."
            )
        text.append(
            "[Table 5](table5.csv) compares search and macro forecasts for each model. "
            "[Table 6](table6.csv) uses Monday backcasts, HC3 covariance, log(deaths + 1e-10) and the "
            "last direction of the weekly stringency index. These are reconstructed settings."
        )
    if (dest / "figure1.png").exists():
        text.extend(
            [
                "## Selected figures",
                "![Weekly releases and two daily search series](figure1.png)",
                "The AR benchmark has two distinct paths. Monday and Tuesday nowcasts use the same second lag. Thursday nowcasts and Monday backcasts use the first lag.",
                "![Four forecasting methods in spring 2020](figure2.png)",
                "![Archived predictor counts by formation](figure5.png)",
            ]
        )
    text.extend([*verification, "</details>"])
    (dest / "report.md").write_text("\n\n".join(text) + "\n", encoding="utf-8")
    (dest / "environment.json").write_text(
        json.dumps(environment(), indent=2) + "\n", encoding="utf-8"
    )


def reproduce(
    root: Path = DEFAULT,
    *,
    research: Path | None = None,
    output: Path | None = None,
    figures: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Tables 1–4 use the public download. Tables 5–6 require the working research files."""
    if figures and output is None:
        raise ValueError("use --output to save figures")
    if output is not None:
        dest = new_output(output, root, research)
    report = audit(root, research=research)
    extra = research_tables(root, research) if research is not None else None
    if output is not None:
        searches, target = inputs(root)
        terms = pd.DataFrame({"term": searches.columns}, index=range(1, len(searches.columns) + 1))
        terms.to_csv(dest / "table1.csv", index_label="number", mode="x")
        schedule("2020-03-21").to_csv(dest / "table2.csv", mode="x")
        if figures:
            from .figures import plot

            plot(dest, searches, target, root, research)
        write_report(dest, report, extra)
    return report, extra
