"""Command-line entry point for the claims study."""

from __future__ import annotations

import argparse
from pathlib import Path

from .audit import summary
from .data import DEFAULT, fetch
from .design import DAYS, schedule
from .fit import LAYOUTS, MODELS, scores
from .report import reproduce
from .run import run


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Weekly claims and daily Google Trends with mfml")
    commands = parser.add_subparsers(dest="action", required=True)
    get = commands.add_parser("fetch", help="download and verify the 37 public CSV files")
    get.add_argument("--zip", type=Path, help="use a local copy of the public ZIP")
    calendar = commands.add_parser("calendar", help="show the information set for one target week")
    calendar.add_argument("saturday", nargs="?", default="2020-03-21")
    tables = commands.add_parser("reproduce", help="refit the AR and score archived forecasts")
    tables.add_argument(
        "--research", type=Path, help="use the authors' working files for Tables 3–6"
    )
    tables.add_argument(
        "--compare-paper", action="store_true", help="also print the paper match counts"
    )
    tables.add_argument("--figures", action="store_true", help="also save figures 1, 2 and 5")
    fit = commands.add_parser("fit", help="estimate fresh models using the published mfml library")
    fit.add_argument("--start", default="2020-03-21", help="first target Saturday (YYYY-MM-DD)")
    fit.add_argument("--end", help="last target Saturday, defaults to --start")
    when = fit.add_mutually_exclusive_group()
    when.add_argument("--days", nargs="+", choices=DAYS, default=["Mon_backcast"])
    when.add_argument("--all-days", action="store_true", help="all ten formation days")
    fit.add_argument("--models", nargs="+", choices=MODELS, default=["LASSO"])
    fit.add_argument("--layout", choices=(*LAYOUTS, "both"), default="both")
    fit.add_argument("--scaling", choices=("archive", "train"), default="archive")
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--epochs", type=int, help="epochs per network, default 700")
    fit.add_argument("--members", type=int, help="networks per architecture, default 10")
    fit.add_argument("--jobs", type=int, default=1, help="number of parallel forecast origins")
    for action in (get, tables, fit):
        action.add_argument("--archive", type=Path, default=DEFAULT, help="ForUpload directory")
    for action in (tables, fit):
        action.add_argument("--output", type=Path, help="a new output directory")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.action == "calendar":
        print(schedule(args.saturday).to_string())
        return
    root = args.archive.resolve()
    if args.action == "fetch":
        fetch(root, args.zip)
        print(f"Verified the public CSV files in {root}")
        return
    if args.action == "reproduce":
        report, extra = reproduce(
            root, research=args.research, output=args.output, figures=args.figures
        )
        print(summary(report, compare_paper=args.compare_paper))
        if args.compare_paper and extra is not None:
            for key, group in extra.groupby("table", sort=False):
                print(f"Table {key} has {group.matches.sum()}/{len(group)} matches.")
    else:
        frame = run(
            root,
            start=args.start,
            end=args.end or args.start,
            days=list(DAYS) if args.all_days else args.days,
            models=args.models,
            layouts=list(LAYOUTS) if args.layout == "both" else [args.layout],
            seed=args.seed,
            scaling=args.scaling,
            jobs=args.jobs,
            members=args.members,
            epochs=args.epochs,
            output=args.output,
        )
        if frame.target.nunique() == 1:
            fields = [
                "target",
                "formation",
                "origin",
                "gt_end",
                "latest_claims",
                "model",
                "aggregation",
                "n_features",
                "prediction",
                "benchmark",
                "actual",
            ]
            print(frame[fields].to_string(index=False, float_format=lambda x: f"{x:,.1f}"))
        else:
            print(scores(frame).round(6).to_string(index=False))
    if args.output is not None:
        print(f"Saved results in {args.output}")


if __name__ == "__main__":
    main()
