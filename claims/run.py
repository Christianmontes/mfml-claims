"""Write a fresh study run to its own directory, preserving completed forecasts."""

from __future__ import annotations

import json
import platform
import sys
import time
from contextlib import ExitStack
from importlib.metadata import PackageNotFoundError, version
from inspect import signature
from pathlib import Path

import pandas as pd

from .data import DEFAULT
from .design import DAYS
from .fit import forecasts, scores

_SIGNATURE = signature(forecasts)


def environment() -> dict:
    versions = {"python": platform.python_version(), "system": platform.system()}
    for package in (
        "mfml",
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "statsmodels",
        "joblib",
        "matplotlib",
        "tensorflow",
        "keras",
        "xgboost",
        "catboost",
    ):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass
    return versions


def new_output(path: Path, archive: Path, research: Path | None = None) -> Path:
    dest = path.resolve()
    protected = [archive.resolve()]
    if research is not None:
        protected.extend(
            (research / name).resolve() for name in ("Data", "Results", "ForUpload", "Code")
        )
    if any(dest.is_relative_to(folder) for folder in protected):
        raise ValueError("choose a new output directory outside the data and results archives")
    dest.mkdir(parents=True, exist_ok=False)
    return dest


def run(root: Path = DEFAULT, *, output: Path | None = None, **settings) -> pd.DataFrame:
    """Run a batch of estimations and optionally persist results for later review."""
    start = time.monotonic()
    bound = _SIGNATURE.bind(root, **settings)
    bound.apply_defaults()
    config = {k: v for k, v in bound.arguments.items() if k != "root"}
    if config["end"] is None:
        config["end"] = config["start"]
    records = []
    with ExitStack() as stack:
        if output is not None:
            dest = new_output(output, root)
            info = {"environment": environment(), "settings": config}
            (dest / "settings.json").write_text(
                json.dumps(info, indent=2, default=str) + "\n", encoding="utf-8"
            )
            checkpoint = stack.enter_context((dest / "progress.jsonl").open("x", encoding="utf-8"))
        for i, batch in enumerate(forecasts(root, **config), 1):
            records.extend(batch)
            if output is not None:
                # One line per complete origin, even when jobs finish out of order.
                print(json.dumps(batch, default=str, allow_nan=False), file=checkpoint, flush=True)
            if i == 1 or i % 25 == 0:
                print(
                    f"{i} forecast origins completed in {time.monotonic() - start:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )
    frame = pd.DataFrame(records)
    frame["formation"] = pd.Categorical(frame.formation, categories=DAYS, ordered=True)
    frame = frame.sort_values(["formation", "target"], ignore_index=True)
    frame["formation"] = frame.formation.astype(object)
    if output is not None:
        frame.to_csv(dest / "forecasts.csv", index=False, mode="x")
        scores(frame).to_csv(dest / "scores.csv", index=False, mode="x")
    return frame
