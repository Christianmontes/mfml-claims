"""Obtain and verify an immutable copy of the authors' public CSV inputs."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import time
import zipfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from mfml import Target

# Public folder distributed with the article. Request a ZIP for checksum verification.
URL = "https://www.dropbox.com/sh/vxmegy58fj1z3q6/AAAccW6ljBi8KIRc0Skoa0EAa?dl=1"
DEFAULT = Path(".cache") / "ForUpload"
MANIFEST = Path(__file__).with_name("sha256.json")
SCALE = 100_000


def verify(root: Path, *, inputs_only=False) -> None:
    """Verify individual files because Dropbox may repack the same contents."""
    for name, digest in json.loads(MANIFEST.read_text(encoding="utf-8")).items():
        if inputs_only and not name.startswith("Data/"):
            continue
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Run 'python -m claims fetch' or set --archive."
            )
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name} differs from the public replication snapshot")


def fetch(root: Path, source: Path | None = None) -> None:
    """Read only allowlisted CSVs, verify them and refuse to replace local data."""
    if root.exists():
        verify(root)
        return
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent, ignore_cleanup_errors=True) as temp:
        dest = Path(temp) / "ForUpload"
        if source is None:
            source = Path(temp) / "download.zip"
            with urlopen(URL, timeout=120) as response, source.open("xb") as out:
                shutil.copyfileobj(response, out)
        if not zipfile.is_zipfile(source):
            raise ValueError(
                "Expected the public ForUpload ZIP. Try 'python -m claims fetch --zip PATH'."
            )
        with zipfile.ZipFile(source) as bundle:
            for name in json.loads(MANIFEST.read_text(encoding="utf-8")):
                entry = bundle.getinfo(name)
                if entry.file_size > 16_000_000 or not name.endswith(".csv"):
                    raise ValueError(f"unexpected archive entry {name}")
                path = dest / name
                path.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(entry) as src, path.open("xb") as out:
                    shutil.copyfileobj(src, out)
        verify(dest)
        # Windows sync clients can briefly hold newly created files open.
        for attempt in range(7):
            if root.exists():
                verify(root)
                return
            try:
                dest.rename(root)
                return
            except PermissionError:
                if attempt == 6:
                    raise
                time.sleep(0.1 * 2**attempt)


def inputs(root: Path) -> tuple[pd.DataFrame, Target]:
    """Read the fixed panel and construct first and revised claims vintages."""
    verify(root, inputs_only=True)

    def read(name):
        return pd.read_csv(root / "Data" / name, index_col=0, parse_dates=True)

    google = read("Google.csv")
    final = read("Claims.csv")["ICNSA"] / SCALE
    first = read("Claims_FirstRelease.csv")["ICNSA"] / SCALE
    if not google.index.equals(pd.date_range("2005-01-01", "2021-01-02", freq="D")):
        raise ValueError("the daily Google calendar is incomplete")
    if google.shape[1] != 88 or not np.isfinite(google.to_numpy()).all():
        raise ValueError("expected 88 complete search series")
    if not final.index.equals(pd.date_range("2005-01-15", "2020-12-26", freq="W-SAT")):
        raise ValueError("the weekly claims calendar is incomplete")
    # Week ending Saturday. First release Thursday (+5 days), revision one week later.
    return google, Target(final, delay="5D", first_release=first, revision_delay="12D")
