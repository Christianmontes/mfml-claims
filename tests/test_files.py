import hashlib
import json
import zipfile

import pytest

from claims import data as archive
from claims.__main__ import main
from claims.run import new_output


def test_zip_allowlist_and_integrity(tmp_path, monkeypatch):
    manifest = tmp_path / "manifest.json"
    payload = b"date,value\n2020-03-21,10\n"
    manifest.write_text(json.dumps({"Data/test.csv": hashlib.sha256(payload).hexdigest()}))
    monkeypatch.setattr(archive, "MANIFEST", manifest)
    source = tmp_path / "input.zip"
    with zipfile.ZipFile(source, "w") as bundle:
        bundle.writestr("Data/test.csv", payload)
        bundle.writestr("../outside.csv", b"unrelated file")
        bundle.writestr("example.py", b"raise RuntimeError")
    root = tmp_path / "verified"
    archive.fetch(root, source)
    assert (root / "Data" / "test.csv").read_bytes() == payload
    assert not list(tmp_path.rglob("outside.csv"))
    assert not list(tmp_path.rglob("example.py"))
    archive.fetch(root, source)
    (root / "Data" / "test.csv").write_bytes(b"edited")
    with pytest.raises(ValueError, match="differs"):
        archive.fetch(root, source)
    assert (root / "Data" / "test.csv").read_bytes() == b"edited"
    manifest.write_text(json.dumps({"Data/test.csv": "0" * 64}))
    bad = tmp_path / "bad"
    with pytest.raises(ValueError, match="differs"):
        archive.fetch(bad, source)
    assert not bad.exists()


def test_fetch_rejects_an_html_response(tmp_path):
    path = tmp_path / "download.zip"
    path.write_text("<html>sign in</html>")
    with pytest.raises(ValueError, match="ZIP"):
        archive.fetch(tmp_path / "data", path)
    assert not (tmp_path / "data").exists()


def test_preserve_archives_and_existing_outputs(tmp_path):
    study = tmp_path / "study"
    root = tmp_path / "download"
    for protected in [root, study / "Data", study / "Results", study / "Code", study / "ForUpload"]:
        with pytest.raises(ValueError, match="outside"):
            new_output(protected / "scores", root, study)
    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(FileExistsError):
        main(["fit", "--archive", str(root), "--output", str(existing)])
    assert not list(existing.iterdir())


def test_calendar_needs_no_files(capsys):
    main(["calendar", "2020-03-21"])
    result = capsys.readouterr().out
    assert "2020-03-23" in result and "Mon_backcast" in result
