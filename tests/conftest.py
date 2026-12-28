import os
from pathlib import Path

import pytest

from claims.data import DEFAULT


@pytest.fixture(scope="module")
def archive():
    root = Path(os.environ.get("MFML_ARCHIVE", DEFAULT))
    if not root.is_dir():
        pytest.skip("run python -m claims fetch to include archived data")
    return root
