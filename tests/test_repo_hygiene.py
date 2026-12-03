"""Repository checks that keep lint and version control covering the source tree."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(
    shutil.which("git") is None or not (ROOT / ".git").exists(),
    reason="Needs a git checkout.",
)
def test_source_packages_are_not_gitignored():
    # An unanchored "data/" pattern also matched src/data/, so ruff skipped the
    # loader and new modules there would have been silently left untracked.
    paths = ["src/data/loader.py", "src/data/new_module.py", "data/raw/x.csv"]
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", *paths],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    ignored = set(result.stdout.split())
    assert "data/raw/x.csv" in ignored
    assert not ignored & {"src/data/loader.py", "src/data/new_module.py"}
