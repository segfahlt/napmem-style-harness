from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def napmem_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An isolated NAPMEM_HOME for a single test."""
    home = tmp_path / "napmem_home"
    monkeypatch.setenv("NAPMEM_HOME", str(home))
    return home


@pytest.fixture
def fixtures_dir() -> Path:
    return Path(__file__).parent / "fixtures"
