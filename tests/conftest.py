from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def napmem_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An isolated NAPMEM_HOME (and HOME/USERPROFILE + OpenHands profiles) for a single test."""
    home = tmp_path / "napmem_home"
    monkeypatch.setenv("NAPMEM_HOME", str(home))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    try:
        from napmem.cli import profiles as _profiles_mod
        from openhands.sdk.llm import LLMProfileStore

        default_profiles = tmp_path / ".openhands" / "profiles"
        monkeypatch.setattr(
            _profiles_mod,
            "_profile_store",
            lambda base_dir=None: LLMProfileStore(base_dir=base_dir or default_profiles),
        )
    except Exception:  # noqa: BLE001
        pass
    return home


@pytest.fixture
def fixtures_dir() -> Path:
    return Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def _dummy_provider_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give every test a dummy provider API key.

    ``napmem chat`` refuses to start a *non-interactive* session with no key
    (it prints platform-aware setup guidance and exits). Tests drive ``chat``
    non-interactively with a faked agent/conversation and never call the real
    API, so a placeholder key keeps them exercising the code path they mean to
    test (slash commands, resume, etc.) rather than the key guard.
    """
    for var in ("DEEPSEEK_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(var, "sk-test-dummy")
