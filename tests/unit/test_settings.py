"""Tests for persisted chat settings (``~/.napmem/settings.json``) and ``nsh``."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from napmem import settings


@pytest.fixture()
def home(tmp_path: Path) -> Path:
    return tmp_path


def test_defaults_when_no_file(home: Path):
    s = settings.load(home)
    assert s["tui"] is False
    assert s["workspace"] is None
    assert s["resume"] == "ask"
    assert s["activity"] == "auto"
    assert s["color"] is True


def test_activity_and_color_roundtrip(home: Path):
    assert settings.set_value("activity", "off", home) == "off"
    assert settings.load(home)["activity"] == "off"
    settings.set_value("activity", "auto", home)
    assert settings.load(home)["activity"] == "auto"
    path = settings.set_value("activity", "~/logs/act.log", home)
    assert path == str(Path("~/logs/act.log").expanduser())
    assert settings.set_value("color", "off", home) is False
    assert settings.load(home)["color"] is False
    assert settings.set_value("color", "on", home) is True


def test_set_and_reload_each_key(home: Path):
    settings.set_value("tui", "on", home)
    settings.set_value("workspace", "~/proj", home)
    settings.set_value("resume", "auto", home)
    s = settings.load(home)
    assert s["tui"] is True
    assert s["workspace"] == str(Path("~/proj").expanduser())
    assert s["resume"] == "auto"
    if sys.platform != "win32":
        # file is private (POSIX mode bits; Windows access is governed by ACLs)
        assert oct(settings.settings_file(home).stat().st_mode & 0o777) == "0o600"


def test_invalid_values_rejected(home: Path):
    with pytest.raises(ValueError):
        settings.set_value("resume", "sometimes", home)
    with pytest.raises(ValueError):
        settings.set_value("nope", "x", home)


def test_corrupt_file_falls_back_to_defaults(home: Path):
    settings.settings_file(home).write_text("{not json")
    assert settings.load(home)["resume"] == "ask"


def test_handle_command_lists_sets_and_reports_errors(home: Path):
    out: list[str] = []
    settings.handle_command("", home, out.append)
    assert any("tui" in line for line in out)

    out.clear()
    settings.handle_command("resume auto", home, out.append)
    assert settings.load(home)["resume"] == "auto"
    assert any("resume" in line for line in out)

    out.clear()
    settings.handle_command("resume bogus", home, out.append)
    assert settings.load(home)["resume"] == "auto"  # unchanged
    assert any("must be one of" in line for line in out)


def test_nsh_enables_tui_by_default(monkeypatch):
    from napmem.cli import nsh
    import sys

    captured = {}
    # Nothing explicitly saved -> TUI on, even though load()'s default is False.
    monkeypatch.setattr(nsh.settings, "load", lambda *a, **k: {"tui": False})
    monkeypatch.setattr(nsh.settings, "is_set", lambda *a, **k: False)
    monkeypatch.setattr(nsh, "app", lambda: captured.setdefault("argv", list(sys.argv)))
    monkeypatch.setattr(sys, "argv", ["nsh", "--new"])
    nsh.main()
    assert captured["argv"][:2] == ["napmem", "chat"]
    assert "--tui" in captured["argv"]


def test_nsh_respects_saved_tui_off(monkeypatch):
    from napmem.cli import nsh
    import sys

    captured = {}
    monkeypatch.setattr(nsh.settings, "load", lambda *a, **k: {"tui": False})
    monkeypatch.setattr(nsh.settings, "is_set", lambda *a, **k: True)  # explicitly saved
    monkeypatch.setattr(nsh, "app", lambda: captured.setdefault("argv", list(sys.argv)))
    monkeypatch.setattr(sys, "argv", ["nsh"])
    nsh.main()
    assert "--tui" not in captured["argv"]


def test_nsh_respects_explicit_no_tui(monkeypatch):
    from napmem.cli import nsh
    import sys

    captured = {}
    monkeypatch.setattr(nsh.settings, "load", lambda *a, **k: {"tui": True})
    monkeypatch.setattr(nsh.settings, "is_set", lambda *a, **k: True)
    monkeypatch.setattr(nsh, "app", lambda: captured.setdefault("argv", list(sys.argv)))
    monkeypatch.setattr(sys, "argv", ["nsh", "--no-tui"])
    nsh.main()
    assert captured["argv"].count("--tui") == 0
    assert "--no-tui" in captured["argv"]


def test_is_set_distinguishes_unset_from_default(home: Path):
    # Nothing saved yet: not set (even though load() reports the default).
    assert settings.is_set("tui", home) is False
    assert settings.load(home)["tui"] is False
    # Saving any explicit value marks it set.
    settings.set_value("tui", "off", home)
    assert settings.is_set("tui", home) is True
    assert settings.is_set("resume", home) is False
