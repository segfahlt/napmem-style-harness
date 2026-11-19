"""Tests for napmem.versions -- version reporting + PyPI update check (no network)."""

from __future__ import annotations

import pytest

from napmem import versions


def test_installed_sdk_versions_shape():
    got = versions.installed_sdk_versions()
    assert set(got) == {"openhands-sdk", "openhands-tools"}
    # values are a version string or None -- never raises
    for v in got.values():
        assert v is None or isinstance(v, str)


def test_is_newer():
    assert versions.is_newer("1.62.0", "1.41.0") is True
    assert versions.is_newer("1.41.0", "1.41.0") is False
    assert versions.is_newer("1.41.0", "1.62.0") is False
    assert versions.is_newer("1.9.0", "1.10.0") is False   # numeric, not lexicographic
    assert versions.is_newer("1.10.0", "1.9.0") is True
    assert versions.is_newer("", "1.0") is False
    assert versions.is_newer("1.0", "") is False


def test_version_tuple_fallback_orders_numerically():
    assert versions._version_tuple("1.10.0") > versions._version_tuple("1.9.0")
    assert versions._version_tuple("1.41.0rc1") == versions._version_tuple("1.41.0")


def test_latest_on_pypi_offline_is_none(monkeypatch):
    # Simulate no network: urlopen raises -> None, never raises.
    import urllib.request
    def boom(*a, **k):
        raise OSError("no network")
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    assert versions.latest_on_pypi("openhands-sdk") is None


def test_check_for_updates_offline_reports_installed_only():
    infos = versions.check_for_updates(online=False)
    assert len(infos) == 2
    for u in infos:
        assert u.latest is None
        assert u.has_update is False
        assert "update check unavailable" in u.status


def test_update_info_status_and_has_update():
    up = versions.UpdateInfo("openhands-sdk", "1.41.0", "1.62.0")
    assert up.has_update is True
    assert "1.41.0 -> 1.62.0 available" in up.status

    same = versions.UpdateInfo("openhands-sdk", "1.62.0", "1.62.0")
    assert same.has_update is False and "up to date" in same.status

    missing = versions.UpdateInfo("openhands-sdk", None, None)
    assert missing.status == "not installed" and missing.has_update is False


def test_check_for_updates_online_uses_pypi(monkeypatch):
    monkeypatch.setattr(versions, "installed_version", lambda p: "1.41.0")
    monkeypatch.setattr(versions, "latest_on_pypi", lambda p, **k: "1.62.0")
    infos = versions.check_for_updates(online=True)
    assert all(u.has_update for u in infos)
    assert all(u.latest == "1.62.0" for u in infos)


def test_upgrade_hint_names_both_packages():
    hint = versions.upgrade_hint()
    assert "openhands-sdk" in hint and "openhands-tools" in hint
