"""Version reporting and update checks for the OpenHands SDK dependency.

The harness rides on ``openhands-sdk`` / ``openhands-tools``, which evolve
quickly. This module answers two questions without any side effects:

- what version is installed right now (:func:`installed_sdk_versions`)?
- is a newer one available on PyPI (:func:`latest_on_pypi` / :func:`check_for_updates`)?

It is used by ``napmem doctor`` to *alert* you, never to auto-upgrade: this
project treats silent upgrades with suspicion (a past ``mcp`` 2.x bump broke
``memory serve``), so the check only reports. Every network call is
best-effort and offline-safe -- a failure returns "unknown", never raises, so
``doctor`` still works on a plane or behind a firewall.
"""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import Optional

_TRACKED = ("openhands-sdk", "openhands-tools")
_PYPI_JSON = "https://pypi.org/pypi/{name}/json"
_TIMEOUT = 6.0


def installed_version(package: str) -> Optional[str]:
    """The installed version of ``package``, or ``None`` if not installed."""
    try:
        return version(package)
    except PackageNotFoundError:
        return None
    except Exception:  # noqa: BLE001 - metadata can be odd in editable/zip installs
        return None


def installed_sdk_versions() -> dict[str, Optional[str]]:
    """``{package: version-or-None}`` for the tracked SDK packages."""
    return {p: installed_version(p) for p in _TRACKED}


def _version_tuple(v: str) -> tuple:
    """A comparable tuple from a version string (tolerant of pre-releases).

    Falls back to this when ``packaging`` isn't importable; splits on '.' and
    keeps the leading numeric part of each segment so '1.41.0' > '1.9.0' and
    '1.41.0rc1' compares as '1.41.0'.
    """
    parts = []
    for seg in v.split("."):
        num = ""
        for ch in seg:
            if ch.isdigit():
                num += ch
            else:
                break
        parts.append(int(num) if num else 0)
    return tuple(parts)


def is_newer(latest: str, current: str) -> bool:
    """True if ``latest`` is a strictly newer version than ``current``."""
    if not latest or not current:
        return False
    try:
        from packaging.version import Version

        return Version(latest) > Version(current)
    except Exception:  # noqa: BLE001 - packaging missing or unparseable: fall back
        return _version_tuple(latest) > _version_tuple(current)


def latest_on_pypi(package: str, *, timeout: float = _TIMEOUT) -> Optional[str]:
    """The latest version of ``package`` on PyPI, or ``None`` if unknown/offline.

    Reads the JSON API (``/pypi/<name>/json`` -> ``info.version``). Best-effort:
    any network/parse error returns ``None`` (the caller reports "unknown").
    """
    try:
        with urllib.request.urlopen(_PYPI_JSON.format(name=package), timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        latest = (data.get("info") or {}).get("version")
        return latest if isinstance(latest, str) and latest else None
    except Exception:  # noqa: BLE001 - offline, 404, rate-limited, malformed: all "unknown"
        return None


@dataclass
class UpdateInfo:
    package: str
    installed: Optional[str]
    latest: Optional[str]

    @property
    def status(self) -> str:
        if self.installed is None:
            return "not installed"
        if self.latest is None:
            return f"{self.installed} (update check unavailable)"
        if is_newer(self.latest, self.installed):
            return f"{self.installed} -> {self.latest} available"
        return f"{self.installed} (up to date)"

    @property
    def has_update(self) -> bool:
        return self.installed is not None and self.latest is not None and is_newer(self.latest, self.installed)


def check_for_updates(*, online: bool = True) -> list[UpdateInfo]:
    """Installed vs. latest PyPI version for each tracked SDK package.

    ``online=False`` skips the network entirely (just reports what's installed).
    Never raises.
    """
    out: list[UpdateInfo] = []
    for pkg in _TRACKED:
        installed = installed_version(pkg)
        latest = latest_on_pypi(pkg) if online and installed is not None else None
        out.append(UpdateInfo(package=pkg, installed=installed, latest=latest))
    return out


def upgrade_hint() -> str:
    """The command to pull the latest SDK (shown when an update is available)."""
    return "to update: uv lock --upgrade-package openhands-sdk --upgrade-package openhands-tools && uv sync"
