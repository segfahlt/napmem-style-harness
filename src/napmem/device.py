"""Persistent, privacy-neutral device identity.

AGENTS.md requires that ``device_id`` not be derived from hostname,
username, MAC address, or any other sensitive/mutable machine attribute.
We deliberately use a plain random ``uuid4()`` -- no ordering guarantees
are needed from it (that is what :mod:`napmem.sequence` is for), and a
random UUID is trivially "not derived from machine attributes."

``device.json`` is install-identity metadata, not captured interaction
content, so it is written even during incognito sessions -- incognito only
suppresses the event/artifact write paths (see :mod:`napmem.recorder`).
"""

from __future__ import annotations

import json
import os
import stat
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from napmem.config import atomic_create_json, device_file, napmem_home
from napmem.osutil import chmod_private, read_text_shared

_DIR_MODE = 0o700
_FILE_MODE = 0o600


@dataclass(frozen=True)
class DeviceIdentity:
    device_id: str
    created_at: str


def get_or_create_device_identity(home: Path | None = None) -> DeviceIdentity:
    """Return this installation's persistent device identity.

    Creates ``~/.napmem`` (0700) and ``device.json`` (0600) on first run,
    using an atomic create-only publish so a crash mid-write can never leave a
    corrupt/partial ``device.json`` behind, and so several processes starting at
    once on a fresh home agree on ONE identity (the loser of the race reads the
    winner's file back instead of keeping its own random id). Idempotent:
    subsequent calls just read the existing file back.
    """
    home = home or napmem_home()
    path = device_file(home)

    if path.exists():
        raw = json.loads(read_text_shared(path))
        return DeviceIdentity(device_id=raw["device_id"], created_at=raw["created_at"])

    home.mkdir(parents=True, exist_ok=True)
    chmod_private(home, _DIR_MODE)

    identity = DeviceIdentity(
        device_id=str(uuid.uuid4()),
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    created = atomic_create_json(
        path,
        {"device_id": identity.device_id, "created_at": identity.created_at},
        _FILE_MODE,
    )
    if not created:  # another process published first: adopt its identity
        raw = json.loads(read_text_shared(path))
        return DeviceIdentity(device_id=raw["device_id"], created_at=raw["created_at"])
    return identity


def device_file_mode(home: Path | None = None) -> int:
    """Return the current permission bits of ``device.json`` (for tests)."""
    home = home or napmem_home()
    return stat.S_IMODE(device_file(home).stat().st_mode)
