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

from napmem.config import device_file, napmem_home

_DIR_MODE = 0o700
_FILE_MODE = 0o600


@dataclass(frozen=True)
class DeviceIdentity:
    device_id: str
    created_at: str


def _atomic_write_json(path: Path, data: dict, mode: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, _DIR_MODE)
    tmp_path = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def get_or_create_device_identity(home: Path | None = None) -> DeviceIdentity:
    """Return this installation's persistent device identity.

    Creates ``~/.napmem`` (0700) and ``device.json`` (0600) on first run,
    using an atomic tmp-then-rename write so a crash mid-write can never
    leave a corrupt/partial ``device.json`` behind. Idempotent: subsequent
    calls just read the existing file back.
    """
    home = home or napmem_home()
    path = device_file(home)

    if path.exists():
        raw = json.loads(path.read_text())
        return DeviceIdentity(device_id=raw["device_id"], created_at=raw["created_at"])

    home.mkdir(parents=True, exist_ok=True)
    os.chmod(home, _DIR_MODE)

    identity = DeviceIdentity(
        device_id=str(uuid.uuid4()),
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    _atomic_write_json(
        path,
        {"device_id": identity.device_id, "created_at": identity.created_at},
        _FILE_MODE,
    )
    return identity


def device_file_mode(home: Path | None = None) -> int:
    """Return the current permission bits of ``device.json`` (for tests)."""
    home = home or napmem_home()
    return stat.S_IMODE(device_file(home).stat().st_mode)
