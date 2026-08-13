"""A sidecar that lets a ``napmem chat`` run be resumed after a crash.

napmem's raw capture is keyed by a per-run ``session_id`` (a ULID), while the
OpenHands conversation itself has its *own* persisted identity: a
``conversation_id`` (UUID) plus the ``persistence_dir`` and ``workspace`` it
was started with. OpenHands can resume a conversation from that triple
(``Conversation(conversation_id=..., persistence_dir=...)`` reloads the
persisted event tree with zero LLM calls -- the replay was proven in the
harness ADR).

For napmem to offer resume, it must remember that triple for every session it
opens, and be able to look it up by ``session_id``. This module is that
mapping: a ``sessions.json`` JSON sidecar under ``NAPMEM_HOME`` (same
atomic-write/``0600`` convention as ``profiles.json``/``mcp.json`` -- metadata
only, no secrets). There is deliberately no OpenHands import here, so the
module stays importable, and ``sessions list`` usable, without the
``napmem[openhands]`` extra.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from napmem.config import atomic_write_json, napmem_home

_FILE_MODE = 0o600


def sessions_file(home: Optional[Path] = None) -> Path:
    return (home or napmem_home()) / "sessions.json"


def _default_sidecar() -> dict:
    return {"sessions": {}}


def _read_sidecar(home: Optional[Path]) -> dict:
    path = sessions_file(home)
    if not path.exists():
        return _default_sidecar()
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return _default_sidecar()
    data.setdefault("sessions", {})
    return data


def _write_sidecar(home: Optional[Path], data: dict) -> None:
    atomic_write_json(sessions_file(home), data, _FILE_MODE)


class SessionResume:
    """Resume metadata for one napmem session."""

    __slots__ = (
        "session_id",
        "openhands_conversation_id",
        "workspace",
        "persistence_dir",
        "created_at",
        "updated_at",
    )

    def __init__(
        self,
        session_id: str,
        openhands_conversation_id: str,
        workspace: str,
        persistence_dir: str,
        created_at: str,
        updated_at: str,
    ) -> None:
        self.session_id = session_id
        self.openhands_conversation_id = openhands_conversation_id
        self.workspace = workspace
        self.persistence_dir = persistence_dir
        self.created_at = created_at
        self.updated_at = updated_at


def record_session(
    session_id: str,
    *,
    openhands_conversation_id: str,
    workspace: str,
    persistence_dir: str,
    home: Optional[Path] = None,
) -> None:
    """Remember the OpenHands identity of ``session_id`` so it can be resumed.

    Called once when a chat session opens. Overwrites any prior entry (a
    re-entered session_id is a programming error upstream, but last-write-wins
    keeps this sidecar trivially idempotent).
    """
    now = datetime.now(timezone.utc).isoformat()
    home = home or napmem_home()
    sidecar = _read_sidecar(home)
    sidecar["sessions"][session_id] = {
        "openhands_conversation_id": openhands_conversation_id,
        "workspace": workspace,
        "persistence_dir": persistence_dir,
        "created_at": now,
        "updated_at": now,
    }
    _write_sidecar(home, sidecar)


def get_session(session_id: str, home: Optional[Path] = None) -> Optional[SessionResume]:
    """Return the resume metadata for ``session_id``, or ``None`` if unknown."""
    home = home or napmem_home()
    entry = _read_sidecar(home)["sessions"].get(session_id)
    if entry is None:
        return None
    return SessionResume(
        session_id=session_id,
        openhands_conversation_id=entry.get("openhands_conversation_id", ""),
        workspace=entry.get("workspace", ""),
        persistence_dir=entry.get("persistence_dir", ""),
        created_at=entry.get("created_at", ""),
        updated_at=entry.get("updated_at", ""),
    )


def list_sessions(home: Optional[Path] = None) -> list[dict]:
    """Return ``[{"session_id", "workspace", "updated_at"}, ...]``, newest first."""
    home = home or napmem_home()
    sidecar = _read_sidecar(home)
    rows = []
    for session_id, entry in sidecar["sessions"].items():
        rows.append(
            {
                "session_id": session_id,
                "openhands_conversation_id": entry.get("openhands_conversation_id", ""),
                "workspace": entry.get("workspace", ""),
                "persistence_dir": entry.get("persistence_dir", ""),
                "updated_at": entry.get("updated_at", ""),
            }
        )
    rows.sort(key=lambda r: r["updated_at"], reverse=True)
    return rows
