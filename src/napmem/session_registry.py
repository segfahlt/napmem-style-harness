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

Each entry also carries an ``archived`` flag. Auto-resume (the ``napmem chat``
prompt that offers to continue the most recent non-archived session for a
workspace) keys off that flag: :func:`latest_active_session` returns the newest
non-archived session for a directory, and :func:`mark_archived` lets a session
be "parked" so the heuristic stops offering it -- a pure, reversible metadata
bit (the raw events, OpenHands persistence, and any episode stay on disk, and
the session is still resumable explicitly by id).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from napmem.config import atomic_write_json, napmem_home
from napmem.osutil import read_text_shared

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
        data = json.loads(read_text_shared(path))
    except (OSError, json.JSONDecodeError):
        return _default_sidecar()
    data.setdefault("sessions", {})
    return data


def _write_sidecar(home: Optional[Path], data: dict) -> None:
    atomic_write_json(sessions_file(home), data, _FILE_MODE)


class SessionResume:
    """Resume metadata for one napmem session.

    ``model``/``provider``/``profile_name`` record the model the session was
    last using, so a resume can restore it instead of falling back to the
    default profile. They are optional (older entries predate them).
    """

    __slots__ = (
        "session_id",
        "openhands_conversation_id",
        "workspace",
        "persistence_dir",
        "created_at",
        "updated_at",
        "archived",
        "model",
        "provider",
        "profile_name",
    )

    def __init__(
        self,
        session_id: str,
        openhands_conversation_id: str,
        workspace: str,
        persistence_dir: str,
        created_at: str,
        updated_at: str,
        archived: bool = False,
        model: str = "",
        provider: str = "",
        profile_name: Optional[str] = None,
    ) -> None:
        self.session_id = session_id
        self.openhands_conversation_id = openhands_conversation_id
        self.workspace = workspace
        self.persistence_dir = persistence_dir
        self.created_at = created_at
        self.updated_at = updated_at
        self.archived = archived
        self.model = model
        self.provider = provider
        self.profile_name = profile_name


def record_session(
    session_id: str,
    *,
    openhands_conversation_id: str,
    workspace: str,
    persistence_dir: str,
    archived: bool = False,
    model: str = "",
    provider: str = "",
    profile_name: Optional[str] = None,
    home: Optional[Path] = None,
) -> None:
    """Remember the OpenHands identity of ``session_id`` so it can be resumed.

    Called once when a chat session opens. Overwrites any prior entry (a
    re-entered session_id is a programming error upstream, but last-write-wins
    keeps this sidecar trivially idempotent). ``archived`` marks a session the
    auto-resume heuristic should skip (see :func:`mark_archived`); passing
    ``None`` preserves any prior archived state.
    ``model``/``provider``/``profile_name`` record what the session was using so
    a resume restores it.
    """
    now = datetime.now(timezone.utc).isoformat()
    home = home or napmem_home()
    sidecar = _read_sidecar(home)
    prior = sidecar["sessions"].get(session_id, {})
    effective_archived = bool(archived)
    sidecar["sessions"][session_id] = {
        "openhands_conversation_id": openhands_conversation_id,
        "workspace": workspace,
        "persistence_dir": persistence_dir,
        "archived": effective_archived,
        "created_at": prior.get("created_at", now),
        "updated_at": now,
        "model": model,
        "provider": provider,
        "profile_name": profile_name,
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
        archived=bool(entry.get("archived", False)),
        model=entry.get("model", ""),
        provider=entry.get("provider", ""),
        profile_name=entry.get("profile_name"),
    )


def mark_archived(session_id: str, home: Optional[Path] = None) -> bool:
    """Mark ``session_id`` archived so auto-resume stops offering it.

    Pure metadata -- the raw events, OpenHands persistence, and any assembled
    episode are all left on disk, and the session can always be reopened
    explicitly with ``napmem chat --resume <session_id>``. Returns ``True`` if
    the session existed and was updated, ``False`` if it was already unknown.
    """
    home = home or napmem_home()
    sidecar = _read_sidecar(home)
    entry = sidecar["sessions"].get(session_id)
    if entry is None:
        return False
    entry["archived"] = True
    entry["updated_at"] = datetime.now(timezone.utc).isoformat()
    _write_sidecar(home, sidecar)
    return True


def latest_active_session(workspace: str, home: Optional[Path] = None) -> Optional[SessionResume]:
    """Return the most recent non-archived session for ``workspace``, or ``None``.

    This is the auto-resume heuristic: for a given working directory, the
    session worth offering to continue is the newest one that hasn't been
    archived (see :func:`mark_archived`). ``workspace`` is matched as a string
    against each recorded session's ``workspace``.
    """
    home = home or napmem_home()
    best: Optional[SessionResume] = None
    for row in list_sessions(home):
        if row.get("archived"):
            continue
        if row.get("workspace") != workspace:
            continue
        candidate = get_session(row["session_id"], home)
        if candidate is None:
            continue
        if best is None or row["updated_at"] > best.updated_at:
            best = candidate
    return best


def list_sessions(home: Optional[Path] = None) -> list[dict]:
    """Return ``[{"session_id", "workspace", "updated_at", "archived"}, ...]`` newest first."""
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
                "archived": bool(entry.get("archived", False)),
            }
        )
    rows.sort(key=lambda r: r["updated_at"], reverse=True)
    return rows


def list_workspaces(home: Optional[Path] = None) -> list[dict]:
    """Return deduplicated workspaces used by chat sessions, newest first.

    Every chat session records the workspace it ran in (see
    :func:`record_session`), so this is a simple aggregate of that sidecar:
    ``[{"workspace", "session_count", "last_used"}, ...]`` ordered by most
    recently used. Unknown/blank workspaces are dropped. This is how an
    operator can survey every ``napmem chat`` working directory they've
    created.
    """
    home = home or napmem_home()
    by_workspace: dict[str, dict] = {}
    for session in list_sessions(home):
        ws = session.get("workspace")
        if not ws:
            continue
        aggregate = by_workspace.setdefault(
            ws, {"workspace": ws, "session_count": 0, "last_used": ""}
        )
        aggregate["session_count"] += 1
        if session.get("updated_at") and session.get("updated_at") > aggregate["last_used"]:
            aggregate["last_used"] = session["updated_at"]
    return sorted(by_workspace.values(), key=lambda r: r["last_used"], reverse=True)
