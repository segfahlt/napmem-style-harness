"""Per-session assembly cursor.

Capture appends to a session's raw events every time it runs, and a *resumed*
``napmem chat --resume <id>`` keeps appending to the **same** session id. But
episode assembly + model extraction are whole-episode operations: without a
cursor, every exit re-assembles and re-extracts the entire session, so
continuing a session and quitting again does a pile of rework (and re-spends
LLM calls) on turns already processed.

This sidecar records, per session, the highest raw-event ``seq`` that has
already been assembled-and-extracted (``last_seq``) plus the episode ids
produced so far. On exit the caller assembles only events newer than
``last_seq`` into a new *segment* episode and advances the cursor -- so a
resumed session only processes the turns added since the last exit. A session
thus becomes a sequence of segment-episodes, which the episode architecture
explicitly allows ("one session does not have to be one episode").

Plain JSON under ``NAPMEM_HOME``, atomic write at ``0600``, unknown keys
preserved, and a missing/corrupt file reads as "never assembled" so the worst
case is simply a full re-assembly -- the old behaviour, never data loss.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from napmem.config import atomic_write_json, napmem_home
from napmem.osutil import read_text_shared

_CURSOR_FILE_MODE = 0o600


def cursor_file(home: Optional[Path] = None) -> Path:
    return (home or napmem_home()) / "derived_assembly.json"


def _read(home: Optional[Path]) -> dict:
    try:
        data = json.loads(read_text_shared(cursor_file(home)))
    except (FileNotFoundError, ValueError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def get_cursor(session_id: str, home: Optional[Path] = None) -> dict:
    """The stored cursor for ``session_id`` (empty dict if never assembled)."""
    entry = _read(home).get("sessions", {}).get(session_id)
    return dict(entry) if isinstance(entry, dict) else {}


def last_seq(session_id: str, home: Optional[Path] = None) -> int:
    """Highest raw-event seq already assembled for ``session_id`` (0 if none)."""
    try:
        return int(get_cursor(session_id, home).get("last_seq", 0))
    except (TypeError, ValueError):
        return 0


def set_cursor(session_id: str, *, last_seq_value: int,
               episode_id: Optional[str] = None, home: Optional[Path] = None) -> None:
    """Advance ``session_id``'s cursor after assembling events up to ``last_seq_value``.

    ``episode_id`` (when given) is appended to the session's produced-episode
    list, so callers can see the segment history of a session.
    """
    home = home or napmem_home()
    data = _read(home)
    sessions = data.setdefault("sessions", {})
    entry = dict(sessions.get(session_id, {}))
    entry["last_seq"] = int(last_seq_value)
    if episode_id is not None:
        episodes = list(entry.get("episode_ids", []))
        if episode_id not in episodes:
            episodes.append(episode_id)
        entry["episode_ids"] = episodes
    sessions[session_id] = entry
    atomic_write_json(cursor_file(home), data, _CURSOR_FILE_MODE)


def reset_cursor(session_id: str, home: Optional[Path] = None) -> bool:
    """Forget ``session_id``'s cursor (next assembly re-processes everything)."""
    home = home or napmem_home()
    data = _read(home)
    sessions = data.get("sessions", {})
    if sessions.pop(session_id, None) is not None:
        atomic_write_json(cursor_file(home), data, _CURSOR_FILE_MODE)
        return True
    return False
