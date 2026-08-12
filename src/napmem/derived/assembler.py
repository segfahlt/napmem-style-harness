"""Minimal episode assembly: napmem's default (and, for now, only) heuristic
for turning raw events into an ``episode`` derived record.

Per ``NapMemCaptureRedesign.md``: "Do not assume one chat turn equals one
episode." The default heuristic here -- one ``session_id`` assembles into one
episode -- is deliberately just a plain function, not baked into the schema:
``episode`` records reference raw events by ``event_id``, not by
``session_id`` (see ``napmem.derived.record.DerivedRecord``). A smarter
future assembler (splitting one long session into several episodes, or
merging several sessions into one) produces the exact same record shape
through a different function -- not a migration.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from napmem.config import napmem_home
from napmem.derived.record import DerivedRecord
from napmem.derived.recorder import record_episode
from napmem.query import iter_all_events

ASSEMBLER_VERSION = "session-1to1-v1"


def assemble_episode_from_session(
    home: Optional[Path],
    session_id: str,
    supersedes: Optional[str] = None,
) -> DerivedRecord:
    """Assemble every raw event belonging to ``session_id`` into one episode.

    Raises ``ValueError`` if no raw events exist for that session -- there is
    nothing to assemble, and silently producing an empty episode would be
    worse than a loud failure (this is an explicit CLI action, not
    fail-open live capture).
    """
    home = home or napmem_home()
    events = sorted(
        (e for e in iter_all_events(home) if e.session_id == session_id),
        key=lambda e: e.seq,
    )
    if not events:
        raise ValueError(f"no raw events found for session {session_id!r}")

    member_event_ids = [e.event_id for e in events]
    return record_episode(
        home,
        session_ids=[session_id],
        member_event_ids=member_event_ids,
        derivation_method="heuristic",
        derivation_version=ASSEMBLER_VERSION,
        supersedes=supersedes,
    )
