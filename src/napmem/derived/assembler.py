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
from napmem.derived.cursor import last_seq, set_cursor
from napmem.derived.record import DerivedRecord
from napmem.derived.recorder import record_episode
from napmem.query import iter_all_events

ASSEMBLER_VERSION = "session-1to1-v1"
SEGMENT_ASSEMBLER_VERSION = "session-segment-v1"


def _provenance(events) -> dict:
    """Distinct models/providers seen in ``events`` (from MODEL_REQUEST_METADATA).

    Reads each event's payload ``model``/``provider`` (the fields the adapter
    records at conversation start and on every model switch), deduped and
    sorted, so an episode states what produced it without walking event ids.
    """
    models: set[str] = set()
    providers: set[str] = set()
    for e in events:
        payload = getattr(e, "payload", None) or {}
        if not isinstance(payload, dict):
            continue
        m = payload.get("model")
        p = payload.get("provider")
        if isinstance(m, str) and m:
            models.add(m)
        if isinstance(p, str) and p:
            providers.add(p)
    return {"models": sorted(models), "providers": sorted(providers)}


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
        provenance=_provenance(events),
    )


def assemble_new_events(
    home: Optional[Path],
    session_id: str,
) -> tuple[Optional[DerivedRecord], int]:
    """Assemble only the session events not yet processed; advance the cursor.

    Returns ``(episode, n_new_events)``:

    - ``(None, 0)`` -- nothing new since the last assembly (a resumed session
      that exited without adding events: no rework, no re-extraction).
    - ``(episode, n)`` -- a **segment** episode over the ``n`` raw events added
      since ``last_seq``, with the cursor advanced so the next exit starts after
      them.

    Unlike :func:`assemble_episode_from_session` (which always covers the whole
    session -- the explicit ``napmem episodes assemble`` action), this is the
    incremental path ``chat`` uses on exit so continuing a session only does
    work for the new turns.
    """
    home = home or napmem_home()
    since = last_seq(session_id, home)
    events = sorted(
        (e for e in iter_all_events(home) if e.session_id == session_id and e.seq > since),
        key=lambda e: e.seq,
    )
    if not events:
        return None, 0

    member_event_ids = [e.event_id for e in events]
    episode = record_episode(
        home,
        session_ids=[session_id],
        member_event_ids=member_event_ids,
        derivation_method="heuristic",
        derivation_version=SEGMENT_ASSEMBLER_VERSION,
        note="session segment" if since else "session",
        provenance=_provenance(events),
    )
    set_cursor(session_id, last_seq_value=events[-1].seq, episode_id=episode.derived_id, home=home)
    return episode, len(events)
