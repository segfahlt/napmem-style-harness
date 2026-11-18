"""Reconstruct sessions without trusting timestamps alone.

AGENTS.md: "Do not rely exclusively on wall-clock order. Device clocks may differ."
Order within a session comes from the per-device monotonic ``seq`` and from causal
links (``parent_event_id``), with timestamps used only to *report* anomalies:

* events are ordered by ``(device_id, seq)``;
* a parent is always placed before its children (stable topological fix-up);
* anomalies are recorded, never silently fixed: a parent missing from the corpus, a
  parent cycle, or a clock that ran backwards while ``seq`` advanced.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Iterable, Optional

from napmem.datasets.loader import Corpus
from napmem.events.envelope import EventEnvelope, EventType


@dataclass
class Session:
    session_id: str
    events: list[EventEnvelope] = field(default_factory=list)  # causally ordered
    devices: set[str] = field(default_factory=set)
    anomalies: list[str] = field(default_factory=list)

    def index_of(self, event_id: str) -> Optional[int]:
        for i, e in enumerate(self.events):
            if e.event_id == event_id:
                return i
        return None

    def model_before(self, index: int) -> tuple[Optional[str], Optional[str]]:
        """``(provider, model)`` of the most recent ``model.request_metadata`` before ``index``."""
        for e in reversed(self.events[:index]):
            if e.event_type == EventType.MODEL_REQUEST_METADATA:
                p = e.payload
                return (
                    p.get("provider") if isinstance(p.get("provider"), str) else None,
                    p.get("model") if isinstance(p.get("model"), str) else None,
                )
        return (None, None)

    @property
    def repository(self) -> Optional[str]:
        """Best-effort ``owner/repo`` (or the raw repo string) found in event payloads."""
        for e in self.events:
            p = e.payload
            repo = p.get("repository") or p.get("repo")
            if isinstance(repo, str) and repo:
                return repo
            if isinstance(repo, dict) and repo.get("owner") and repo.get("repo"):
                return f"{repo['owner']}/{repo['repo']}"
            if isinstance(p.get("owner"), str) and isinstance(p.get("repo"), str):
                return f"{p['owner']}/{p['repo']}"
        return None


def _order(events: list[EventEnvelope], anomalies: list[str]) -> list[EventEnvelope]:
    key = lambda e: (e.device_id, e.seq, e.event_id)  # noqa: E731
    events = sorted(events, key=key)
    by_id = {e.event_id: e for e in events}
    children: dict[str, list[EventEnvelope]] = {}
    indegree = {e.event_id: 0 for e in events}
    for e in events:
        parent = e.parent_event_id
        if parent is None:
            continue
        if parent in by_id and parent != e.event_id:
            children.setdefault(parent, []).append(e)
            indegree[e.event_id] += 1
        elif parent not in by_id:
            anomalies.append(f"missing_parent:{e.event_id}->{parent}")
    heap = [(key(e), e.event_id) for e in events if indegree[e.event_id] == 0]
    heapq.heapify(heap)
    out: list[EventEnvelope] = []
    while heap:
        _, eid = heapq.heappop(heap)
        out.append(by_id[eid])
        for child in children.get(eid, []):
            indegree[child.event_id] -= 1
            if indegree[child.event_id] == 0:
                heapq.heappush(heap, (key(child), child.event_id))
    if len(out) != len(events):  # a parent cycle: keep (device, seq) order for the rest
        placed = {e.event_id for e in out}
        anomalies.append("parent_cycle:" + ",".join(sorted(eid for eid in by_id if eid not in placed)))
        out.extend(e for e in events if e.event_id not in placed)
    return out


def build_sessions(corpus: Corpus) -> dict[str, Session]:
    grouped: dict[str, list[EventEnvelope]] = {}
    for e in corpus.events.values():
        grouped.setdefault(e.session_id, []).append(e)
    sessions: dict[str, Session] = {}
    for sid in sorted(grouped):
        s = Session(session_id=sid)
        s.events = _order(grouped[sid], s.anomalies)
        s.devices = {e.device_id for e in s.events}
        last: dict[str, EventEnvelope] = {}
        for e in s.events:
            prev = last.get(e.device_id)
            if prev is not None and e.observed_at < prev.observed_at:
                s.anomalies.append(f"clock_regression:{prev.event_id}->{e.event_id}")
            last[e.device_id] = e
        sessions[sid] = s
    return sessions


def turns(session: Session) -> Iterable[tuple[EventEnvelope, list[EventEnvelope]]]:
    """``(user_message, events until the next user message)`` for each user turn."""
    current: Optional[EventEnvelope] = None
    body: list[EventEnvelope] = []
    for e in session.events:
        if e.event_type == EventType.MESSAGE_USER:
            if current is not None:
                yield current, body
            current, body = e, []
        elif current is not None:
            body.append(e)
    if current is not None:
        yield current, body
