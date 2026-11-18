"""Atomic memory records with reconciliation, scoped profiles, topic tracks and a problem queue.

Implements the AGENTS.md memory model on top of the immutable derived layer
(``docs/memory-model.md``): atomic records (facts, events, instructions, preferences,
decisions, goals, constraints), each with provenance to raw events, a **scope**
(``user``, ``repo:<owner>/<repo>``, ``project:<name>``), whether it is an **explicit**
statement or a model **inference**, and temporal validity.

Nothing is ever edited or deleted. "Update", "merge", "supersede" and "retire" all write a
NEW record whose ``supersedes`` points at the old one, so history is preserved and the
current state is simply "records nothing supersedes".

Reconciliation (:func:`propose_record`), exactly the operations AGENTS.md lists:

* **store**             -- nothing similar exists.
* **skip duplicate**    -- identical statement, no new evidence: nothing written.
* **update with evidence** -- identical statement with new evidence (or a stronger
  statement kind): a new record, evidence unioned, supersedes the old.
* **merge**             -- a near-duplicate (token Jaccard >= 0.85) with no key: one new
  record (the longer text, evidence unioned) supersedes the old.
* **supersede**         -- same ``key`` in the same scope with a different statement and
  the candidate is explicit/newer: the old record is kept as history.
* **contradict**        -- same ``key``, different statement, and neither wins (an inference
  against an explicit statement, or equal standing): BOTH stay current and a
  ``contradicts`` relationship records the conflict. **No winner is chosen silently**;
  a human resolves it with :func:`retire_record`.

"Do not automatically convert one event into a stable preference": an *inferred*
preference needs evidence from at least two distinct sessions; with less it is stored as an
``event`` (an observation) and the reconciliation says so.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from napmem.config import napmem_home
from napmem.derived.query import iter_all_derived
from napmem.derived.record import DerivedKind, DerivedRecord
from napmem.derived.recorder import record_node, record_relationship
from napmem.query import events_by_id

RECORD_TYPES = ("fact", "event", "instruction", "preference", "decision", "goal", "constraint")
STATEMENTS = ("explicit", "inferred")
PROFILE_TYPES = ("fact", "preference", "instruction", "constraint", "goal", "decision")
PROBLEM_KINDS = ("wrong", "outdated", "duplicate", "missing_evidence", "contradiction", "other")
MERGE_SIMILARITY = 0.85
MIN_SESSIONS_FOR_INFERRED_PREFERENCE = 2

_SCOPE_RE = re.compile(r"^(user|repo:[^\s/]+/[^\s/]+|project:[^\s]+)$")
_WORD = re.compile(r"\w+", re.UNICODE)

ACTIONS = ("store", "skip_duplicate", "update_evidence", "merge", "supersede", "contradict")


class MemoryRecordError(ValueError):
    pass


@dataclass(frozen=True)
class MemoryRecord:
    derived_id: str
    record_type: str
    text: str
    scope: str
    statement: str                     # explicit | inferred
    key: Optional[str]
    topic: Optional[str]
    valid_from: str
    valid_until: Optional[str]
    source_event_ids: tuple[str, ...]
    derivation_method: str
    produced_at: str
    supersedes: Optional[str]
    classification: str = "unclassified"

    @property
    def sort_key(self) -> tuple:
        return (self.valid_from, self.produced_at, self.derived_id)


@dataclass
class Reconciliation:
    action: str
    record: Optional[MemoryRecord] = None          # the record written (None for skip_duplicate)
    related: list[str] = field(default_factory=list)  # ids of existing records involved
    note: str = ""


def scope_user() -> str:
    return "user"


def scope_repo(owner: str, repo: str) -> str:
    return f"repo:{owner}/{repo}"


def scope_project(name: str) -> str:
    return f"project:{name}"


def check_scope(scope: str) -> str:
    if not isinstance(scope, str) or not _SCOPE_RE.match(scope):
        raise MemoryRecordError("scope must be 'user', 'repo:<owner>/<repo>' or 'project:<name>'")
    return scope


def _norm(text: str) -> str:
    return " ".join(_WORD.findall(text.casefold()))


def _jaccard(a: str, b: str) -> float:
    sa, sb = set(_norm(a).split()), set(_norm(b).split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_time(value: str) -> datetime:
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise MemoryRecordError(f"not an ISO-8601 time: {value!r}") from None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _view(rec: DerivedRecord) -> Optional[MemoryRecord]:
    c = rec.content
    if rec.derived_type != DerivedKind.NODE or c.get("node_type") not in RECORD_TYPES or "scope" not in c:
        return None
    return MemoryRecord(
        derived_id=rec.derived_id, record_type=c["node_type"], text=str(c.get("text", "")), scope=str(c["scope"]),
        statement=str(c.get("statement", "inferred")), key=c.get("key"), topic=c.get("topic"),
        valid_from=str(c.get("valid_from") or rec.produced_at.isoformat()), valid_until=c.get("valid_until"),
        source_event_ids=tuple(rec.source_event_ids), derivation_method=rec.derivation_method,
        produced_at=rec.produced_at.isoformat(), supersedes=rec.supersedes, classification=rec.classification.value,
    )


def _all(home: Path) -> tuple[list[DerivedRecord], set[str]]:
    records = list(iter_all_derived(home))
    superseded = {r.supersedes for r in records if r.supersedes}
    return records, superseded


def current_records(
    home: Optional[Path] = None,
    scope: Optional[str] = None,
    record_type: Optional[str] = None,
    include_expired: bool = False,
    now: Optional[datetime] = None,
) -> list[MemoryRecord]:
    """Memory records nothing supersedes (and that are not retired or, by default, expired)."""
    home = home or napmem_home()
    records, superseded = _all(home)
    now = now or datetime.now(timezone.utc)
    out: list[MemoryRecord] = []
    for rec in records:
        if rec.derived_id in superseded or rec.content.get("retired"):
            continue
        v = _view(rec)
        if v is None or (scope and v.scope != scope) or (record_type and v.record_type != record_type):
            continue
        if not include_expired and v.valid_until and _parse_time(v.valid_until) < now:
            continue
        out.append(v)
    return sorted(out, key=lambda r: r.sort_key)


def _content(
    record_type: str, text: str, scope: str, statement: str, key: Optional[str], topic: Optional[str],
    valid_from: str, valid_until: Optional[str], extra: Optional[dict] = None,
) -> dict:
    content: dict[str, Any] = {"text": text, "scope": scope, "statement": statement, "valid_from": valid_from}
    if key:
        content["key"] = key
    if topic:
        content["topic"] = topic
    if valid_until:
        content["valid_until"] = valid_until
    content.update(extra or {})
    return content


def _write(home, record_type, content, sources, method, tool, supersedes) -> MemoryRecord:
    rec = record_node(
        home, episode_id=None, node_type=record_type, content=content,
        source_event_ids=sorted(set(sources)), derivation_method=method, derivation_version="memory-v1",
        derivation_tool=tool, supersedes=supersedes,
    )
    view = _view(rec)
    assert view is not None
    return view


def _sessions_of(home: Path, event_ids: list[str]) -> set[str]:
    return {e.session_id for e in events_by_id(home, set(event_ids)).values()}


def propose_record(
    home: Optional[Path],
    text: str,
    record_type: str,
    scope: str,
    source_event_ids: list[str],
    statement: str = "explicit",
    key: Optional[str] = None,
    topic: Optional[str] = None,
    valid_from: Optional[str] = None,
    valid_until: Optional[str] = None,
    derivation_method: str = "manual",
    derivation_tool: Optional[str] = None,
) -> Reconciliation:
    """Add a memory record, reconciling it against what is already current (see module docstring)."""
    home = home or napmem_home()
    if record_type not in RECORD_TYPES:
        raise MemoryRecordError(f"record_type must be one of {', '.join(RECORD_TYPES)}")
    if statement not in STATEMENTS:
        raise MemoryRecordError("statement must be 'explicit' or 'inferred'")
    if derivation_method not in ("manual", "heuristic", "model"):
        raise MemoryRecordError("derivation_method must be manual, heuristic or model")
    check_scope(scope)
    text = (text or "").strip()
    if not text:
        raise MemoryRecordError("text must not be empty")
    if not source_event_ids:
        raise MemoryRecordError("a memory record needs at least one source event (provenance)")
    missing = sorted(set(source_event_ids) - set(events_by_id(home, set(source_event_ids))))
    if missing:
        raise MemoryRecordError(f"source event(s) not found locally (provenance must be real): {', '.join(missing)}")
    valid_from = valid_from or _now()
    _parse_time(valid_from)
    if valid_until:
        if _parse_time(valid_until) <= _parse_time(valid_from):
            raise MemoryRecordError("valid_until must be after valid_from")

    note = ""
    if record_type == "preference" and statement == "inferred":
        sessions = _sessions_of(home, source_event_ids)
        if len(sessions) < MIN_SESSIONS_FOR_INFERRED_PREFERENCE:
            record_type = "event"
            note = (f"an inferred preference needs evidence from at least {MIN_SESSIONS_FOR_INFERRED_PREFERENCE} sessions "
                    f"(found {len(sessions)}); stored as an event, not a stable preference")

    existing = current_records(home, scope=scope, include_expired=True)
    same_type = [r for r in existing if r.record_type == record_type]
    cand_norm = _norm(text)

    # 1. identical statement
    for r in same_type:
        if _norm(r.text) == cand_norm:
            new_evidence = set(source_event_ids) - set(r.source_event_ids)
            stronger = statement == "explicit" and r.statement == "inferred"
            if not new_evidence and not stronger:
                return Reconciliation("skip_duplicate", None, [r.derived_id], note or "identical statement, no new evidence")
            merged_statement = "explicit" if (statement == "explicit" or r.statement == "explicit") else "inferred"
            content = _content(record_type, r.text, scope, merged_statement, r.key or key, r.topic or topic, r.valid_from, r.valid_until or valid_until)
            rec = _write(home, record_type, content, set(r.source_event_ids) | set(source_event_ids), derivation_method, derivation_tool, r.derived_id)
            return Reconciliation("update_evidence", rec, [r.derived_id], note or "same statement; evidence added" + ("; now explicit" if stronger else ""))

    # 2. same key, different statement
    if key:
        clashing = [r for r in same_type if r.key == key]
        if clashing:
            old = clashing[-1]
            cand_time, old_time = _parse_time(valid_from), _parse_time(old.valid_from)
            candidate_wins = (statement == "explicit" and old.statement == "inferred") or (
                statement == old.statement and cand_time > old_time
            )
            content = _content(record_type, text, scope, statement, key, topic, valid_from, valid_until)
            if candidate_wins:
                rec = _write(home, record_type, content, source_event_ids, derivation_method, derivation_tool, old.derived_id)
                return Reconciliation("supersede", rec, [old.derived_id], note or "replaces the older statement for this key; the old record is kept as history")
            rec = _write(home, record_type, content, source_event_ids, derivation_method, derivation_tool, None)
            for other in clashing:
                record_relationship(
                    home, rec.derived_id, "derived", other.derived_id, "derived", "contradicts",
                    reason=f"same key '{key}' in scope '{scope}' with a different statement; neither is authoritative",
                    derivation_method="heuristic", derivation_version="memory-v1",
                )
            return Reconciliation("contradict", rec, [o.derived_id for o in clashing], note or "conflicts with an existing record for this key; both remain current until a human retires one")

    # 3. near-duplicate (only when no key is given: keyed records are slots, not prose)
    if not key:
        similar = [r for r in same_type if not r.key and _jaccard(r.text, text) >= MERGE_SIMILARITY]
        if similar:
            old = max(similar, key=lambda r: _jaccard(r.text, text))
            keep = text if len(text) >= len(old.text) else old.text
            merged_statement = "explicit" if "explicit" in (statement, old.statement) else "inferred"
            content = _content(record_type, keep, scope, merged_statement, None, topic or old.topic, old.valid_from, old.valid_until or valid_until)
            rec = _write(home, record_type, content, set(old.source_event_ids) | set(source_event_ids), derivation_method, derivation_tool, old.derived_id)
            return Reconciliation("merge", rec, [old.derived_id], note or "merged a near-duplicate (the longer wording is kept)")

    content = _content(record_type, text, scope, statement, key, topic, valid_from, valid_until)
    rec = _write(home, record_type, content, source_event_ids, derivation_method, derivation_tool, None)
    return Reconciliation("store", rec, [], note)


def retire_record(home: Optional[Path], record_id: str, reason: str) -> MemoryRecord:
    """Take a record out of the current set (resolving a contradiction, or removing a wrong one).

    Writes a new 'retired' record that supersedes the target; the target stays as history.
    """
    home = home or napmem_home()
    target = next((r for r in current_records(home, include_expired=True) if r.derived_id == record_id), None)
    if target is None:
        raise MemoryRecordError(f"no current memory record {record_id!r}")
    content = _content(target.record_type, target.text, target.scope, target.statement, target.key, target.topic,
                       target.valid_from, target.valid_until, {"retired": True, "retired_reason": reason})
    rec = record_node(
        home, episode_id=None, node_type=target.record_type, content=content, source_event_ids=list(target.source_event_ids),
        derivation_method="manual", derivation_version="memory-v1", supersedes=record_id,
    )
    view = _view(rec)
    assert view is not None
    return view


def unresolved_contradictions(home: Optional[Path] = None, scope: Optional[str] = None) -> list[tuple[MemoryRecord, MemoryRecord]]:
    """``contradicts`` pairs where both records are still current."""
    home = home or napmem_home()
    current = {r.derived_id: r for r in current_records(home, scope=scope, include_expired=True)}
    out = []
    for rec in iter_all_derived(home):
        if rec.derived_type == DerivedKind.RELATIONSHIP and rec.content.get("relationship_type") == "contradicts":
            a, b = current.get(rec.content.get("from_id")), current.get(rec.content.get("to_id"))
            if a and b:
                out.append((a, b))
    return out


# ── scoped profiles ─────────────────────────────────────────────────────────


def _entry(r: MemoryRecord) -> dict:
    return {"id": r.derived_id, "type": r.record_type, "text": r.text, "statement": r.statement,
            "key": r.key, "valid_from": r.valid_from, "evidence": list(r.source_event_ids)}


def _current_singleton(home: Path, node_type: str, match: dict) -> Optional[DerivedRecord]:
    records, superseded = _all(home)
    found = [r for r in records if r.derived_type == DerivedKind.NODE and r.content.get("node_type") == node_type
             and r.derived_id not in superseded and not r.content.get("retired")
             and all(r.content.get(k) == v for k, v in match.items())]
    return max(found, key=lambda r: (r.produced_at, r.derived_id)) if found else None


def profile_content(home: Optional[Path], scope: str, max_entries: int = 60, include_sensitive: bool = False) -> tuple[dict, list[MemoryRecord]]:
    """The profile for a scope, computed from the current records. Pure: writes nothing."""
    home = home or napmem_home()
    check_scope(scope)
    order = {t: i for i, t in enumerate(PROFILE_TYPES)}
    recs = [r for r in current_records(home, scope=scope) if r.record_type in order
            and (include_sensitive or r.classification not in ("sensitive", "excluded"))]
    recs.sort(key=lambda r: (order[r.record_type], r.key or "", _norm(r.text), r.derived_id))
    chosen = recs[:max_entries]
    entries = [_entry(r) for r in chosen]
    ids = {e["id"] for e in entries}
    clashes = sorted([sorted([a.derived_id, b.derived_id]) for a, b in unresolved_contradictions(home, scope) if a.derived_id in ids and b.derived_id in ids])
    return {"scope": scope, "entries": entries, "contradictions": clashes, "truncated": len(recs) > max_entries}, chosen


def build_profile(home: Optional[Path], scope: str, max_entries: int = 60) -> tuple[DerivedRecord, bool]:
    """Persist a scope's profile as a versioned derived record.

    Deterministic and idempotent: if the entries are unchanged since the current profile, nothing
    is written. A changed profile is a NEW record superseding the old one (profiles are versioned).
    Contradictions are listed, never resolved.
    """
    home = home or napmem_home()
    content, recs = profile_content(home, scope, max_entries, include_sensitive=True)
    recs = recs[:max_entries]
    entries = content["entries"]
    existing = _current_singleton(home, "profile", {"scope": scope})
    if existing is not None and {k: existing.content.get(k) for k in content} == content:
        return existing, False
    rec = record_node(
        home, episode_id=None, node_type="profile", content=content,
        source_event_ids=sorted({s for r in recs for s in r.source_event_ids}),
        source_derived_ids=[e["id"] for e in entries], derivation_method="heuristic", derivation_version="memory-v1",
        supersedes=existing.derived_id if existing else None,
    )
    return rec, True


# ── topic tracks ────────────────────────────────────────────────────────────


def topic_content(home: Optional[Path], topic: str, include_sensitive: bool = False) -> Optional[dict]:
    """The timeline of records tagged ``topic`` (history included), or None. Pure: writes nothing."""
    home = home or napmem_home()
    topic = (topic or "").strip()
    if not topic:
        raise MemoryRecordError("topic must not be empty")
    records, superseded = _all(home)
    timeline = []
    for rec in records:
        v = _view(rec)
        if v is None or v.topic != topic or (not include_sensitive and v.classification in ("sensitive", "excluded")):
            continue
        timeline.append({"id": v.derived_id, "type": v.record_type, "text": v.text, "scope": v.scope, "statement": v.statement,
                         "valid_from": v.valid_from, "current": v.derived_id not in superseded and not rec.content.get("retired"),
                         "retired": bool(rec.content.get("retired")), "supersedes": v.supersedes})
    if not timeline:
        return None
    timeline.sort(key=lambda e: (e["valid_from"], e["id"]))
    return {"topic": topic, "timeline": timeline}


def list_topic_names(home: Optional[Path] = None, include_sensitive: bool = False) -> dict[str, int]:
    """Topic name -> number of current records tagged with it."""
    out: dict[str, int] = {}
    for r in current_records(home):
        if r.topic and (include_sensitive or r.classification not in ("sensitive", "excluded")):
            out[r.topic] = out.get(r.topic, 0) + 1
    return dict(sorted(out.items()))


def update_topic_track(home: Optional[Path], topic: str) -> tuple[Optional[DerivedRecord], bool]:
    """Persist a topic track: a versioned, source-linked timeline of the records tagged ``topic``.

    Spans scopes and sessions (the "long-running subject" tier). History is included: superseded
    records appear as earlier steps, so a reader sees how the subject changed, not just where it ended.
    """
    home = home or napmem_home()
    content = topic_content(home, topic, include_sensitive=True)
    if content is None:
        return None, False
    topic = content["topic"]
    timeline = content["timeline"]
    records, _ = _all(home)
    existing = _current_singleton(home, "topic_track", {"topic": topic})
    if existing is not None and {k: existing.content.get(k) for k in content} == content:
        return existing, False
    rec = record_node(
        home, episode_id=None, node_type="topic_track", content=content,
        source_event_ids=sorted({s for r in records if (v := _view(r)) and v.topic == topic for s in r.source_event_ids}),
        source_derived_ids=[e["id"] for e in timeline], derivation_method="heuristic", derivation_version="memory-v1",
        supersedes=existing.derived_id if existing else None,
    )
    return rec, True


# ── problem queue (reviewable; never applied automatically) ─────────────────


def report_problem(home: Optional[Path], record_id: str, kind: str, note: str = "", reporter: str = "human") -> DerivedRecord:
    """Flag a memory record as wrong/outdated/duplicate/...; a human reviews the queue.

    This is the "report_memory_problem" of AGENTS.md. It only writes a queue entry; it never
    changes or retires the record. Deliberately NOT exposed through the read-only MCP server.
    """
    home = home or napmem_home()
    if kind not in PROBLEM_KINDS:
        raise MemoryRecordError(f"kind must be one of {', '.join(PROBLEM_KINDS)}")
    if reporter not in ("human", "model"):
        raise MemoryRecordError("reporter must be 'human' or 'model'")
    known = {r.derived_id: r for r in iter_all_derived(home)}
    if record_id not in known:
        raise MemoryRecordError(f"no derived record {record_id!r}")
    content = {"record_id": record_id, "kind": kind, "note": note, "reporter": reporter, "status": "open"}
    return record_node(
        home, episode_id=None, node_type="memory_problem", content=content, source_derived_ids=[record_id],
        derivation_method="model" if reporter == "model" else "manual", derivation_version="memory-v1",
    )


def list_problems(home: Optional[Path] = None, open_only: bool = True) -> list[DerivedRecord]:
    home = home or napmem_home()
    records, superseded = _all(home)
    out = [r for r in records if r.derived_type == DerivedKind.NODE and r.content.get("node_type") == "memory_problem"
           and r.derived_id not in superseded and (not open_only or r.content.get("status") == "open")]
    return sorted(out, key=lambda r: (r.produced_at, r.derived_id))


def resolve_problem(home: Optional[Path], problem_id: str, resolution: str) -> DerivedRecord:
    home = home or napmem_home()
    problem = next((p for p in list_problems(home) if p.derived_id == problem_id), None)
    if problem is None:
        raise MemoryRecordError(f"no open problem {problem_id!r}")
    content = {**problem.content, "status": "resolved", "resolution": resolution}
    return record_node(
        home, episode_id=None, node_type="memory_problem", content=content,
        source_derived_ids=list(problem.source_derived_ids), derivation_method="manual",
        derivation_version="memory-v1", supersedes=problem_id,
    )
