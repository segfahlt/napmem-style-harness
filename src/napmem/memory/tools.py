"""Read-only memory navigation tools, independent of any harness.

Every function returns plain JSON-serializable dicts, bounded in size and
linked back to evidence, so a thin adapter (CLI, MCP server, an OpenHands tool,
a DSH plugin) can expose them unchanged. They implement the agent-facing tool
list from AGENTS.md ("small and read-only"):

=======================  =====================================================
``search_evidence``      BM25 search over raw events (messages, tool results)
``get_evidence``         one raw event in full (bounded), with citing records
``search_records``       search derived records (nodes, relationships, episodes)
``get_records``          derived records by id, with provenance and edges
``list_episodes``        recent episodes (the closest thing to a topic track)
``read_episode``         an episode with its nodes and relationships
``follow_relations``     walk typed edges (corrects, supersedes, ...) from a record
``list_memory_records``  current atomic memory records (facts, preferences, ...), by scope/type
``get_profile``          a scope's compact, source-linked profile (computed, nothing written)
``list_topics``          topics (long-running subjects) with how many current records each has
``read_topic``           a topic's timeline, history included
=======================  =====================================================

Safety properties:

* **Read-only.** Nothing here writes to raw or derived stores; the index is
  refreshed from them and may be deleted at any time.
* **Scope/sensitivity.** Events and records classified ``sensitive`` or
  ``excluded`` are invisible unless ``include_sensitive=True`` (a local/CLI
  switch; the MCP server never exposes it).
* **Scrubbed output.** Everything returned passes through the secret scrubber,
  because events imported or pulled from another runtime were never scrubbed
  locally and tool output leaves for a model.
* **Bounded.** Result counts, snippet and artifact lengths are capped.
* **Model output is marked.** Records carry ``derivation_method``; a
  ``"model"`` record is a proposal, not verified truth, and cites events you can
  open with ``get_evidence``.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Optional

from napmem.artifacts.render import is_textual, normalize_content_type, render_artifact_text
from napmem.artifacts.store import ArtifactStore
from napmem.config import artifacts_root, napmem_home
from napmem.events.scrubber import scrub_value
from napmem.memory import records as mem
from napmem.memory.index import MemoryIndex, blocked_clause

MAX_LIMIT = 50
DEFAULT_LIMIT = 10
SNIPPET_NOTE = "snippet shows the matching region; open the id for the full record"
MAX_ARTIFACT_CHARS = 8_000
MAX_GET_RECORDS = 20
MAX_EDGES = 200
MAX_DEPTH = 3


def _limit(limit: int) -> int:
    return max(1, min(int(limit), MAX_LIMIT))


def _open(home: Optional[Path]) -> MemoryIndex:
    home = home or napmem_home()
    index = MemoryIndex(home)
    index.refresh()
    return index


def _safe(value: Any, home: Path) -> Any:
    return scrub_value(value, "memory-tool", home)


def _event_row(row: Any) -> dict[str, Any]:
    return {
        "event_id": row["event_id"],
        "event_type": row["event_type"],
        "session_id": row["session_id"],
        "device_id": row["device_id"],
        "seq": row["seq"],
        "observed_at": row["observed_at"],
        "source_harness": row["source_harness"],
    }


def search_evidence(
    query: str,
    limit: int = DEFAULT_LIMIT,
    session_id: Optional[str] = None,
    event_type: Optional[str] = None,
    device_id: Optional[str] = None,
    include_sensitive: bool = False,
    home: Optional[Path] = None,
) -> dict[str, Any]:
    """Search raw captured events by keyword. Returns ranked hits with snippets."""
    home = home or napmem_home()
    where, params = blocked_clause("t", include_sensitive)
    filters = [("session_id", session_id), ("event_type", event_type), ("device_id", device_id)]
    for column, value in filters:
        if value is not None:
            where += f" AND t.{column} = ?"
            params = (*params, value)
    with _open(home) as index:
        rows = index.search("evidence", query, limit=_limit(limit), where=where, params=params)
    hits = [{**_event_row(r), "snippet": r["snippet"], "has_artifact": bool(r["has_artifact"])} for r in rows]
    return _safe({"query": query, "count": len(hits), "hits": hits, "note": SNIPPET_NOTE}, home)


def get_evidence(
    event_id: str,
    max_artifact_chars: int = MAX_ARTIFACT_CHARS,
    include_sensitive: bool = False,
    home: Optional[Path] = None,
) -> dict[str, Any]:
    """One raw event in full, its (bounded) text artifact, and the derived records citing it."""
    home = home or napmem_home()
    from napmem.query import events_by_id

    with _open(home) as index:
        row = index.db.execute("SELECT * FROM evidence WHERE event_id = ?", (event_id,)).fetchone()
        if row is None:
            return {"error": f"no event {event_id!r}"}
        if not include_sensitive and row["classification"] in ("sensitive", "excluded"):
            return {"error": f"event {event_id!r} is classified {row['classification']!r} and withheld"}
        r_where, r_params = blocked_clause("r", include_sensitive)
        citing = [
            r["derived_id"]
            for r in index.db.execute(
                "SELECT s.derived_id FROM record_sources s JOIN records r ON r.derived_id = s.derived_id"
                " WHERE s.source_id = ? AND r.superseded = 0 AND r.retired = 0" + r_where + " ORDER BY r.produced_at LIMIT 50",
                (event_id, *r_params),
            )
        ]
    event = events_by_id(home, {event_id}).get(event_id)
    if event is None:
        return {"error": f"event {event_id!r} is indexed but no longer in the raw store"}
    result: dict[str, Any] = {
        "event": event.model_dump(mode="json", exclude={"integrity_hash"}),
        "cited_by_records": citing,
    }
    ref = event.artifact_ref
    if ref is not None and is_textual(ref.content_type):
        cap = max(0, min(int(max_artifact_chars), MAX_ARTIFACT_CHARS))
        try:
            text = render_artifact_text(normalize_content_type(ref.content_type), ArtifactStore(artifacts_root(home)).get(ref.sha256))
            result["artifact_text"] = text[:cap]
            result["artifact_truncated"] = len(text) > cap
        except Exception:
            result["artifact_text"] = None
            result["artifact_note"] = "artifact not stored on this machine"
    return _safe(result, home)


def _record_row(r: Any) -> dict[str, Any]:
    return {
        "derived_id": r["derived_id"],
        "type": r["derived_type"],
        "node_type": r["node_type"],
        "episode_id": r["episode_id"],
        "produced_at": r["produced_at"],
        "derivation_method": r["derivation_method"],
        "superseded": bool(r["superseded"]),
    }


def search_records(
    query: str,
    limit: int = DEFAULT_LIMIT,
    record_type: Optional[str] = None,
    include_superseded: bool = False,
    include_sensitive: bool = False,
    home: Optional[Path] = None,
) -> dict[str, Any]:
    """Search derived records (episodes, nodes, relationships) by keyword."""
    home = home or napmem_home()
    where, params = blocked_clause("t", include_sensitive)
    if record_type is not None:
        where += " AND t.derived_type = ?"
        params = (*params, record_type)
    if not include_superseded:
        where += " AND t.superseded = 0 AND t.retired = 0"
    with _open(home) as index:
        rows = index.search("records", query, limit=_limit(limit), where=where, params=params)
    hits = [{**_record_row(r), "snippet": r["snippet"]} for r in rows]
    return _safe({"query": query, "count": len(hits), "hits": hits, "note": SNIPPET_NOTE}, home)


def _load_records(home: Path, ids: set[str]) -> dict[str, Any]:
    from napmem.derived.query import iter_all_derived

    found: dict[str, Any] = {}
    for rec in iter_all_derived(home):
        if rec.derived_id in ids:
            found[rec.derived_id] = rec
            if len(found) == len(ids):
                break
    return found


def get_records(
    ids: list[str],
    include_sensitive: bool = False,
    home: Optional[Path] = None,
) -> dict[str, Any]:
    """Derived records by id with provenance (cited events), supersession and edges."""
    home = home or napmem_home()
    ids = list(dict.fromkeys(ids))[:MAX_GET_RECORDS]
    records = _load_records(home, set(ids))
    out: list[dict[str, Any]] = []
    with _open(home) as index:
        for rid in ids:
            rec = records.get(rid)
            if rec is None:
                out.append({"derived_id": rid, "error": "not found"})
                continue
            if not include_sensitive and rec.classification.value in ("sensitive", "excluded"):
                out.append({"derived_id": rid, "error": f"classified {rec.classification.value!r} and withheld"})
                continue
            r_where, r_params = blocked_clause("r", include_sensitive)
            newer = index.db.execute(
                "SELECT r.derived_id FROM records r WHERE r.supersedes = ?" + r_where,
                (rid, *r_params),
            ).fetchone()
            edges = index.db.execute(
                "SELECT e.derived_id, e.relationship_type, e.from_id, e.to_id"
                " FROM edges e JOIN records r ON r.derived_id = e.derived_id"
                " WHERE (e.from_id = ? OR e.to_id = ?) AND r.superseded = 0 AND r.retired = 0" + r_where + " LIMIT 50",
                (rid, rid, *r_params),
            ).fetchall()
            out.append(
                {
                    "derived_id": rid,
                    "type": rec.derived_type.value,
                    "episode_id": rec.episode_id,
                    "produced_at": rec.produced_at.isoformat(),
                    "content": rec.content,
                    "derivation_method": rec.derivation_method,
                    "derivation_tool": rec.derivation_tool,
                    "source_event_ids": rec.source_event_ids,
                    "source_derived_ids": rec.source_derived_ids,
                    "supersedes": rec.supersedes,
                    "superseded_by": newer["derived_id"] if newer else None,
                    "edges": [dict(e) for e in edges],
                    "verification": "model proposal: check cited events" if rec.derivation_method == "model" else rec.derivation_method,
                }
            )
    return _safe({"count": len(out), "records": out}, home)


def list_episodes(
    limit: int = DEFAULT_LIMIT,
    include_sensitive: bool = False,
    home: Optional[Path] = None,
) -> dict[str, Any]:
    """Most recent (non-superseded) episodes with how many nodes/edges each has."""
    home = home or napmem_home()
    where, params = blocked_clause("r", include_sensitive)
    m_where, m_params = blocked_clause("m", include_sensitive)
    with _open(home) as index:
        rows = index.db.execute(
            "SELECT r.*, (SELECT COUNT(*) FROM records m WHERE m.episode_id = r.derived_id AND m.derived_type='node' AND m.superseded = 0 AND m.retired = 0" + m_where + ") AS nodes,"
            " (SELECT COUNT(*) FROM records m WHERE m.episode_id = r.derived_id AND m.derived_type='relationship' AND m.superseded = 0 AND m.retired = 0" + m_where + ") AS edges,"
            " (SELECT COUNT(*) FROM record_sources s WHERE s.derived_id = r.derived_id AND s.source_kind='event') AS events"
            " FROM records r WHERE r.derived_type='episode' AND r.superseded = 0 AND r.retired = 0" + where +
            " ORDER BY r.produced_at DESC LIMIT ?",
            [*m_params, *m_params, *params, _limit(limit)],
        ).fetchall()
    episodes = [{**_record_row(r), "nodes": r["nodes"], "relationships": r["edges"], "events": r["events"]} for r in rows]
    return _safe({"count": len(episodes), "episodes": episodes}, home)


def read_episode(
    episode_id: str,
    include_sensitive: bool = False,
    home: Optional[Path] = None,
) -> dict[str, Any]:
    """An episode with its nodes and relationships (bounded) -- start of a drill-down."""
    home = home or napmem_home()
    with _open(home) as index:
        head = index.db.execute("SELECT * FROM records WHERE derived_id = ? AND derived_type='episode'", (episode_id,)).fetchone()
        if head is None:
            return {"error": f"no episode {episode_id!r}"}
        if not include_sensitive and head["classification"] in ("sensitive", "excluded"):
            return {"error": f"episode {episode_id!r} is classified {head['classification']!r} and withheld"}
        member_ids = [
            r["derived_id"]
            for r in index.db.execute(
                "SELECT derived_id FROM records WHERE episode_id = ? AND superseded = 0 AND retired = 0 ORDER BY produced_at LIMIT 200",
                (episode_id,),
            )
        ]
        event_ids = [r["source_id"] for r in index.db.execute(
            "SELECT source_id FROM record_sources WHERE derived_id = ? AND source_kind='event' LIMIT 500", (episode_id,))]
    members = _load_records(home, set(member_ids))
    nodes, edges = [], []
    for mid in member_ids:
        rec = members.get(mid)
        if rec is None or (not include_sensitive and rec.classification.value in ("sensitive", "excluded")):
            continue
        if rec.derived_type.value == "node":
            nodes.append({"derived_id": mid, "node_type": rec.content.get("node_type"), "text": rec.content.get("text"),
                          "derivation_method": rec.derivation_method, "source_event_ids": rec.source_event_ids})
        elif rec.derived_type.value == "relationship":
            c = rec.content
            edges.append({"derived_id": mid, "type": c.get("relationship_type"), "from": c.get("from_id"),
                          "to": c.get("to_id"), "reason": c.get("reason"), "derivation_method": rec.derivation_method})
    return _safe({"episode": _record_row(head), "event_ids": event_ids, "nodes": nodes, "relationships": edges}, home)


def follow_relations(
    record_id: str,
    depth: int = 1,
    direction: str = "both",
    include_sensitive: bool = False,
    home: Optional[Path] = None,
) -> dict[str, Any]:
    """Walk typed edges (corrects, supersedes, contradicts, ...) outward from a record or event id."""
    home = home or napmem_home()
    if direction not in ("out", "in", "both"):
        return {"error": "direction must be 'out', 'in' or 'both'"}
    depth = max(1, min(int(depth), MAX_DEPTH))
    seen_nodes = {record_id}
    seen_edges: dict[str, dict[str, Any]] = {}
    frontier = deque([(record_id, 0)])
    with _open(home) as index:
        def _is_blocked(node_id: str) -> bool:
            if include_sensitive:
                return False
            r_row = index.db.execute("SELECT classification FROM records WHERE derived_id = ?", (node_id,)).fetchone()
            if r_row is not None and r_row["classification"] in ("sensitive", "excluded"):
                return True
            e_row = index.db.execute("SELECT classification FROM evidence WHERE event_id = ?", (node_id,)).fetchone()
            return e_row is not None and e_row["classification"] in ("sensitive", "excluded")

        if _is_blocked(record_id):
            return {"error": f"record {record_id!r} is classified sensitive/excluded and withheld"}
        while frontier and len(seen_edges) < MAX_EDGES:
            current, level = frontier.popleft()
            if level >= depth:
                continue
            clauses = []
            if direction in ("out", "both"):
                clauses.append("from_id = ?")
            if direction in ("in", "both"):
                clauses.append("to_id = ?")
            sql = (
                "SELECT e.*, r.classification FROM edges e JOIN records r ON r.derived_id = e.derived_id"
                " WHERE (" + " OR ".join(clauses) + ") AND r.superseded = 0 AND r.retired = 0"
            )
            for row in index.db.execute(sql, [current] * len(clauses)).fetchall():
                if not include_sensitive and row["classification"] in ("sensitive", "excluded"):
                    continue
                if _is_blocked(row["from_id"]) or _is_blocked(row["to_id"]):
                    continue
                if row["derived_id"] in seen_edges:
                    continue
                seen_edges[row["derived_id"]] = {
                    "derived_id": row["derived_id"], "type": row["relationship_type"],
                    "from": row["from_id"], "from_kind": row["from_kind"], "to": row["to_id"], "to_kind": row["to_kind"],
                }
                for other in (row["from_id"], row["to_id"]):
                    if other not in seen_nodes:
                        seen_nodes.add(other)
                        frontier.append((other, level + 1))
                if len(seen_edges) >= MAX_EDGES:
                    break
    return _safe(
        {"start": record_id, "depth": depth, "direction": direction, "edges": list(seen_edges.values()),
         "reached": sorted(seen_nodes - {record_id}), "truncated": len(seen_edges) >= MAX_EDGES},
        home,
    )


def list_memory_records(
    scope: Optional[str] = None,
    record_type: Optional[str] = None,
    limit: int = DEFAULT_LIMIT,
    include_sensitive: bool = False,
    home: Optional[Path] = None,
) -> dict[str, Any]:
    """Current atomic memory records (nothing supersedes them), with provenance and statement kind."""
    home = home or napmem_home()
    try:
        if scope is not None:
            mem.check_scope(scope)
        if record_type is not None and record_type not in mem.RECORD_TYPES:
            return {"error": f"record_type must be one of {', '.join(mem.RECORD_TYPES)}"}
    except mem.MemoryRecordError as exc:
        return {"error": str(exc)}
    recs = [r for r in mem.current_records(home, scope=scope, record_type=record_type)
            if include_sensitive or r.classification not in ("sensitive", "excluded")]
    shown = [{"derived_id": r.derived_id, "type": r.record_type, "scope": r.scope, "text": r.text, "statement": r.statement,
              "key": r.key, "topic": r.topic, "valid_from": r.valid_from, "valid_until": r.valid_until,
              "evidence": list(r.source_event_ids), "derivation_method": r.derivation_method} for r in recs[: _limit(limit)]]
    return _safe({"count": len(shown), "total": len(recs), "records": shown}, home)


def get_profile(scope: str, include_sensitive: bool = False, home: Optional[Path] = None) -> dict[str, Any]:
    """A scope's profile: its current facts/preferences/instructions/constraints/goals/decisions with
    evidence ids, plus any unresolved contradictions. Computed on demand; writes nothing."""
    home = home or napmem_home()
    try:
        content, _ = mem.profile_content(home, scope, include_sensitive=include_sensitive)
    except mem.MemoryRecordError as exc:
        return {"error": str(exc)}
    return _safe({"profile": content}, home)


def list_topics(include_sensitive: bool = False, home: Optional[Path] = None) -> dict[str, Any]:
    """Topics (long-running subjects spanning sessions) with the number of current records in each."""
    home = home or napmem_home()
    names = mem.list_topic_names(home, include_sensitive=include_sensitive)
    return _safe({"count": len(names), "topics": [{"topic": t, "current_records": n} for t, n in names.items()]}, home)


def read_topic(topic: str, include_sensitive: bool = False, home: Optional[Path] = None) -> dict[str, Any]:
    """A topic's timeline, history included (superseded steps are marked ``current: false``)."""
    home = home or napmem_home()
    try:
        content = mem.topic_content(home, topic, include_sensitive=include_sensitive)
    except mem.MemoryRecordError as exc:
        return {"error": str(exc)}
    if content is None:
        return {"error": f"no records tagged with topic {topic!r}"}
    return _safe({"track": content}, home)


TOOL_FUNCTIONS = {
    f.__name__: f
    for f in (search_evidence, get_evidence, search_records, get_records, list_episodes, read_episode, follow_relations,
              list_memory_records, get_profile, list_topics, read_topic)
}
