"""A rebuildable SQLite (FTS5) search index over raw events and derived records.

This is a **derived, disposable** structure (NapMemCaptureRedesign.md: indexes
are derived products, rebuildable from canonical data; nothing reads raw
history through it). Delete ``index/v1/memory.sqlite`` at any time and
:meth:`MemoryIndex.refresh` rebuilds it from ``events/v1`` + ``derived/v1`` +
``artifacts/v1``.

Search is lexical (BM25 via FTS5, Porter stemming). Embeddings are deliberately
not part of this: see ADR 0003 -- add them only if evaluations show keyword
search missing what matters.

Refresh is incremental: closed ``.zst`` segments are immutable and recorded by
path+size once indexed; ``.part`` segments are re-read each time and de-duplicated
by ``event_id``. Events whose integrity hash does not verify are not indexed.

The index is SQLite, which has no ``COMMENT ON``; the table ``data_dictionary``
inside the database documents every table and column instead.
"""

from __future__ import annotations

import os
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

from napmem.artifacts.render import is_textual, normalize_content_type, render_artifact_text
from napmem.artifacts.store import ArtifactStore
from napmem.config import artifacts_root, memory_index_file
from napmem.osutil import chmod_private
from napmem.derived.query import iter_all_derived
from napmem.derived.record import DerivedKind, DerivedRecord
from napmem.events.envelope import DataClassification, EventEnvelope
from napmem.query import iter_segment_files, read_events_from_file

SCHEMA_VERSION = 1
MAX_ARTIFACT_INDEX_CHARS = 20_000

_BLOCKED = (DataClassification.SENSITIVE.value, DataClassification.EXCLUDED.value)
_WORD_RE = re.compile(r"\w+", re.UNICODE)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS indexed_segments (
    path TEXT PRIMARY KEY, size INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS evidence (
    event_id TEXT PRIMARY KEY, device_id TEXT NOT NULL, session_id TEXT NOT NULL,
    seq INTEGER NOT NULL, event_type TEXT NOT NULL, observed_at TEXT NOT NULL,
    classification TEXT NOT NULL, source_harness TEXT NOT NULL,
    has_artifact INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS evidence_session ON evidence(session_id, observed_at);
CREATE VIRTUAL TABLE IF NOT EXISTS evidence_fts USING fts5(
    event_id UNINDEXED, body, tokenize = 'porter unicode61'
);
CREATE TABLE IF NOT EXISTS records (
    derived_id TEXT PRIMARY KEY, derived_type TEXT NOT NULL, node_type TEXT,
    episode_id TEXT, produced_at TEXT NOT NULL, classification TEXT NOT NULL,
    derivation_method TEXT NOT NULL, supersedes TEXT, superseded INTEGER NOT NULL DEFAULT 0,
    retired INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS records_episode ON records(episode_id);
CREATE VIRTUAL TABLE IF NOT EXISTS records_fts USING fts5(
    derived_id UNINDEXED, body, tokenize = 'porter unicode61'
);
CREATE TABLE IF NOT EXISTS record_sources (
    derived_id TEXT NOT NULL, source_id TEXT NOT NULL, source_kind TEXT NOT NULL,
    PRIMARY KEY (derived_id, source_id)
);
CREATE INDEX IF NOT EXISTS record_sources_source ON record_sources(source_id);
CREATE TABLE IF NOT EXISTS edges (
    derived_id TEXT PRIMARY KEY, relationship_type TEXT NOT NULL,
    from_id TEXT NOT NULL, from_kind TEXT NOT NULL, to_id TEXT NOT NULL, to_kind TEXT NOT NULL,
    episode_id TEXT
);
CREATE INDEX IF NOT EXISTS edges_from ON edges(from_id);
CREATE INDEX IF NOT EXISTS edges_to ON edges(to_id);
CREATE TABLE IF NOT EXISTS data_dictionary (
    object_name TEXT NOT NULL, column_name TEXT NOT NULL, description TEXT NOT NULL,
    PRIMARY KEY (object_name, column_name)
);
"""

# (object, column or '', description). '' column = the table itself.
_DICTIONARY: list[tuple[str, str, str]] = [
    ("meta", "", "Index bookkeeping (schema version). Never holds captured content."),
    ("meta", "key", "Setting name, e.g. schema_version."),
    ("meta", "value", "Setting value as text."),
    ("indexed_segments", "", "Closed (immutable) raw-event segment files already indexed, so refresh skips them."),
    ("indexed_segments", "path", "Segment path relative to events/v1."),
    ("indexed_segments", "size", "Segment size in bytes when it was indexed; a different size means re-read."),
    ("evidence", "", "One row per raw captured event (the authoritative record stays in events/v1; this is a lookup copy of its metadata)."),
    ("evidence", "event_id", "Event ULID (primary key; de-duplicates the same event arriving from several segments or devices)."),
    ("evidence", "device_id", "Random id of the installation that captured the event."),
    ("evidence", "session_id", "Capture session the event belongs to."),
    ("evidence", "seq", "Per-device monotonic sequence number of the event."),
    ("evidence", "event_type", "Event type, e.g. message.user, tool.completed, decision.made."),
    ("evidence", "observed_at", "UTC time the event was observed, ISO-8601."),
    ("evidence", "classification", "unclassified | sensitive | excluded. sensitive/excluded rows are hidden from tools by default."),
    ("evidence", "source_harness", "Harness that produced the event, e.g. openhands, cfpairagent."),
    ("evidence", "has_artifact", "1 if the event references an artifact (large content stored by hash), else 0."),
    ("evidence_fts", "", "Full-text index (FTS5, Porter stemming) over event type, payload text and textual artifact content (first 20000 chars)."),
    ("evidence_fts", "event_id", "Event ULID the text belongs to (not tokenized)."),
    ("evidence_fts", "body", "Searchable text; derived and rebuildable."),
    ("records", "", "One row per derived record (episode, node, relationship) from derived/v1."),
    ("records", "derived_id", "Derived-record ULID (primary key)."),
    ("records", "derived_type", "episode | node | relationship."),
    ("records", "node_type", "For nodes: open-vocabulary kind (objective, constraint, decision, ...); NULL otherwise."),
    ("records", "episode_id", "Episode the record belongs to; NULL for episodes themselves."),
    ("records", "produced_at", "UTC time the record was produced, ISO-8601."),
    ("records", "classification", "Inherited classification; sensitive/excluded rows are hidden by default."),
    ("records", "derivation_method", "manual | heuristic | model: how the record was produced (model output is a proposal, not verified truth)."),
    ("records", "supersedes", "derived_id of the record this one replaces, or NULL."),
    ("records", "superseded", "1 if a newer record supersedes this one (hidden from search by default), else 0."),
    ("records", "retired", "1 if this record is a retired tombstone or confirmation marker, else 0."),
    ("records_fts", "", "Full-text index over derived-record content; derived and rebuildable."),
    ("records_fts", "derived_id", "Derived-record ULID the text belongs to (not tokenized)."),
    ("records_fts", "body", "Searchable text built from node type/text, relationship type/reason, episode note."),
    ("record_sources", "", "Provenance links: which raw events / derived records each derived record cites."),
    ("record_sources", "derived_id", "The citing derived record."),
    ("record_sources", "source_id", "Id of the cited event or derived record."),
    ("record_sources", "source_kind", "event | derived."),
    ("edges", "", "Relationship records flattened for graph traversal."),
    ("edges", "derived_id", "The relationship record's id (primary key)."),
    ("edges", "relationship_type", "Open-vocabulary edge type (supports, contradicts, corrects, supersedes, ...)."),
    ("edges", "from_id", "Source endpoint id."),
    ("edges", "from_kind", "event | derived: what from_id refers to."),
    ("edges", "to_id", "Target endpoint id."),
    ("edges", "to_kind", "event | derived: what to_id refers to."),
    ("edges", "episode_id", "Episode the edge was recorded in, if any."),
    ("data_dictionary", "", "This table: describes every other table and column in the index."),
    ("data_dictionary", "object_name", "Table name."),
    ("data_dictionary", "column_name", "Column name; empty string describes the table itself."),
    ("data_dictionary", "description", "Meaning, allowed values and NULL semantics."),
]


@dataclass
class RefreshStats:
    segments_scanned: int = 0
    events_added: int = 0
    events_skipped_corrupt: int = 0
    records_added: int = 0


def flatten_text(value: Any) -> Iterator[str]:
    """Every string/number inside a JSON-ish value, in order."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, bool) or value is None:
        return
    elif isinstance(value, (int, float)):
        yield str(value)
    elif isinstance(value, dict):
        for item in value.values():
            yield from flatten_text(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from flatten_text(item)


def fts_query(text: str, mode: str = "and") -> Optional[str]:
    """A safe FTS5 query from free text: every word quoted, joined by AND/OR.

    Raw user text can contain FTS syntax (``"``, ``-``, ``:``, ``AND``...) that
    would raise errors or change meaning; quoting each word makes any input a
    plain bag of words.
    """
    words = _WORD_RE.findall(text)[:32]
    if not words:
        return None
    joiner = " OR " if mode == "or" else " "
    return joiner.join('"' + w.replace('"', "") + '"' for w in words)


class MemoryIndex:
    def __init__(self, home: Path):
        self.home = home
        self.path = memory_index_file(home)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        chmod_private(self.path.parent, 0o700)
        fresh = not self.path.exists()
        self.db = sqlite3.connect(self.path, timeout=30)
        self.db.row_factory = sqlite3.Row
        if fresh:
            chmod_private(self.path, 0o600)
        try:
            self.db.execute("PRAGMA journal_mode=WAL")
            self._ensure_schema()
        except BaseException:
            self.db.close()
            raise

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> "MemoryIndex":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _ensure_schema(self) -> None:
        row = None
        try:
            row = self.db.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
        except sqlite3.OperationalError:
            pass
        if row is not None and row["value"] != str(SCHEMA_VERSION):
            raise RuntimeError("memory index has a different schema version; run `napmem memory index --rebuild`")
        if row is not None:
            cols = {r["name"] for r in self.db.execute("PRAGMA table_info(records)")}
            if "retired" in cols:
                return
            with self.db:
                self.db.execute("ALTER TABLE records ADD COLUMN retired INTEGER NOT NULL DEFAULT 0")
                self.db.executemany(
                    "INSERT OR REPLACE INTO data_dictionary(object_name, column_name, description) VALUES (?,?,?)",
                    _DICTIONARY,
                )
            return
        self.db.executescript(_SCHEMA)
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
            self.db.executemany(
                "INSERT OR REPLACE INTO data_dictionary(object_name, column_name, description) VALUES (?,?,?)",
                _DICTIONARY,
            )

    @classmethod
    def rebuild(cls, home: Path) -> "RefreshStats":
        path = memory_index_file(home)
        for suffix in ("", "-wal", "-shm"):
            Path(str(path) + suffix).unlink(missing_ok=True)
        with cls(home) as index:
            return index.refresh()

    # ── refresh ────────────────────────────────────────────────────────────

    def refresh(self) -> RefreshStats:
        stats = RefreshStats()
        artifacts = ArtifactStore(artifacts_root(self.home))
        done = {r["path"]: r["size"] for r in self.db.execute("SELECT path, size FROM indexed_segments")}
        with self.db:
            for path in iter_segment_files(self.home):
                rel = path.relative_to(self.home).as_posix()
                closed = path.name.endswith(".jsonl.zst")
                size = path.stat().st_size
                if closed and done.get(rel) == size:
                    continue
                stats.segments_scanned += 1
                for event in read_events_from_file(path):
                    self._add_event(event, artifacts, stats)
                if closed:
                    self.db.execute("INSERT OR REPLACE INTO indexed_segments(path, size) VALUES (?,?)", (rel, size))
            self._refresh_records(stats)
        return stats

    def _add_event(self, event: EventEnvelope, artifacts: ArtifactStore, stats: RefreshStats) -> None:
        if not event.verify_integrity():
            stats.events_skipped_corrupt += 1
            return
        cur = self.db.execute(
            "INSERT OR IGNORE INTO evidence(event_id, device_id, session_id, seq, event_type, observed_at,"
            " classification, source_harness, has_artifact) VALUES (?,?,?,?,?,?,?,?,?)",
            (
                event.event_id, event.device_id, event.session_id, event.seq, event.event_type.value,
                event.observed_at.isoformat(), event.classification.value, event.source_harness,
                1 if event.artifact_ref is not None else 0,
            ),
        )
        if cur.rowcount == 0:
            return
        parts = [event.event_type.value, *flatten_text(event.payload)]
        ref = event.artifact_ref
        if ref is not None and is_textual(ref.content_type):
            try:
                text = render_artifact_text(normalize_content_type(ref.content_type), artifacts.get(ref.sha256))
                parts.append(text[:MAX_ARTIFACT_INDEX_CHARS])
            except Exception:
                pass  # artifact not stored locally (withheld / not yet pulled)
        self.db.execute("INSERT INTO evidence_fts(event_id, body) VALUES (?,?)", (event.event_id, "\n".join(parts)))
        if event.event_type.value == "data.invalidated":
            for target_id in event.references:
                self.db.execute("UPDATE evidence SET classification = 'excluded' WHERE event_id = ?", (target_id,))
            target_session = event.payload.get("session_id")
            if isinstance(target_session, str) and target_session:
                self.db.execute("UPDATE evidence SET classification = 'excluded' WHERE session_id = ?", (target_session,))
        elif event.event_type.value == "data.eligibility_set":
            new_cls = event.payload.get("classification")
            if new_cls in ("unclassified", "sensitive", "excluded"):
                for target_id in event.references:
                    self.db.execute("UPDATE evidence SET classification = ? WHERE event_id = ?", (new_cls, target_id))
                target_session = event.payload.get("session_id")
                if isinstance(target_session, str) and target_session:
                    self.db.execute("UPDATE evidence SET classification = ? WHERE session_id = ?", (new_cls, target_session))
        stats.events_added += 1

    def _refresh_records(self, stats: RefreshStats) -> None:
        for rec in iter_all_derived(self.home):
            if not rec.verify_integrity():
                continue
            if self._add_record(rec):
                stats.records_added += 1
        # supersession is derived from the records' own `supersedes` links
        self.db.execute(
            "UPDATE records SET superseded = 1 WHERE derived_id IN (SELECT supersedes FROM records WHERE supersedes IS NOT NULL)"
        )

    def _add_record(self, rec: DerivedRecord) -> bool:
        node_type = rec.content.get("node_type") if rec.derived_type == DerivedKind.NODE else None
        is_retired = 1 if rec.content.get("retired") else 0
        cur = self.db.execute(
            "INSERT OR IGNORE INTO records(derived_id, derived_type, node_type, episode_id, produced_at,"
            " classification, derivation_method, supersedes, retired) VALUES (?,?,?,?,?,?,?,?,?)",
            (
                rec.derived_id, rec.derived_type.value, node_type, rec.episode_id,
                rec.produced_at.isoformat(), rec.classification.value, rec.derivation_method, rec.supersedes,
                is_retired,
            ),
        )
        if cur.rowcount == 0:
            return False
        if not is_retired:
            body_parts = [rec.derived_type.value]
            if node_type:
                body_parts.append(str(node_type))
            if rec.derived_type == DerivedKind.RELATIONSHIP:
                body_parts.append(str(rec.content.get("relationship_type", "")))
            body_parts.extend(t for k, t in _content_texts(rec.content))
            self.db.execute("INSERT INTO records_fts(derived_id, body) VALUES (?,?)", (rec.derived_id, "\n".join(body_parts)))
        self.db.executemany(
            "INSERT OR IGNORE INTO record_sources(derived_id, source_id, source_kind) VALUES (?,?,?)",
            [(rec.derived_id, i, "event") for i in rec.source_event_ids]
            + [(rec.derived_id, i, "derived") for i in rec.source_derived_ids],
        )
        if rec.derived_type == DerivedKind.RELATIONSHIP:
            c = rec.content
            self.db.execute(
                "INSERT OR IGNORE INTO edges(derived_id, relationship_type, from_id, from_kind, to_id, to_kind, episode_id)"
                " VALUES (?,?,?,?,?,?,?)",
                (rec.derived_id, str(c.get("relationship_type", "")), str(c.get("from_id", "")), str(c.get("from_kind", "")),
                 str(c.get("to_id", "")), str(c.get("to_kind", "")), rec.episode_id),
            )
        return True

    # ── queries (low level; shaping/limits live in napmem.memory.tools) ────

    def search(
        self,
        table: str,
        query: str,
        *,
        limit: int,
        where: str = "",
        params: Iterable[Any] = (),
    ) -> list[sqlite3.Row]:
        """BM25 search of ``evidence`` or ``records``; AND first, OR fallback."""
        assert table in ("evidence", "records")
        key = "event_id" if table == "evidence" else "derived_id"
        for mode in ("and", "or"):
            match = fts_query(query, mode)
            if match is None:
                return []
            sql = (
                f"SELECT t.*, snippet({table}_fts, 1, '[', ']', '…', 24) AS snippet, bm25({table}_fts) AS score "
                f"FROM {table}_fts JOIN {table} t ON t.{key} = {table}_fts.{key} "
                f"WHERE {table}_fts MATCH ? {where} ORDER BY score LIMIT ?"
            )
            rows = self.db.execute(sql, [match, *params, limit]).fetchall()
            if rows:
                return rows
        return []


def _content_texts(content: dict[str, Any]) -> Iterator[tuple[str, str]]:
    for key, value in content.items():
        if key in ("node_type", "relationship_type", "from_id", "to_id", "from_kind", "to_kind", "session_ids"):
            continue
        for text in flatten_text(value):
            yield key, text


def blocked_clause(alias: str, include_sensitive: bool) -> tuple[str, tuple]:
    if include_sensitive:
        return "", ()
    return f" AND {alias}.classification NOT IN (?,?)", _BLOCKED
