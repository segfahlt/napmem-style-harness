"""Import events captured on another device/runtime into this NapMem home.

Input is the same JSONL shape ``napmem export`` writes: one envelope per
line, optionally carrying inlined artifact bytes under ``artifact_content``
(UTF-8 text) or ``artifact_content_base64``. A runtime that cannot run
NapMem's Python (e.g. a Cloudflare Worker) produces this shape from its own
outbox; the integrity-hash recipe in ``docs/event-schema.md`` and the
fixtures in ``tests/fixtures/contract/`` are the contract it must satisfy.

Safety properties (every one is covered by tests):

* **All-or-nothing.** Every line is parsed and verified before anything is
  written. Any problem rejects the whole batch -- there is no partial import.
* **Fail closed on integrity.** The hash is recomputed two independent ways:
  from the raw JSON dict (the documented recipe, reproducible without this
  package) and from the validated envelope's canonical re-serialization (what
  :meth:`EventEnvelope.verify_integrity` will check on every later read). An
  event that only passes the first would later read back as corrupt, so
  both must pass.
* **Raw data is never rewritten.** Events are stored exactly as validated,
  as immutable finalized segments under their *own* ``device_id``. Nothing
  is scrubbed or "fixed" on the way in -- that would change the hash.
* **Idempotent.** Re-importing a bundle is a no-op for events already
  present. The same ``event_id`` with *different* content is a conflict and
  rejects the batch.
* **No live-writer races.** Only ``.zst`` segments are written for foreign
  devices; nothing can contend with an active ``.part``.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
from dataclasses import dataclass, field
from datetime import timezone
from pathlib import Path
from typing import Iterable

from pydantic import ValidationError

from napmem.artifacts.store import ArtifactStore
from napmem.config import artifacts_root, device_file, events_root
from napmem.events.envelope import SCHEMA_VERSION, EventEnvelope
from napmem.events.hashing import compute_integrity_hash
from napmem.query import iter_all_events
from napmem.store.segment_store import write_finalized_segment
from napmem.osutil import read_text_shared

_ARTIFACT_TEXT_KEY = "artifact_content"
_ARTIFACT_B64_KEY = "artifact_content_base64"
_ARTIFACT_ERR_KEY = "artifact_content_error"
_ARTIFACT_KEYS = (_ARTIFACT_TEXT_KEY, _ARTIFACT_B64_KEY, _ARTIFACT_ERR_KEY)

_MAX_REPORTED_PROBLEMS = 50


class ImportRejected(Exception):
    """The whole batch was rejected; nothing was written."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        shown = problems[:_MAX_REPORTED_PROBLEMS]
        extra = len(problems) - len(shown)
        message = f"import rejected ({len(problems)} problem(s)); nothing was written:\n" + "\n".join(
            f"  - {p}" for p in shown
        )
        if extra > 0:
            message += f"\n  ... and {extra} more"
        super().__init__(message)


@dataclass(frozen=True)
class ImportResult:
    events_imported: int = 0
    events_duplicate: int = 0
    artifacts_written: int = 0
    artifacts_missing: int = 0
    devices: tuple[str, ...] = ()
    segments: tuple[str, ...] = ()
    warnings: tuple[str, ...] = field(default_factory=tuple)


@dataclass
class _Parsed:
    envelope: EventEnvelope
    artifact_bytes: bytes | None
    artifact_unavailable: bool


def _local_device_id(home: Path) -> str | None:
    """This installation's device_id, read-only (never creates ``device.json``)."""
    try:
        raw = json.loads(read_text_shared(device_file(home)))
        value = raw.get("device_id")
        return value if isinstance(value, str) else None
    except (OSError, ValueError):
        return None


def _decode_artifact(raw: dict, lineno: int, problems: list[str]) -> tuple[bytes | None, bool]:
    has_text = _ARTIFACT_TEXT_KEY in raw
    has_b64 = _ARTIFACT_B64_KEY in raw
    unavailable = _ARTIFACT_ERR_KEY in raw
    if has_text and has_b64:
        problems.append(f"line {lineno}: both {_ARTIFACT_TEXT_KEY} and {_ARTIFACT_B64_KEY} present")
        return None, unavailable
    if has_text:
        value = raw[_ARTIFACT_TEXT_KEY]
        if not isinstance(value, str):
            problems.append(f"line {lineno}: {_ARTIFACT_TEXT_KEY} is not a string")
            return None, unavailable
        return value.encode("utf-8"), unavailable
    if has_b64:
        value = raw[_ARTIFACT_B64_KEY]
        if not isinstance(value, str):
            problems.append(f"line {lineno}: {_ARTIFACT_B64_KEY} is not a string")
            return None, unavailable
        try:
            return base64.b64decode(value, validate=True), unavailable
        except (binascii.Error, ValueError):
            problems.append(f"line {lineno}: {_ARTIFACT_B64_KEY} is not valid base64")
            return None, unavailable
    return None, unavailable


def _parse_line(lineno: int, text: str, problems: list[str]) -> _Parsed | None:
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        problems.append(f"line {lineno}: invalid JSON ({exc.msg})")
        return None
    if not isinstance(raw, dict):
        problems.append(f"line {lineno}: expected a JSON object")
        return None

    artifact_bytes, unavailable = _decode_artifact(raw, lineno, problems)
    envelope_fields = {k: v for k, v in raw.items() if k not in _ARTIFACT_KEYS}

    claimed = envelope_fields.get("integrity_hash")
    if not isinstance(claimed, str):
        problems.append(f"line {lineno}: missing integrity_hash")
        return None

    # Check 1: the documented recipe, straight off the raw JSON dict.
    without_hash = {k: v for k, v in envelope_fields.items() if k != "integrity_hash"}
    try:
        recomputed = compute_integrity_hash(without_hash)
    except (TypeError, ValueError) as exc:
        problems.append(f"line {lineno}: cannot canonicalize ({exc})")
        return None
    if recomputed != claimed:
        problems.append(
            f"line {lineno}: integrity hash mismatch (event_id={envelope_fields.get('event_id')!r})"
        )
        return None

    # Schema: closed set of fields (extra=forbid) and known event types.
    if envelope_fields.get("schema_version") != SCHEMA_VERSION:
        problems.append(
            f"line {lineno}: unsupported schema_version {envelope_fields.get('schema_version')!r}"
        )
        return None
    try:
        envelope = EventEnvelope.model_validate(envelope_fields)
    except ValidationError as exc:
        first = exc.errors()[0]
        loc = ".".join(str(p) for p in first.get("loc", ()))
        problems.append(f"line {lineno}: invalid envelope ({loc}: {first.get('msg')})")
        return None

    # Check 2: the form this package will re-verify on every later read.
    if not envelope.verify_integrity():
        problems.append(
            f"line {lineno}: not in canonical form -- hash matches the raw JSON but not "
            f"its canonical re-serialization (timestamp or number formatting?) "
            f"(event_id={envelope.event_id})"
        )
        return None

    if artifact_bytes is not None:
        ref = envelope.artifact_ref
        if ref is None:
            problems.append(f"line {lineno}: artifact content supplied but event has no artifact_ref")
            return None
        if hashlib.sha256(artifact_bytes).hexdigest() != ref.sha256:
            problems.append(f"line {lineno}: artifact content does not match artifact_ref.sha256")
            return None
        if len(artifact_bytes) != ref.size:
            problems.append(f"line {lineno}: artifact size {len(artifact_bytes)} != artifact_ref.size {ref.size}")
            return None

    return _Parsed(envelope=envelope, artifact_bytes=artifact_bytes, artifact_unavailable=unavailable)


def import_lines(
    home: Path,
    lines: Iterable[str],
    *,
    allow_own_device: bool = False,
) -> ImportResult:
    """Verify and import a batch. Raises :class:`ImportRejected` without writing on any problem."""
    problems: list[str] = []
    parsed: list[_Parsed] = []

    for lineno, text in enumerate(lines, start=1):
        if not text.strip():
            continue
        item = _parse_line(lineno, text, problems)
        if item is not None:
            parsed.append(item)

    # De-duplicate within the bundle; conflicting content under one id is fatal.
    by_id: dict[str, _Parsed] = {}
    for item in parsed:
        prior = by_id.get(item.envelope.event_id)
        if prior is None:
            by_id[item.envelope.event_id] = item
        elif prior.envelope.integrity_hash != item.envelope.integrity_hash:
            problems.append(f"event_id {item.envelope.event_id} appears twice with different content")
        elif prior.artifact_bytes is None and item.artifact_bytes is not None:
            by_id[item.envelope.event_id] = item

    # Compare against what is already stored.
    existing: dict[str, str] = {}
    if events_root(home).exists():
        existing = {e.event_id: e.integrity_hash for e in iter_all_events(home)}

    local_device = _local_device_id(home)
    new_items: list[_Parsed] = []
    duplicate_items: list[_Parsed] = []
    duplicates = 0
    for event_id, item in by_id.items():
        if event_id in existing:
            if existing[event_id] != item.envelope.integrity_hash:
                problems.append(f"event_id {event_id} already exists locally with different content")
            else:
                duplicates += 1
                duplicate_items.append(item)
            continue
        if item.envelope.device_id == local_device and not allow_own_device:
            problems.append(
                f"event_id {event_id} claims this installation's own device_id but is not in the "
                f"local log (restoring from backup? pass allow_own_device)"
            )
            continue
        new_items.append(item)

    if problems:
        raise ImportRejected(problems)

    # ── All verified. From here on we only write. ───────────────────────────
    store = ArtifactStore(artifacts_root(home))
    artifacts_written = 0
    artifacts_missing = 0
    seen_artifacts: set[str] = set()
    for item in [*new_items, *duplicate_items]:
        ref = item.envelope.artifact_ref
        if ref is None:
            continue
        if item.artifact_bytes is not None:
            if not store.exists(ref.sha256) and ref.sha256 not in seen_artifacts:
                store.put(item.artifact_bytes, ref.content_type)
                artifacts_written += 1
            seen_artifacts.add(ref.sha256)
        elif not store.exists(ref.sha256) and ref.sha256 not in seen_artifacts:
            artifacts_missing += 1

    groups: dict[tuple[str, str], list[EventEnvelope]] = {}
    for item in new_items:
        env = item.envelope
        day = env.observed_at.astimezone(timezone.utc).date().isoformat()
        groups.setdefault((env.device_id, day), []).append(env)

    segments: list[str] = []
    for (device_id, _day), envs in sorted(groups.items()):
        envs.sort(key=lambda e: (e.seq, e.event_id))
        path = write_finalized_segment(
            events_root(home),
            device_id,
            [e.model_dump_json().encode("utf-8") for e in envs],
            when=envs[0].observed_at.astimezone(timezone.utc),
        )
        segments.append(str(path.relative_to(events_root(home))))

    warnings: tuple[str, ...] = ()
    if artifacts_missing:
        warnings = (
            f"{artifacts_missing} referenced artifact(s) were not in the bundle and are not "
            f"stored locally (content withheld at the source, or exported without --include-artifacts)",
        )
    return ImportResult(
        events_imported=len(new_items),
        events_duplicate=duplicates,
        artifacts_written=artifacts_written,
        artifacts_missing=artifacts_missing,
        devices=tuple(sorted({i.envelope.device_id for i in new_items})),
        segments=tuple(segments),
        warnings=warnings,
    )


def import_file(home: Path, path: Path, *, allow_own_device: bool = False) -> ImportResult:
    with open(path, "r", encoding="utf-8") as f:
        return import_lines(home, f, allow_own_device=allow_own_device)
