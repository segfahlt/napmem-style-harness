"""Push local immutable segments to an object store; pull other devices' back.

Design rules (AGENTS.md "Immutable synchronization"):

* Only closed ``.zst`` segments and content-addressed artifacts ever move.
  Active ``.part`` segments are never uploaded.
* Raw objects are never overwritten: ``ObjectStore.put`` is create-only.
* **Fail closed on upload.** :func:`push` requires an :data:`UploadGate`
  (there is deliberately no default); a segment the gate does not explicitly
  allow is not uploaded. The gate *policy* (what may leave the machine) is
  still an open decision -- see ``docs/privacy.md`` -- so no CLI wires this up
  yet.
* A segment is recorded as pushed only after the remote copy is confirmed to
  hold the same bytes (size + sha256). Local data is never deleted by sync.
* Pull treats the remote as untrusted: keys must match the exact segment
  layout, every event must belong to the device named in the key, and events go
  through :func:`napmem.imports.import_lines` -- the same all-or-nothing
  hash/schema/conflict verification as ``napmem import`` -- so union and
  dedup-by-``event_id`` come for free and re-pulling is a no-op.
* Segments are uploaded after the artifacts they reference, so a remote
  segment never points at an artifact that was never sent (unless the content
  was withheld at the source).
* Per-remote state (``sync/<remote>.json``) is only a cache of what was
  already moved. Deleting it costs redundant work, never correctness.

Known cost: ``import_lines`` scans all local events on every call, so pull does
one such scan per new segment. Fine at personal scale; batch if it ever isn't.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import zstandard
from pydantic import ValidationError

from napmem.artifacts.store import ArtifactCorruptionError, ArtifactStore
from napmem.config import artifacts_root, atomic_write_json, events_root, sync_state_file
from napmem.events.envelope import EventEnvelope
from napmem.imports import ImportRejected, _local_device_id, import_lines
from napmem.sync.object_store import ObjectNotFoundError, ObjectStore, ObjectStoreError
from napmem.osutil import read_text_shared

EVENTS_PREFIX = "events/v1/"
MAX_SEGMENT_BYTES = 256 * 1024 * 1024  # decompressed ceiling; guards against zstd bombs

_SEGMENT_KEY_RE = re.compile(
    r"^events/v1/(?P<device>[A-Za-z0-9_][A-Za-z0-9_\-]*)/\d{4}/\d{2}/\d{2}/[0-9A-Z]{26}\.jsonl\.zst$"
)
_REMOTE_NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_\-]*$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")


# ── gate ────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class GateDecision:
    allow: bool
    reason: str = ""


ArtifactReader = Callable[[str], Optional[bytes]]
"""``sha256 -> bytes`` of a locally stored artifact, or ``None`` if it is not
stored here (content withheld at the source)."""

UploadGate = Callable[[list[EventEnvelope], ArtifactReader], GateDecision]
"""Decides whether a whole segment may leave this machine.

Segments are immutable, so the decision is per segment. The gate gets the
segment's events and a reader for the artifacts they reference, so it can
inspect content, not just metadata. Raising counts as "blocked"."""


# ── reports ─────────────────────────────────────────────────────────────────


@dataclass
class PushReport:
    segments_uploaded: list[str] = field(default_factory=list)
    segments_already_remote: list[str] = field(default_factory=list)
    segments_blocked: list[tuple[str, str]] = field(default_factory=list)  # (key, reason)
    segments_would_upload: list[str] = field(default_factory=list)  # dry run only
    segments_active_skipped: int = 0
    artifacts_uploaded: int = 0
    artifacts_already_remote: int = 0
    artifacts_not_local: int = 0  # referenced but absent locally (withheld at source)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


@dataclass
class PullReport:
    segments_pulled: list[str] = field(default_factory=list)
    segments_already_ingested: int = 0
    segments_own_device_skipped: int = 0
    segments_rejected: list[tuple[str, str]] = field(default_factory=list)  # (key, reason)
    keys_ignored: list[str] = field(default_factory=list)
    events_imported: int = 0
    events_duplicate: int = 0
    artifacts_downloaded: int = 0
    artifacts_unavailable: int = 0  # not in the remote (withheld at source)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors and not self.segments_rejected


# ── helpers ─────────────────────────────────────────────────────────────────


def artifact_key(sha256: str) -> str:
    return f"artifacts/v1/{sha256[:2]}/{sha256}"


def _check_remote_name(remote: str) -> str:
    if not _REMOTE_NAME_RE.match(remote):
        raise ValueError(f"invalid remote name: {remote!r}")
    return remote


def _load_state(home: Path, remote: str) -> dict:
    path = sync_state_file(remote, home)
    try:
        raw = json.loads(read_text_shared(path))
        if isinstance(raw, dict):
            return {"pushed": dict(raw.get("pushed", {})), "pulled": dict(raw.get("pulled", {}))}
    except (OSError, ValueError):
        pass  # missing/corrupt cache: rebuild by redoing idempotent work
    return {"pushed": {}, "pulled": {}}


def _save_state(home: Path, remote: str, state: dict) -> None:
    atomic_write_json(sync_state_file(remote, home), {"version": 1, **state}, 0o600)


def _decompress_segment(data: bytes) -> bytes:
    return zstandard.ZstdDecompressor().decompress(data, max_output_size=MAX_SEGMENT_BYTES)


def _parse_events(raw: bytes) -> list[EventEnvelope]:
    events = []
    for line in raw.split(b"\n"):
        if line.strip():
            events.append(EventEnvelope.model_validate_json(line))
    return events


def _confirm_remote(store: ObjectStore, key: str, data: bytes) -> None:
    """Raise unless the remote holds exactly ``data`` under ``key``."""
    digest = hashlib.sha256(data).hexdigest()
    info = store.head(key)
    if info is None or info.size != len(data):
        raise ObjectStoreError(f"remote durability not confirmed for {key!r} (missing or wrong size)")
    remote_digest = info.sha256 or hashlib.sha256(store.get(key)).hexdigest()
    if remote_digest != digest:
        raise ObjectStoreError(f"remote durability not confirmed for {key!r} (hash mismatch)")


# ── push ────────────────────────────────────────────────────────────────────


def push(
    home: Path,
    store: ObjectStore,
    gate: UploadGate,
    remote: str = "default",
    dry_run: bool = False,
) -> PushReport:
    """Upload this device's closed segments (and their artifacts) that the gate allows.

    ``dry_run`` runs every local check and the gate but never touches the store
    or the state cache; allowed segments are listed in ``segments_would_upload``.
    """
    _check_remote_name(remote)
    report = PushReport()
    device_id = _local_device_id(home)
    if device_id is None:
        return report  # nothing was ever captured here
    device_dir = events_root(home) / device_id
    if not device_dir.is_dir():
        return report

    report.segments_active_skipped = len(list(device_dir.glob("*/*/*/*.jsonl.part")))
    state = _load_state(home, remote)
    artifacts = ArtifactStore(artifacts_root(home))
    seen_artifacts: set[str] = set()

    for path in sorted(device_dir.glob("*/*/*/*.jsonl.zst")):
        key = EVENTS_PREFIX + path.relative_to(events_root(home)).as_posix()
        try:
            data = path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if state["pushed"].get(key) == digest:
                report.segments_already_remote.append(key)
                continue

            events = _parse_events(_decompress_segment(data))
            if not events:
                report.errors.append(f"{key}: empty segment, not uploaded")
                continue
            bad = [e.event_id for e in events if not e.verify_integrity() or e.device_id != device_id]
            if bad:
                report.errors.append(f"{key}: failed local verification, not uploaded (e.g. {bad[0]})")
                continue

            def read_artifact(sha: str) -> Optional[bytes]:
                return artifacts.get(sha) if artifacts.exists(sha) else None

            try:
                decision = gate(events, read_artifact)
            except Exception as exc:  # a broken gate must never mean "allow"
                report.segments_blocked.append((key, f"upload gate raised {type(exc).__name__}: {exc}"))
                continue
            if not decision.allow:
                report.segments_blocked.append((key, decision.reason or "blocked by upload gate"))
                continue
            if dry_run:
                report.segments_would_upload.append(key)
                continue

            for event in events:
                ref = event.artifact_ref
                if ref is None or ref.sha256 in seen_artifacts:
                    continue
                if not artifacts.exists(ref.sha256):
                    report.artifacts_not_local += 1
                    seen_artifacts.add(ref.sha256)
                    continue
                body = artifacts.get(ref.sha256)  # verifies the hash on read
                akey = artifact_key(ref.sha256)
                outcome = store.put(akey, body)
                _confirm_remote(store, akey, body)
                if outcome == "created":
                    report.artifacts_uploaded += 1
                else:
                    report.artifacts_already_remote += 1
                seen_artifacts.add(ref.sha256)

            outcome = store.put(key, data)
            _confirm_remote(store, key, data)
            state["pushed"][key] = digest
            _save_state(home, remote, state)
            (report.segments_uploaded if outcome == "created" else report.segments_already_remote).append(key)
        except (ObjectStoreError, ArtifactCorruptionError, zstandard.ZstdError, ValidationError, OSError, ValueError) as exc:
            report.errors.append(f"{key}: {type(exc).__name__}: {exc}")
    return report


# ── pull ────────────────────────────────────────────────────────────────────


def pull(
    home: Path,
    store: ObjectStore,
    remote: str = "default",
) -> PullReport:
    """Bring other devices' segments (and artifacts) from the store into this home."""
    _check_remote_name(remote)
    report = PullReport()
    own_device = _local_device_id(home)
    state = _load_state(home, remote)
    artifacts = ArtifactStore(artifacts_root(home))

    for key in store.list(EVENTS_PREFIX):
        match = _SEGMENT_KEY_RE.match(key)
        if match is None:
            report.keys_ignored.append(key)
            continue
        key_device = match.group("device")
        if key_device == own_device:
            report.segments_own_device_skipped += 1
            continue
        if key in state["pulled"]:
            report.segments_already_ingested += 1
            continue

        try:
            data = store.get(key)
            events = _parse_events(_decompress_segment(data))
        except ObjectNotFoundError:
            report.errors.append(f"{key}: listed but not found")
            continue
        except (ObjectStoreError, zstandard.ZstdError, ValidationError, ValueError) as exc:
            report.segments_rejected.append((key, f"unreadable segment: {type(exc).__name__}: {exc}"))
            continue
        if not events:
            report.segments_rejected.append((key, "empty segment"))
            continue
        foreign = [e.event_id for e in events if e.device_id != key_device]
        if foreign:
            report.segments_rejected.append(
                (key, f"event(s) claim a device other than the key's {key_device!r} (e.g. {foreign[0]})")
            )
            continue

        try:
            result = import_lines(home, [e.model_dump_json() for e in events])
        except ImportRejected as exc:
            report.segments_rejected.append((key, str(exc)))
            continue
        report.events_imported += result.events_imported
        report.events_duplicate += result.events_duplicate

        artifact_failed = False
        seen: set[str] = set()
        for event in events:
            ref = event.artifact_ref
            if ref is None or ref.sha256 in seen:
                continue
            seen.add(ref.sha256)
            if not _SHA_RE.match(ref.sha256) or artifacts.exists(ref.sha256):
                continue
            try:
                body = store.get(artifact_key(ref.sha256))
            except ObjectNotFoundError:
                report.artifacts_unavailable += 1
                continue
            except ObjectStoreError as exc:
                report.errors.append(f"{key}: artifact {ref.sha256}: {exc}")
                artifact_failed = True
                continue
            if hashlib.sha256(body).hexdigest() != ref.sha256 or len(body) != ref.size:
                report.errors.append(f"{key}: artifact {ref.sha256} from remote does not match its hash/size")
                artifact_failed = True
                continue
            artifacts.put(body, ref.content_type)
            report.artifacts_downloaded += 1

        if artifact_failed:
            continue  # retry next pull; event import is idempotent
        state["pulled"][key] = hashlib.sha256(data).hexdigest()
        _save_state(home, remote, state)
        report.segments_pulled.append(key)
    return report
