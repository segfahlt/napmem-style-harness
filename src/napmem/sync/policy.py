"""The classify-before-upload policy: what may leave this machine.

Fails closed. With no policy file, **nothing** is allowed: every event is
``unclassified`` by default, and the user must make a deliberate, recorded
choice (``napmem sync policy allow-unclassified``) before the first upload.
``sensitive`` and ``excluded`` data can never be allowed -- a policy file that
lists them is rejected, not honoured.

Even when a classification is allowed, a segment is blocked if:

* any event's payload, or any locally stored artifact it references, still
  matches the *current* secret-scrubber patterns (catches content captured
  before a pattern existed, or imported without scrubbing); or
* a referenced artifact is not valid UTF-8 text (it cannot be scanned) and
  ``allow_binary_artifacts`` is not set.

Block reasons name patterns and event ids only -- never the matched text.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from napmem.config import atomic_write_json, sync_policy_file
from napmem.events.envelope import DataClassification, EventEnvelope
from napmem.events.scrubber import find_secret_patterns
from napmem.sync.engine import ArtifactReader, GateDecision
from napmem.osutil import read_text_shared

_NEVER_ALLOWED = {DataClassification.SENSITIVE, DataClassification.EXCLUDED}


class PolicyError(ValueError):
    """The policy file is malformed or tries to allow forbidden data."""


@dataclass(frozen=True)
class SyncPolicy:
    allow_classifications: frozenset[DataClassification] = frozenset()
    allow_binary_artifacts: bool = False

    def to_json(self) -> dict:
        return {
            "version": 1,
            "allow_classifications": sorted(c.value for c in self.allow_classifications),
            "allow_binary_artifacts": self.allow_binary_artifacts,
        }


def parse_policy(raw: object) -> SyncPolicy:
    if not isinstance(raw, dict):
        raise PolicyError("sync policy must be a JSON object")
    allowed: set[DataClassification] = set()
    values = raw.get("allow_classifications", [])
    if not isinstance(values, list):
        raise PolicyError("allow_classifications must be a list")
    for value in values:
        try:
            cls = DataClassification(value)
        except ValueError:
            raise PolicyError(f"unknown classification {value!r}") from None
        if cls in _NEVER_ALLOWED:
            raise PolicyError(f"classification {cls.value!r} can never be allowed to leave the machine")
        allowed.add(cls)
    binary = raw.get("allow_binary_artifacts", False)
    if not isinstance(binary, bool):
        raise PolicyError("allow_binary_artifacts must be true or false")
    return SyncPolicy(frozenset(allowed), binary)


def load_policy(home: Optional[Path] = None) -> SyncPolicy:
    """Missing file => the empty (block-everything) policy. A broken file raises."""
    path = sync_policy_file(home)
    try:
        text = read_text_shared(path)
    except FileNotFoundError:
        return SyncPolicy()
    try:
        return parse_policy(json.loads(text))
    except json.JSONDecodeError as exc:
        raise PolicyError(f"{path}: not valid JSON ({exc.msg})") from None


def save_policy(policy: SyncPolicy, home: Optional[Path] = None) -> Path:
    path = sync_policy_file(home)
    atomic_write_json(path, policy.to_json(), 0o600)
    return path


class PolicyGate:
    """An :data:`~napmem.sync.engine.UploadGate` enforcing a :class:`SyncPolicy`."""

    def __init__(self, policy: SyncPolicy, *, home: Optional[Path] = None):
        self.policy = policy
        self._event_overrides: dict[str, DataClassification] = {}
        self._session_overrides: dict[str, DataClassification] = {}
        if home is not None:
            self._load_governance_overrides(home)

    def _load_governance_overrides(self, home: Path) -> None:
        from napmem.events.envelope import EventType
        from napmem.query import iter_all_events

        for ev in sorted(iter_all_events(home), key=lambda e: (e.observed_at, e.seq)):
            if ev.event_type == EventType.DATA_INVALIDATED:
                for target_id in ev.references:
                    self._event_overrides[target_id] = DataClassification.EXCLUDED
                sid = ev.payload.get("session_id")
                if isinstance(sid, str) and sid:
                    self._session_overrides[sid] = DataClassification.EXCLUDED
            elif ev.event_type == EventType.DATA_ELIGIBILITY_SET:
                cls_val = ev.payload.get("classification")
                if cls_val in ("unclassified", "sensitive", "excluded"):
                    cls_enum = DataClassification(cls_val)
                    for target_id in ev.references:
                        self._event_overrides[target_id] = cls_enum
                    sid = ev.payload.get("session_id")
                    if isinstance(sid, str) and sid:
                        self._session_overrides[sid] = cls_enum

    def _effective_classification(self, event: EventEnvelope) -> DataClassification:
        if event.event_id in self._event_overrides:
            return self._event_overrides[event.event_id]
        if event.session_id in self._session_overrides:
            return self._session_overrides[event.session_id]
        return event.classification

    def __call__(self, events: list[EventEnvelope], read_artifact: ArtifactReader) -> GateDecision:
        if not self.policy.allow_classifications:
            return GateDecision(False, "no classification is allowed to sync (run `napmem sync policy ...`)")

        seen_shas: set[str] = set()
        for event in events:
            eff_cls = self._effective_classification(event)
            if eff_cls not in self.policy.allow_classifications:
                return GateDecision(
                    False, f"event {event.event_id} is classified {eff_cls.value!r}, which is not allowed to sync"
                )
            hits = find_secret_patterns(event.payload)
            if hits:
                return GateDecision(False, f"event {event.event_id} payload matches secret pattern(s): {', '.join(hits)}")

            ref = event.artifact_ref
            if ref is None or ref.sha256 in seen_shas:
                continue
            seen_shas.add(ref.sha256)
            body = read_artifact(ref.sha256)
            if body is None:
                continue  # withheld at the source: nothing to leak
            try:
                text = body.decode("utf-8")
            except UnicodeDecodeError:
                if self.policy.allow_binary_artifacts:
                    continue
                return GateDecision(
                    False, f"event {event.event_id} has a binary artifact that cannot be scanned for secrets"
                )
            hits = find_secret_patterns(text)
            if hits:
                return GateDecision(
                    False, f"event {event.event_id} artifact matches secret pattern(s): {', '.join(hits)}"
                )
        return GateDecision(True)
