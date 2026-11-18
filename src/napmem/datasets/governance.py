"""Which events may be used, and why not: the data-governance resolver.

Raw events are immutable, so deleting, invalidating, re-classifying or reserving
data is done with *annotation events* (``data.invalidated``, ``data.eligibility_set``,
``data.revoked``, ``eval.pinned``). This module folds all of them, plus each event's
own ``classification`` / ``training_eligible`` fields and the dataset policy, into a
per-event :class:`Verdict`.

The rules are deliberately **monotone and order-independent**:

* **Restrictive wins.** Any single restrictive signal -- invalidated, sensitive,
  excluded, ineligible, a policy exclusion -- makes an event unusable, wherever it
  came from and whenever it was written.
* **Eligibility is opt-in.** An event is usable only if something *positively*
  qualifies it: its own ``training_eligible == "eligible"``, an eligibility
  annotation for it or its session, or ``default_eligibility: "eligible"`` in the
  policy. ``unknown`` (the default) is treated as excluded, as AGENTS.md requires.
* **Revocation is by id, not by time.** A ``data.revoked`` event lists the
  annotation event ids it cancels. Only annotations can be revoked; an event's own
  capture-time fields cannot (they are immutable).

Because nothing depends on timestamps or arrival order, two devices holding the same
set of events always compute the same verdicts (the "deterministic union" property).
Malformed annotations are ignored but reported in :attr:`Governance.warnings`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from typing import Any, Iterable, Optional

from napmem.datasets.loader import Corpus
from napmem.datasets.policy import DatasetPolicy
from napmem.datasets.sessions import Session
from napmem.events.envelope import (
    DataClassification,
    EventEnvelope,
    EventType,
    TrainingEligibility,
)

_PATH_KEYS = ("path", "file", "file_path", "filename", "filepath", "target_path")
_PATHS_KEYS = ("paths", "files")


@dataclass(frozen=True)
class Verdict:
    eligible: bool
    reasons: tuple[str, ...] = ()


def _norm_path(p: str) -> str:
    return p.replace("\\", "/")


def payload_paths(payload: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for k in _PATH_KEYS:
        v = payload.get(k)
        if isinstance(v, str) and v:
            out.append(_norm_path(v))
    for k in _PATHS_KEYS:
        v = payload.get(k)
        if isinstance(v, list):
            out.extend(_norm_path(x) for x in v if isinstance(x, str) and x)
    return out


@dataclass
class Governance:
    corpus: Corpus
    sessions: dict[str, Session]
    policy: DatasetPolicy
    warnings: list[str] = field(default_factory=list)

    invalid_events: dict[str, str] = field(default_factory=dict)      # event_id -> reason
    invalid_sessions: dict[str, str] = field(default_factory=dict)
    invalid_artifacts: dict[str, str] = field(default_factory=dict)   # sha256 -> reason
    eligible_events: set[str] = field(default_factory=set)
    eligible_sessions: set[str] = field(default_factory=set)
    ineligible_events: set[str] = field(default_factory=set)
    ineligible_sessions: set[str] = field(default_factory=set)
    restricted_class_events: dict[str, str] = field(default_factory=dict)
    restricted_class_sessions: dict[str, str] = field(default_factory=dict)
    pinned_eval_sessions: set[str] = field(default_factory=set)
    revoked: set[str] = field(default_factory=set)
    _cache: dict[str, Verdict] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self._fold_annotations()

    # ── folding the annotation events ───────────────────────────────────────

    def _annotations(self, *types: EventType) -> Iterable[EventEnvelope]:
        wanted = set(types)
        return sorted((e for e in self.corpus.events.values() if e.event_type in wanted), key=lambda e: e.event_id)

    def _fold_annotations(self) -> None:
        for e in self._annotations(EventType.DATA_REVOKED):
            ids = e.payload.get("revokes")
            if isinstance(ids, list) and ids and all(isinstance(i, str) for i in ids):
                self.revoked.update(ids)
            else:
                self.warnings.append(f"malformed data.revoked ignored: {e.event_id}")

        for e in self._annotations(EventType.DATA_INVALIDATED):
            if e.event_id in self.revoked:
                continue
            kind, target = e.payload.get("target_kind"), e.payload.get("target_id")
            reason = e.payload.get("reason") if isinstance(e.payload.get("reason"), str) else "unspecified"
            if kind == "event" and isinstance(target, str):
                self.invalid_events[target] = reason
            elif kind == "session" and isinstance(target, str):
                self.invalid_sessions[target] = reason
            elif kind == "artifact" and isinstance(target, str):
                self.invalid_artifacts[target] = reason
            else:
                self.warnings.append(f"malformed data.invalidated ignored: {e.event_id}")

        for e in self._annotations(EventType.DATA_ELIGIBILITY_SET):
            if e.event_id in self.revoked:
                continue
            kind, target = e.payload.get("target_kind"), e.payload.get("target_id")
            if kind not in ("event", "session") or not isinstance(target, str):
                self.warnings.append(f"malformed data.eligibility_set ignored: {e.event_id}")
                continue
            ev_set = self.eligible_events if kind == "event" else self.eligible_sessions
            inel_set = self.ineligible_events if kind == "event" else self.ineligible_sessions
            cls_map = self.restricted_class_events if kind == "event" else self.restricted_class_sessions
            elig = e.payload.get("training_eligible")
            if elig == "eligible":
                ev_set.add(target)
            elif elig == "ineligible":
                inel_set.add(target)
            cls = e.payload.get("classification")
            if cls in ("sensitive", "excluded"):
                cls_map[target] = cls
            if elig not in ("eligible", "ineligible") and cls not in ("sensitive", "excluded", "unclassified"):
                self.warnings.append(f"data.eligibility_set with nothing to apply: {e.event_id}")

        for e in self._annotations(EventType.EVAL_PINNED):
            if e.event_id in self.revoked:
                continue
            if e.payload.get("target_kind") == "session" and isinstance(e.payload.get("target_id"), str):
                self.pinned_eval_sessions.add(e.payload["target_id"])
            else:
                self.warnings.append(f"malformed eval.pinned ignored: {e.event_id}")

    # ── per-event verdict ───────────────────────────────────────────────────

    def verdict(self, event: EventEnvelope) -> Verdict:
        cached = self._cache.get(event.event_id)
        if cached is not None:
            return cached
        v = self._compute(event)
        self._cache[event.event_id] = v
        return v

    def _compute(self, event: EventEnvelope) -> Verdict:
        sid = event.session_id
        reasons: list[str] = []

        if event.event_id in self.invalid_events:
            reasons.append(f"invalidated:{self.invalid_events[event.event_id]}")
        if sid in self.invalid_sessions:
            reasons.append(f"invalidated_session:{self.invalid_sessions[sid]}")
        if event.artifact_ref is not None and event.artifact_ref.sha256 in self.invalid_artifacts:
            reasons.append(f"invalidated_artifact:{self.invalid_artifacts[event.artifact_ref.sha256]}")

        if event.classification in (DataClassification.SENSITIVE, DataClassification.EXCLUDED):
            reasons.append(f"classification:{event.classification.value}")
        if event.event_id in self.restricted_class_events:
            reasons.append(f"classification(annotation):{self.restricted_class_events[event.event_id]}")
        if sid in self.restricted_class_sessions:
            reasons.append(f"classification(annotation, session):{self.restricted_class_sessions[sid]}")

        if event.training_eligible == TrainingEligibility.INELIGIBLE:
            reasons.append("ineligible:event")
        if event.event_id in self.ineligible_events or sid in self.ineligible_sessions:
            reasons.append("ineligible:annotation")

        positive = (
            event.training_eligible == TrainingEligibility.ELIGIBLE
            or event.event_id in self.eligible_events
            or sid in self.eligible_sessions
            or self.policy.default_eligibility == "eligible"
        )
        if not positive:
            reasons.append("eligibility:unknown")

        reasons.extend(self._policy_exclusions(event))
        return Verdict(eligible=not reasons, reasons=tuple(sorted(set(reasons))))

    def _policy_exclusions(self, event: EventEnvelope) -> list[str]:
        pol = self.policy
        out: list[str] = []
        if event.source_harness in pol.exclude_harnesses:
            out.append(f"policy:harness:{event.source_harness}")
        if event.event_type.value in pol.exclude_event_types:
            out.append(f"policy:event_type:{event.event_type.value}")
        if event.session_id in pol.exclude_sessions:
            out.append("policy:session")
        tool = event.payload.get("tool_name")
        if isinstance(tool, str) and tool in pol.exclude_tools:
            out.append(f"policy:tool:{tool}")
        for path in payload_paths(event.payload):
            if any(fnmatchcase(path, pat) or fnmatchcase(path.rsplit("/", 1)[-1], pat) for pat in pol.exclude_paths):
                out.append("policy:path")
                break
        session = self.sessions.get(event.session_id)
        repo = session.repository if session is not None else None
        if repo and any(fnmatchcase(repo, pat) for pat in pol.exclude_repositories):
            out.append("policy:repository")
        return out

    # ── helpers for products ────────────────────────────────────────────────

    def verdicts(self, events: Iterable[EventEnvelope]) -> Verdict:
        """Combined verdict: eligible only if every event is."""
        reasons: set[str] = set()
        for e in events:
            v = self.verdict(e)
            reasons.update(v.reasons)
        return Verdict(eligible=not reasons, reasons=tuple(sorted(reasons)))
