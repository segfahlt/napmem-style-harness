"""Labelling of captured episodes and derived records -- the review step that
turns raw extraction into *judged* data.

Two kinds of label, both landing as append-only events/records (never mutating
the raw events or the original record):

- **Episode verdicts** (whole-trajectory): good / bad / confirm / reject, an
  optional 1-5 rating, a note. Recorded via :func:`napmem.annotations.annotate`
  against a representative event of the episode.
- **Record verdicts** (per node/relationship): confirm / reject / retire /
  correct. A record is a *proposal*; judging it means keeping it, retiring it,
  or writing a corrected record that supersedes it (:func:`record_node` with
  ``supersedes``). ``reject`` (wrong) and ``retire`` (outdated) both retire the
  record but record a different reason -- the distinction is training signal.

This module is the single implementation behind three front-ends: the CLI
(``napmem label``), the TUI review screen, and the external JSONL interchange
(export/import) -- so a label applied anywhere is identical on disk.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from napmem.annotations import annotate
from napmem.config import napmem_home
from napmem.derived.query import derived_by_id, iter_all_derived, members_of_episode
from napmem.derived.record import DerivedKind, DerivedRecord
from napmem.derived.recorder import record_node
from napmem.events.envelope import DataClassification, TrainingEligibility

# Verdicts allowed per kind (see docs/training.md, "External labelling").
EPISODE_VERDICTS = ("good", "bad", "confirm", "reject")
RECORD_VERDICTS = ("confirm", "reject", "retire", "correct")

_RETIRE_REASON = {"reject": "rejected: wrong", "retire": "retired: outdated"}


class LabelError(Exception):
    """A label could not be applied (unknown id, bad verdict, missing text)."""


def _is_current(record: DerivedRecord, superseded: set[str]) -> bool:
    return record.derived_id not in superseded and not record.content.get("retired")


def _superseded_ids(home: Path) -> set[str]:
    return {r.supersedes for r in iter_all_derived(home) if r.supersedes}


def latest_labels(home: Optional[Path] = None) -> dict[str, dict]:
    """``{target_id: last label applied}`` -- rebuilt from the append-only log.

    A label is any record/event that supersedes a target, carries a
    ``label_target`` confirmation marker, or is an episode annotation; the most
    recent one wins (latest-wins idempotency). Used by export to mark pending
    targets and by import to make re-application a no-op.
    """
    home = home or napmem_home()
    out: dict[str, dict] = {}
    for r in sorted(iter_all_derived(home), key=lambda r: (r.produced_at, r.seq)):
        target_id = r.supersedes or r.content.get("label_target")
        if target_id:
            verdict = r.content.get("label_verdict", "retire")
            out[target_id] = {
                "verdict": verdict,
                "corrected_text": r.content.get("text") if verdict == "correct" else None,
                "at": r.produced_at.isoformat(),
            }
    # Episode labels are stored as raw USER_RATING / USER_CORRECTION annotations with note "[episode <id>] ..."
    from napmem.events.envelope import EventType
    from napmem.query import iter_all_events

    for e in sorted(iter_all_events(home), key=lambda e: (e.observed_at, e.seq)):
        if e.event_type not in (EventType.USER_RATING, EventType.USER_CORRECTION):
            continue
        note = e.payload.get("note") if isinstance(e.payload, dict) else None
        if isinstance(note, str) and note.startswith("[episode "):
            end = note.find("]")
            if end > 9:
                ep_id = note[9:end].strip()
                rest = note[end + 1 :].strip()
                verdict = rest.split()[0] if rest and rest.split()[0] in EPISODE_VERDICTS else "confirm"
                out[ep_id] = {
                    "verdict": verdict,
                    "corrected_text": None,
                    "at": e.observed_at.isoformat(),
                }
    return out


# -- episode labels ----------------------------------------------------------


def label_episode(home: Optional[Path], episode_id: str, verdict: str,
                  note: Optional[str] = None, rating: Optional[int] = None) -> None:
    """Record a verdict (and optional rating/note) for an episode.

    ``good``/``bad`` map to a rating (5/1) as well, matching /good /bad. The
    annotation targets the episode's first source event (a stable representative).
    """
    home = home or napmem_home()
    if verdict not in EPISODE_VERDICTS:
        raise LabelError(f"episode verdict must be one of {EPISODE_VERDICTS}, got {verdict!r}")
    ep = derived_by_id(home, episode_id)
    if ep is None or ep.derived_type != DerivedKind.EPISODE:
        raise LabelError(f"no episode {episode_id!r}")
    if not ep.source_event_ids:
        raise LabelError(f"episode {episode_id!r} has no source events to annotate")
    target = ep.source_event_ids[0]
    score = rating if rating is not None else {"good": 5, "bad": 1}.get(verdict)
    annotate(home, target, "rate" if score is not None else "correct",
             note=f"[episode {episode_id}] {note or verdict}".strip(),
             rating=score)


# -- record labels -----------------------------------------------------------


def label_record(home: Optional[Path], derived_id: str, verdict: str,
                 corrected_text: Optional[str] = None, reason: Optional[str] = None) -> Optional[str]:
    """Apply a verdict to a node/relationship. Returns the new record id (for
    ``correct``) or ``None`` for the terminal verdicts.

    ``confirm`` records nothing destructive (a no-op marker: it is already
    current). ``reject``/``retire`` write a tombstone that supersedes the target
    (reject = wrong, retire = outdated). ``correct`` writes a corrected node that
    supersedes the target, replacing its primary ``text`` and keeping
    ``node_type``.
    """
    home = home or napmem_home()
    if verdict not in RECORD_VERDICTS:
        raise LabelError(f"record verdict must be one of {RECORD_VERDICTS}, got {verdict!r}")
    rec = derived_by_id(home, derived_id)
    if rec is None or rec.derived_type == DerivedKind.EPISODE:
        raise LabelError(f"no node/relationship {derived_id!r}")
    if rec.derived_type == DerivedKind.RELATIONSHIP and verdict == "correct":
        raise LabelError("correct is not supported for relationships (ambiguous target)")

    if verdict == "confirm":
        # Persist a retired confirmation marker referencing the target without
        # superseding it, so the target stays current while pending_only and
        # latest_labels() know it has been confirmed.
        content = {"label_verdict": "confirm", "label_target": derived_id, "retired": True}
        if reason:
            content["reason"] = reason
        record_node(
            home,
            episode_id=rec.episode_id or "",
            node_type=rec.content.get("node_type", "fact"),
            content=content,
            source_event_ids=rec.source_event_ids,
            source_derived_ids=[derived_id],
            derivation_method="manual",
            derivation_version="label-v1",
        )
        return None

    if verdict == "correct":
        if not corrected_text:
            raise LabelError("correct requires corrected_text")
        content = dict(rec.content)
        content["text"] = corrected_text
        content["label_verdict"] = "correct"
        node_type = content.pop("node_type", "fact")
        new = record_node(home, episode_id=rec.episode_id or "", node_type=node_type, content=content,
                          source_event_ids=rec.source_event_ids, derivation_method="manual",
                          derivation_version="label-v1", supersedes=derived_id)
        return new.derived_id

    # reject / retire -> retired tombstone that supersedes the target
    content = {
        "label_verdict": verdict,
        "retired": True,
        "reason": reason or _RETIRE_REASON[verdict],
    }
    node_type = rec.content.get("node_type", "fact")
    record_node(home, episode_id=rec.episode_id or "", node_type=node_type, content=content,
                source_event_ids=rec.source_event_ids, derivation_method="manual",
                derivation_version="label-v1", supersedes=derived_id)
    return None


# -- JSONL interchange (external tool round-trip) ---------------------------

import json  # noqa: E402


def _episode_summary(ep: DerivedRecord, members: list[DerivedRecord]) -> str:
    """A short human description of an episode for the export line."""
    bits = [f"episode {ep.derived_id[:8]}", f"{len(ep.source_event_ids)} events"]
    kinds: dict[str, int] = {}
    for m in members:
        kinds[m.derived_type.value] = kinds.get(m.derived_type.value, 0) + 1
    if kinds:
        bits.append(", ".join(f"{n} {k}" for k, n in sorted(kinds.items())))
    models = ep.content.get("models")
    if models:
        bits.append("model " + "/".join(models if len(models) > 1 else models))
    return "  ·  ".join(bits)


def export_targets(home: Optional[Path] = None, *, kind: Optional[str] = None,
                   pending_only: bool = False) -> list[dict]:
    """Build the JSONL export objects: one per episode/node/relationship.

    Each: ``{id, kind, episode, content, source_snippet, classification, labels}``.
    ``pending_only`` drops targets that already carry a label (see
    :func:`latest_labels`). ``kind`` filters to one of episode/node/relationship.
    """
    home = home or napmem_home()
    superseded = _superseded_ids(home)
    labelled = latest_labels(home)
    rows: list[dict] = []
    for rec in sorted(iter_all_derived(home), key=lambda r: r.seq):
        if not _is_current(rec, superseded):
            continue
        if rec.content.get("label_verdict"):
            continue  # a label/correction is not itself a labelling target
        k = rec.derived_type.value
        if kind and k != kind:
            continue
        if pending_only and rec.derived_id in labelled:
            continue
        if rec.derived_type == DerivedKind.EPISODE:
            members = members_of_episode(home, rec.derived_id)
            content = _episode_summary(rec, members)
            snippet = ""
        else:
            content = rec.content
            snippet = rec.content.get("text", "") or ""
        rows.append({
            "id": rec.derived_id,
            "kind": k,
            "episode": rec.episode_id,
            "content": content,
            "source_snippet": snippet[:200],
            "classification": rec.classification.value,
            "labels": [labelled[rec.derived_id]] if rec.derived_id in labelled else [],
        })
    return rows


def import_labels(paths: list[Path], home: Optional[Path] = None) -> dict[str, int]:
    """Apply label lines from JSONL files. Returns counts ``{applied, skipped, errors}``.

    Each line: ``{id, verdict?, corrected_text?, note?, rating?}`` -- at least one
    of the last four. Latest-wins idempotency: an exact re-application (same id +
    verdict + corrected_text already recorded) is counted as skipped. Unknown
    ids and invalid lines are counted as errors and reported, never raised.
    """
    home = home or napmem_home()
    applied = skipped = errors = 0
    already = latest_labels(home)
    for p in paths:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                tid = obj["id"]
                verdict = obj.get("verdict")
                corrected = obj.get("corrected_text")
                note = obj.get("note")
                rating = obj.get("rating")
                if not any((verdict, corrected, note, rating is not None)):
                    errors += 1
                    continue
                prior = already.get(tid, {})
                if (verdict and prior.get("verdict") == verdict
                        and (corrected is None or prior.get("corrected_text") == corrected)):
                    skipped += 1
                    continue
                target = derived_by_id(home, tid)
                if target is None:
                    errors += 1
                    continue
                if target.derived_type == DerivedKind.EPISODE:
                    label_episode(home, tid, verdict or "confirm", note=note, rating=rating)
                else:
                    label_record(home, tid, verdict or ("correct" if corrected else "confirm"),
                                 corrected_text=corrected, reason=note)
                already[tid] = {"verdict": verdict, "corrected_text": corrected}
                applied += 1
            except Exception:  # noqa: BLE001 - a bad line is reported, not fatal
                errors += 1
    return {"applied": applied, "skipped": skipped, "errors": errors}
