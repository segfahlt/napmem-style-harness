"""One-keystroke feedback for a live chat: rate / correct the last answer, accept / reject / edit the last patch.

These are the explicit human signals the dataset compiler turns into training examples
(``docs/dataset-contract.md``). They write ordinary annotation events (``napmem.annotations``),
so nothing here is special-cased downstream; this module only finds *what* to annotate (the most
recent answer or file change in this chat session) and says what happened.

"The answer" is an assistant message **or** a ``finish`` tool call carrying the final answer
(``napmem.responses``): OpenHands delivers final answers that way.

Scale: ratings are 1-5. The dataset policy treats >= 4 as positive and <= 2 as negative by default.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from napmem.annotations import annotate
from napmem.events.envelope import EventEnvelope, EventType
from napmem.imports import _local_device_id
from napmem.query import iter_all_events, iter_segment_files, read_events_from_file
from napmem.responses import is_assistant_response

RATING_MIN, RATING_MAX = 1, 5
_PATCH_SIGNALS = (EventType.PATCH_ACCEPTED, EventType.PATCH_REJECTED, EventType.PATCH_EDITED, EventType.PATCH_REVERTED)
_ALL_SIGNALS = (EventType.USER_RATING, EventType.USER_CORRECTION, *_PATCH_SIGNALS)


@dataclass(frozen=True)
class Outcome:
    ok: bool
    message: str
    event: Optional[EventEnvelope] = None


def _own_segments(home: Path):
    device = _local_device_id(home)
    return list(reversed(iter_segment_files(home, device))) if device else []


def find_last(home: Path, session_id: str, matcher) -> Optional[EventEnvelope]:
    """The most recent event of this session (on this machine) satisfying ``matcher``."""
    for path in _own_segments(home):
        try:
            events = list(read_events_from_file(path))
        except Exception:
            continue  # a segment being written may end mid-line; the next call will see it whole
        for e in reversed(events):
            if e.session_id == session_id and matcher(e):
                return e
    return None


def last_answer(home: Path, session_id: str) -> Optional[EventEnvelope]:
    return find_last(home, session_id, is_assistant_response)


def last_patch(home: Path, session_id: str) -> Optional[EventEnvelope]:
    return find_last(home, session_id, lambda e: e.event_type == EventType.PATCH_PROPOSED)


def _existing(home: Path, target_id: str, *types: EventType) -> list[EventEnvelope]:
    wanted = set(types)
    return [e for e in iter_all_events(home) if e.event_type in wanted and target_id in e.references]


_NO_ANSWER = "no answer to give feedback on yet: let the assistant reply first"
_NO_PATCH = "no file change has been proposed in this session yet"


def rate_last(home: Path, session_id: str, score: int, note: Optional[str] = None) -> Outcome:
    if isinstance(score, bool) or not isinstance(score, int) or not RATING_MIN <= score <= RATING_MAX:
        return Outcome(False, f"a rating is a whole number {RATING_MIN}-{RATING_MAX} (>= 4 counts as good, <= 2 as bad)")
    target = last_answer(home, session_id)
    if target is None:
        return Outcome(False, _NO_ANSWER)
    prior = [e.payload.get("score") for e in _existing(home, target.event_id, EventType.USER_RATING)]
    if score in prior:
        return Outcome(True, f"already rated {score}: nothing new recorded")
    event = annotate(home, target.event_id, "rate", note=note, rating=score)
    msg = f"rated the last answer {score}/5"
    if prior:
        msg += (f" (it was also rated {sorted(p for p in prior if p is not None)}: conflicting ratings keep an answer "
                "out of training data)")
    return Outcome(True, msg, event)


def correct_last(home: Path, session_id: str, corrected: str, note: Optional[str] = None) -> Outcome:
    if not corrected or not corrected.strip():
        return Outcome(False, "give the corrected answer text")
    target = last_answer(home, session_id)
    if target is None:
        return Outcome(False, _NO_ANSWER)
    event = annotate(home, target.event_id, "correct", note=note, edited_content=corrected.strip())
    return Outcome(True, "recorded your correction of the last answer (a supervised example and a preference pair once the data is eligible)", event)


def patch_signal(home: Path, session_id: str, kind: str, edited: Optional[str] = None, note: Optional[str] = None) -> Outcome:
    if kind not in ("accept", "reject", "edit"):
        raise ValueError(kind)
    target = last_patch(home, session_id)
    if target is None:
        return Outcome(False, _NO_PATCH)
    if kind == "edit" and (not edited or not edited.strip()):
        return Outcome(False, "give the text you changed it to")
    event = annotate(home, target.event_id, kind, note=note, edited_content=edited.strip() if edited else None)
    path = target.payload.get("path")
    what = f" to {path}" if isinstance(path, str) and path else ""
    verb = {"accept": "accepted", "reject": "rejected", "edit": "recorded your edit of"}[kind]
    return Outcome(True, f"{verb} the last proposed change{what}", event)


def session_signals(home: Path, session_id: str) -> dict[str, int]:
    """Counts of the feedback given on this session's answers and patches (all devices)."""
    ids: set[str] = set()
    for path in _own_segments(home):
        try:
            ids.update(e.event_id for e in read_events_from_file(path) if e.session_id == session_id)
        except Exception:
            continue
    counts = {"rated_good": 0, "rated_bad": 0, "rated_other": 0, "corrected": 0, "accepted": 0, "rejected": 0, "edited": 0, "reverted": 0}
    for e in iter_all_events(home):
        if e.event_type not in _ALL_SIGNALS or not (ids & set(e.references)):
            continue
        if e.event_type == EventType.USER_RATING:
            s = e.payload.get("score")
            key = "rated_good" if isinstance(s, int) and s >= 4 else "rated_bad" if isinstance(s, int) and s <= 2 else "rated_other"
            counts[key] += 1
        else:
            key = {EventType.USER_CORRECTION: "corrected", EventType.PATCH_ACCEPTED: "accepted", EventType.PATCH_REJECTED: "rejected",
                   EventType.PATCH_EDITED: "edited", EventType.PATCH_REVERTED: "reverted"}[e.event_type]
            counts[key] += 1
    return counts
