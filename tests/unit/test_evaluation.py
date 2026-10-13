from __future__ import annotations

import itertools
from datetime import datetime, timedelta, timezone

import pytest

from napmem.evaluation import evaluate_events
from napmem.events.envelope import EventEnvelope, EventType

_T0 = datetime(2026, 10, 13, 12, 0, 0, tzinfo=timezone.utc)
_counter = itertools.count(1)


def _ev(event_type: EventType, payload: dict, references: list[str] | None = None, **kw) -> EventEnvelope:
    n = next(_counter)
    return EventEnvelope.create(
        event_id=f"01JD{n:022d}",
        event_type=event_type,
        device_id="dev",
        session_id="sess",
        seq=n,
        observed_at=_T0 + timedelta(seconds=n),
        source_harness="cfpairagent",
        payload=payload,
        references=references or [],
        **kw,
    )


def _decision(turn: str, provider: str, needs: bool | None, scope: str = "none", *,
              status: str = "ok", conf: int | None = 9000, lat: int | None = 100,
              applied: bool = False, tokens: int | None = None) -> EventEnvelope:
    return _ev(
        EventType.DECISION_MADE,
        {
            "decision_id": f"d{next(_counter)}",
            "turn_id": turn,
            "decision_type": "memory_gate",
            "provider": provider,
            "model": f"{provider}-m",
            "mode": "baseline" if provider == "deterministic" else "shadow",
            "status": status,
            "decision": None if needs is None else {"needs_memory": needs, "scope": scope},
            "confidence_bp": conf,
            "latency_ms": lat,
            "input_tokens": tokens,
            "applied": applied,
        },
    )


def _label(target: EventEnvelope, needs: bool, scope: str) -> EventEnvelope:
    return _ev(
        EventType.DECISION_LABELED,
        {"target_event_id": target.event_id, "expected_decision": {"needs_memory": needs, "scope": scope}},
        references=[target.event_id],
    )


def _turn(turn: str, expected: tuple[bool, str], answers: dict[str, tuple[bool, str] | None], **kw):
    """One labelled turn; `answers` maps provider -> (needs, scope) or None (unavailable)."""
    events = []
    first = None
    for provider, ans in answers.items():
        d = _decision(
            turn,
            provider,
            None if ans is None else ans[0],
            "none" if ans is None else ans[1],
            status="timeout" if ans is None else "ok",
            applied=(provider == "deterministic"),
            **kw,
        )
        events.append(d)
        first = first or d
    events.append(_label(events[0], *expected))
    return events


def _by_provider(report):
    return {p.provider: p for p in report.providers}


def test_confusion_matrix_and_rates():
    events = []
    # 4 turns where memory IS needed: model gets 3 right, misses 1.
    for i, hit in enumerate([True, True, True, False]):
        events += _turn(f"t{i}", (True, "user"), {"deterministic": (True, "mixed"), "snap": (hit, "user" if hit else "none")})
    # 4 turns where memory is NOT needed: model gets 3 right, 1 unnecessary recall.
    for i, correct in enumerate([True, True, True, False]):
        events += _turn(f"n{i}", (False, "none"), {"deterministic": (True, "user"), "snap": (not correct, "user" if not correct else "none")})

    p = _by_provider(evaluate_events(events, min_labeled=1))
    snap = p["snap"]
    assert (snap.true_positive, snap.false_negative, snap.true_negative, snap.false_positive) == (3, 1, 3, 1)
    assert snap.false_negative_rate == pytest.approx(0.25)
    assert snap.false_positive_rate == pytest.approx(0.25)
    assert snap.gate_accuracy == pytest.approx(6 / 8)

    base = p["deterministic"]
    assert base.false_negative == 0 and base.false_negative_rate == 0.0
    assert base.false_positive == 4  # it recalls on every turn


def test_scope_accuracy_only_counts_turns_where_memory_was_needed():
    events = []
    events += _turn("a", (True, "repository"), {"snap": (True, "repository")})
    events += _turn("b", (True, "repository"), {"snap": (True, "user")})
    events += _turn("c", (False, "none"), {"snap": (False, "none")})
    snap = _by_provider(evaluate_events(events, min_labeled=1))["snap"]
    assert snap.scope_total == 2 and snap.scope_correct == 1
    assert snap.exact_correct == 2  # a and c


def test_unavailable_answers_are_counted_not_scored():
    events = _turn("a", (True, "user"), {"snap": None}) + _turn("b", (True, "user"), {"snap": (True, "user")})
    snap = _by_provider(evaluate_events(events, min_labeled=1))["snap"]
    assert snap.labeled_turns == 2 and snap.answered == 1 and snap.unavailable == 1
    assert snap.false_negative == 0  # a timeout is not a "no memory" answer


def test_label_on_any_decision_scores_every_provider_of_that_turn():
    d_base = _decision("t", "deterministic", True, "user", applied=True)
    d_snap = _decision("t", "snap", False, "none")
    events = [d_base, d_snap, _label(d_base, True, "user")]  # label points at the baseline event
    p = _by_provider(evaluate_events(events, min_labeled=1))
    assert p["snap"].false_negative == 1
    assert p["deterministic"].true_positive == 1


def test_newest_label_wins():
    d = _decision("t", "snap", False, "none")
    events = [d, _label(d, True, "user"), _label(d, False, "none")]
    snap = _by_provider(evaluate_events(events, min_labeled=1))["snap"]
    assert snap.true_negative == 1 and snap.false_negative == 0


def test_unlabeled_turns_are_reported_but_not_scored():
    labelled = _turn("a", (True, "user"), {"snap": (True, "user")})
    unlabeled = [_decision("b", "snap", True, "user")]
    r = evaluate_events(labelled + unlabeled, min_labeled=1)
    assert (r.decision_turns, r.labeled_turns, r.unlabeled_turns) == (2, 1, 1)
    assert _by_provider(r)["snap"].labeled_turns == 1


def test_latency_percentiles_and_tokens():
    events = []
    for i, lat in enumerate([100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]):
        events += _turn(f"t{i}", (True, "user"), {"snap": (True, "user")}, lat=lat, tokens=100 + i)
    snap = _by_provider(evaluate_events(events, min_labeled=1))["snap"]
    assert snap.latency_p50_ms == 500 and snap.latency_p95_ms == 1000
    assert snap.mean_input_tokens == pytest.approx(104.5)


def test_calibration_buckets():
    events = []
    events += _turn("a", (True, "user"), {"snap": (True, "user")}, conf=9500)
    events += _turn("b", (True, "user"), {"snap": (False, "none")}, conf=9500)
    events += _turn("c", (True, "user"), {"snap": (True, "user")}, conf=7500)
    cal = {c["bucket"]: c for c in _by_provider(evaluate_events(events, min_labeled=1))["snap"].calibration}
    assert cal["90-100%"]["n"] == 2 and cal["90-100%"]["accuracy"] == 0.5
    assert cal["70-89%"]["n"] == 1 and cal["70-89%"]["accuracy"] == 1.0


def _many(n_pos: int, n_neg: int, *, snap_misses: int = 0, lat: int = 200):
    events = []
    for i in range(n_pos):
        hit = i >= snap_misses
        events += _turn(f"p{i}", (True, "user"), {"deterministic": (True, "mixed"), "snap": (hit, "user" if hit else "none")}, lat=lat)
    for i in range(n_neg):
        events += _turn(f"q{i}", (False, "none"), {"deterministic": (True, "mixed"), "snap": (False, "none")}, lat=lat)
    return events


def test_verdict_insufficient_data():
    v = evaluate_events(_many(10, 10)).verdicts[0]
    assert v.provider == "snap" and v.status == "INSUFFICIENT_DATA"


def test_verdict_promotable_when_it_matches_baseline_recall_and_is_fast():
    v = evaluate_events(_many(30, 30)).verdicts[0]
    assert v.status == "PROMOTABLE", v.reasons


def test_verdict_not_promotable_on_any_missed_retrieval():
    v = evaluate_events(_many(30, 30, snap_misses=1)).verdicts[0]
    assert v.status == "NOT_PROMOTABLE"
    assert any("false-negative" in r for r in v.reasons)


def test_verdict_not_promotable_when_too_slow():
    v = evaluate_events(_many(30, 30, lat=1500)).verdicts[0]
    assert v.status == "NOT_PROMOTABLE"
    assert any("p95" in r for r in v.reasons)


def test_no_decisions_is_an_empty_report():
    r = evaluate_events([])
    assert r.decision_turns == 0 and r.providers == [] and r.verdicts == []


def test_malformed_label_is_ignored_not_fatal():
    d = _decision("t", "snap", True, "user")
    bad = _ev(EventType.DECISION_LABELED, {"target_event_id": d.event_id, "expected_decision": "yes"}, references=[d.event_id])
    r = evaluate_events([d, bad], min_labeled=1)
    assert r.labeled_turns == 0
