"""Evaluate recorded decisions against human labels.

Reads ``decision.made`` and ``decision.labeled`` events (raw evidence -- this
never writes anything) and reports, per provider, how well its answers match
what the human said the decision should have been.

The decision under evaluation is the *memory gate*:
``{"needs_memory": bool, "scope": "none"|"repository"|"user"|"mixed"}``.

Why the metrics are shaped this way
-----------------------------------
A **false negative** (the provider said "no memory needed", the human says it
was) is the costly mistake: the assistant silently forgets something it knew.
A **false positive** only adds some noise to the prompt. The deterministic
baseline recalls on every turn, so by construction it has zero false
negatives; a model-based gate earns promotion only by matching that recall
coverage while being fast enough, over enough labelled turns.

Joining
-------
A label references one ``decision.made`` event (usually the applied one).
Every provider that answered the *same turn* (``payload.turn_id``) is scored
against that label, so shadow providers are evaluated on exactly the turns
the baseline was.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

from napmem.events.envelope import EventEnvelope, EventType
from napmem.query import iter_all_events

BASELINE_PROVIDER = "deterministic"

# Confidence buckets (basis points) for the calibration table.
_BUCKETS: list[tuple[str, int, int]] = [
    ("50-69%", 0, 6999),
    ("70-89%", 7000, 8999),
    ("90-100%", 9000, 10000),
]


@dataclass
class ProviderReport:
    provider: str
    models: list[str] = field(default_factory=list)
    labeled_turns: int = 0
    answered: int = 0
    unavailable: int = 0  # timeout / error / low_confidence with no decision
    gate_correct: int = 0
    exact_correct: int = 0
    true_positive: int = 0
    true_negative: int = 0
    false_negative: int = 0  # missed retrieval: the costly error
    false_positive: int = 0  # unnecessary retrieval: noise
    scope_correct: int = 0
    scope_total: int = 0
    latency_p50_ms: Optional[int] = None
    latency_p95_ms: Optional[int] = None
    mean_input_tokens: Optional[float] = None
    calibration: list[dict[str, Any]] = field(default_factory=list)

    @property
    def expected_positive(self) -> int:
        return self.true_positive + self.false_negative

    @property
    def expected_negative(self) -> int:
        return self.true_negative + self.false_positive

    @property
    def false_negative_rate(self) -> Optional[float]:
        return self.false_negative / self.expected_positive if self.expected_positive else None

    @property
    def false_positive_rate(self) -> Optional[float]:
        return self.false_positive / self.expected_negative if self.expected_negative else None

    @property
    def gate_accuracy(self) -> Optional[float]:
        return self.gate_correct / self.answered if self.answered else None

    def to_dict(self) -> dict[str, Any]:
        def r(x: Optional[float]) -> Optional[float]:
            return None if x is None else round(x, 4)

        return {
            "provider": self.provider,
            "models": self.models,
            "labeled_turns": self.labeled_turns,
            "answered": self.answered,
            "unavailable": self.unavailable,
            "gate_accuracy": r(self.gate_accuracy),
            "exact_accuracy": r(self.exact_correct / self.answered) if self.answered else None,
            "scope_accuracy": r(self.scope_correct / self.scope_total) if self.scope_total else None,
            "false_negative_rate": r(self.false_negative_rate),
            "false_positive_rate": r(self.false_positive_rate),
            "counts": {
                "true_positive": self.true_positive,
                "true_negative": self.true_negative,
                "false_negative": self.false_negative,
                "false_positive": self.false_positive,
            },
            "latency_p50_ms": self.latency_p50_ms,
            "latency_p95_ms": self.latency_p95_ms,
            "mean_input_tokens": r(self.mean_input_tokens),
            "calibration": self.calibration,
        }


@dataclass
class Verdict:
    provider: str
    status: str  # "PROMOTABLE" | "NOT_PROMOTABLE" | "INSUFFICIENT_DATA"
    reasons: list[str]


@dataclass
class EvaluationReport:
    decision_turns: int
    labeled_turns: int
    unlabeled_turns: int
    providers: list[ProviderReport]
    verdicts: list[Verdict]
    thresholds: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_turns": self.decision_turns,
            "labeled_turns": self.labeled_turns,
            "unlabeled_turns": self.unlabeled_turns,
            "thresholds": self.thresholds,
            "providers": [p.to_dict() for p in self.providers],
            "verdicts": [
                {"provider": v.provider, "status": v.status, "reasons": v.reasons}
                for v in self.verdicts
            ],
        }


def _percentile(values: list[int], pct: float) -> Optional[int]:
    """Nearest-rank percentile; None for an empty list."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def _gate(value: Any) -> Optional[tuple[bool, str]]:
    if not isinstance(value, dict):
        return None
    needs, scope = value.get("needs_memory"), value.get("scope")
    if not isinstance(needs, bool) or not isinstance(scope, str):
        return None
    return needs, scope


def evaluate_events(
    events: Iterable[EventEnvelope],
    *,
    min_labeled: int = 50,
    max_p95_ms: int = 1000,
) -> EvaluationReport:
    decisions: dict[str, EventEnvelope] = {}
    labels: list[EventEnvelope] = []
    for e in events:
        if e.event_type is EventType.DECISION_MADE:
            decisions[e.event_id] = e
        elif e.event_type is EventType.DECISION_LABELED:
            labels.append(e)

    # turn_id -> every decision.made for that turn
    by_turn: dict[str, list[EventEnvelope]] = {}
    for d in decisions.values():
        turn = d.payload.get("turn_id")
        if isinstance(turn, str):
            by_turn.setdefault(turn, []).append(d)

    # Newest label per turn wins (ordered by observed_at, then seq).
    label_for_turn: dict[str, tuple[bool, str]] = {}
    for lab in sorted(labels, key=lambda x: (x.observed_at, x.seq)):
        target = lab.references[0] if lab.references else lab.payload.get("target_event_id")
        decision = decisions.get(target) if isinstance(target, str) else None
        if decision is None:
            continue
        turn = decision.payload.get("turn_id")
        expected = _gate(lab.payload.get("expected_decision"))
        if isinstance(turn, str) and expected is not None:
            label_for_turn[turn] = expected

    reports: dict[str, ProviderReport] = {}
    latencies: dict[str, list[int]] = {}
    tokens: dict[str, list[int]] = {}
    calib: dict[str, dict[str, list[bool]]] = {}

    for turn, (exp_needs, exp_scope) in label_for_turn.items():
        for d in by_turn.get(turn, []):
            provider = str(d.payload.get("provider", "unknown"))
            rep = reports.setdefault(provider, ProviderReport(provider=provider))
            model = d.payload.get("model")
            if isinstance(model, str) and model not in rep.models:
                rep.models.append(model)
            rep.labeled_turns += 1

            got = _gate(d.payload.get("decision"))
            status = d.payload.get("status")
            if got is None or status not in ("ok",):
                rep.unavailable += 1
                continue

            rep.answered += 1
            got_needs, got_scope = got
            gate_ok = got_needs == exp_needs
            rep.gate_correct += int(gate_ok)
            rep.exact_correct += int(gate_ok and got_scope == exp_scope)
            if exp_needs and got_needs:
                rep.true_positive += 1
                rep.scope_total += 1
                rep.scope_correct += int(got_scope == exp_scope)
            elif exp_needs and not got_needs:
                rep.false_negative += 1
            elif not exp_needs and got_needs:
                rep.false_positive += 1
            else:
                rep.true_negative += 1

            lat = d.payload.get("latency_ms")
            if isinstance(lat, int):
                latencies.setdefault(provider, []).append(lat)
            tok = d.payload.get("input_tokens")
            if isinstance(tok, int):
                tokens.setdefault(provider, []).append(tok)
            conf = d.payload.get("confidence_bp")
            if isinstance(conf, int):
                for name, lo, hi in _BUCKETS:
                    if lo <= conf <= hi:
                        calib.setdefault(provider, {}).setdefault(name, []).append(gate_ok)
                        break

    for provider, rep in reports.items():
        lats = latencies.get(provider, [])
        rep.latency_p50_ms = _percentile(lats, 50)
        rep.latency_p95_ms = _percentile(lats, 95)
        toks = tokens.get(provider, [])
        rep.mean_input_tokens = sum(toks) / len(toks) if toks else None
        for name, _lo, _hi in _BUCKETS:
            outcomes = calib.get(provider, {}).get(name, [])
            if outcomes:
                rep.calibration.append(
                    {
                        "bucket": name,
                        "n": len(outcomes),
                        "accuracy": round(sum(outcomes) / len(outcomes), 4),
                    }
                )

    ordered = sorted(reports.values(), key=lambda r: (r.provider != BASELINE_PROVIDER, r.provider))
    baseline = reports.get(BASELINE_PROVIDER)
    verdicts = [_verdict(r, baseline, min_labeled, max_p95_ms) for r in ordered if r.provider != BASELINE_PROVIDER]

    labeled = len(label_for_turn)
    return EvaluationReport(
        decision_turns=len(by_turn),
        labeled_turns=labeled,
        unlabeled_turns=len(by_turn) - len([t for t in by_turn if t in label_for_turn]),
        providers=ordered,
        verdicts=verdicts,
        thresholds={"min_labeled": min_labeled, "max_p95_ms": max_p95_ms},
    )


def _verdict(
    rep: ProviderReport,
    baseline: Optional[ProviderReport],
    min_labeled: int,
    max_p95_ms: int,
) -> Verdict:
    """The agreed promotion bar: FN rate <= the always-recall baseline's,
    p95 added latency <= ``max_p95_ms``, over >= ``min_labeled`` labelled turns."""
    reasons: list[str] = []
    if rep.answered < min_labeled:
        return Verdict(
            rep.provider,
            "INSUFFICIENT_DATA",
            [f"only {rep.answered} answered labelled turn(s); need >= {min_labeled}"],
        )

    ok = True
    base_fn = baseline.false_negative_rate if baseline and baseline.false_negative_rate is not None else 0.0
    fn = rep.false_negative_rate
    if fn is None:
        reasons.append("no labelled turn needed memory, so missed retrievals cannot be measured")
        ok = False
    elif fn > base_fn:
        reasons.append(f"false-negative rate {fn:.1%} exceeds baseline {base_fn:.1%}")
        ok = False
    else:
        reasons.append(f"false-negative rate {fn:.1%} <= baseline {base_fn:.1%}")

    if rep.latency_p95_ms is None:
        reasons.append("no latency recorded")
        ok = False
    elif rep.latency_p95_ms > max_p95_ms:
        reasons.append(f"p95 latency {rep.latency_p95_ms}ms exceeds {max_p95_ms}ms")
        ok = False
    else:
        reasons.append(f"p95 latency {rep.latency_p95_ms}ms <= {max_p95_ms}ms")

    if rep.unavailable:
        reasons.append(f"{rep.unavailable} turn(s) had no usable answer (timeout/error) and fell back")

    return Verdict(rep.provider, "PROMOTABLE" if ok else "NOT_PROMOTABLE", reasons)


def evaluate_home(home: Path, **kwargs: Any) -> EvaluationReport:
    return evaluate_events(iter_all_events(home), **kwargs)


def render_text(report: EvaluationReport) -> str:
    def pct(x: Optional[float]) -> str:
        return "-" if x is None else f"{x:.0%}"

    lines = [
        f"decision turns: {report.decision_turns}   labelled: {report.labeled_turns}   "
        f"unlabelled: {report.unlabeled_turns}",
        "",
        f"{'provider':<16}{'n':>4}{'gate':>7}{'exact':>7}{'FN rate':>9}{'FP rate':>9}"
        f"{'scope':>7}{'p50ms':>7}{'p95ms':>7}{'unavail':>9}",
    ]
    for p in report.providers:
        d = p.to_dict()
        lines.append(
            f"{p.provider:<16}{p.answered:>4}{pct(d['gate_accuracy']):>7}{pct(d['exact_accuracy']):>7}"
            f"{pct(d['false_negative_rate']):>9}{pct(d['false_positive_rate']):>9}"
            f"{pct(d['scope_accuracy']):>7}{str(p.latency_p50_ms or '-'):>7}"
            f"{str(p.latency_p95_ms or '-'):>7}{p.unavailable:>9}"
        )
    if report.verdicts:
        lines += ["", f"promotion bar: FN rate <= baseline, p95 <= {report.thresholds['max_p95_ms']}ms, "
                      f">= {report.thresholds['min_labeled']} labelled turns"]
        for v in report.verdicts:
            lines.append(f"  {v.provider}: {v.status}")
            lines.extend(f"      - {r}" for r in v.reasons)
    if any(p.calibration for p in report.providers):
        lines += ["", "calibration (accuracy by stated confidence):"]
        for p in report.providers:
            for c in p.calibration:
                lines.append(f"  {p.provider:<14}{c['bucket']:>9}  n={c['n']:<4} accuracy={c['accuracy']:.0%}")
    return "\n".join(lines)


def dump_json(report: EvaluationReport) -> str:
    return json.dumps(report.to_dict(), indent=2, sort_keys=True)
