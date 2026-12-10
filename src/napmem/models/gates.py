"""Promotion gates (AGENTS.md "Evaluation and Promotion").

    Never promote a model merely because training completed or training loss decreased.

A candidate becomes the active model for a *purpose* (memory navigation, context
compilation, routing, evaluation, style) only if EVERY gate below passes and a human
confirms. :func:`check_promotable` is a pure function over the registry's recorded
evidence: it returns the list of failures; promotion proceeds only if it is empty.

The gates, matching the AGENTS.md promotion flow:

1. a candidate exists (training is *not* evidence of quality);
2. **held-out evaluation** on the permanent suites, using only examples from the dataset's
   ``eval/`` split and **none** of the examples the candidate was trained on;
3. **compared against baselines**: the untrained base model and, when one exists, the
   currently active version -- the candidate must beat each by a margin on the primary
   metric (a tie is not a win);
4. **regression and safety** checks recorded and all passing;
5. **shadow/canary** sessions recorded, enough of them, with no flagged problems;
6. cost/latency within bounds when bounds are configured;
7. **manual confirmation** (there is no automatic promotion path in this codebase);
8. rollback is always possible (the registry keeps the previous active version).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

from napmem.config import atomic_write_json, models_root
from napmem.osutil import read_text_shared

POLICY_VERSION = 1
EVAL_KINDS = ("permanent", "project", "regression", "safety")


class GatePolicyError(ValueError):
    pass


@dataclass(frozen=True)
class PromotionPolicy:
    required_kinds: tuple[str, ...] = ("permanent", "regression", "safety")
    min_improvement: float = 0.02          # absolute margin over EVERY baseline on the primary metric
    min_eval_examples: int = 30
    min_shadow_sessions: int = 20
    max_shadow_problems: int = 0
    max_latency_p95_ms: Optional[int] = None
    max_cost_micro_usd: Optional[int] = None
    version: int = POLICY_VERSION

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["required_kinds"] = sorted(self.required_kinds)
        return d


def parse_policy(raw: object) -> PromotionPolicy:
    if not isinstance(raw, dict):
        raise GatePolicyError("promotion policy must be a JSON object")
    default = PromotionPolicy()
    unknown = set(raw) - set(asdict(default))
    if unknown:
        raise GatePolicyError(f"unknown policy field(s): {', '.join(sorted(unknown))}")
    kinds = raw.get("required_kinds", list(default.required_kinds))
    if not isinstance(kinds, list) or not kinds or any(k not in EVAL_KINDS for k in kinds):
        raise GatePolicyError(f"required_kinds must be a non-empty list drawn from {', '.join(EVAL_KINDS)}")
    if "permanent" not in kinds:
        raise GatePolicyError("required_kinds must include 'permanent' (the permanent held-out suite is never optional)")

    def num(key, kind, lo):
        v = raw.get(key, getattr(default, key))
        if v is None and key.startswith("max_") and key in ("max_latency_p95_ms", "max_cost_micro_usd"):
            return None
        if isinstance(v, bool) or not isinstance(v, kind) or not math.isfinite(v) or v < lo:
            kind_name = "number" if isinstance(kind, tuple) else kind.__name__
            raise GatePolicyError(f"{key} must be a finite {kind_name} >= {lo}")
        return v

    return PromotionPolicy(
        required_kinds=tuple(kinds),
        min_improvement=float(num("min_improvement", (int, float), 0.0)),
        min_eval_examples=num("min_eval_examples", int, 1),
        min_shadow_sessions=num("min_shadow_sessions", int, 1),
        max_shadow_problems=num("max_shadow_problems", int, 0),
        max_latency_p95_ms=num("max_latency_p95_ms", int, 1),
        max_cost_micro_usd=num("max_cost_micro_usd", int, 0),
    )


def policy_path(home: Path) -> Path:
    return models_root(home) / "promotion_policy.json"


def load_policy(home: Optional[Path] = None) -> PromotionPolicy:
    from napmem.config import napmem_home

    home = home or napmem_home()
    try:
        text = read_text_shared(policy_path(home))
    except FileNotFoundError:
        return PromotionPolicy()
    try:
        return parse_policy(json.loads(text))
    except json.JSONDecodeError as exc:
        raise GatePolicyError(f"{policy_path(home)}: not valid JSON ({exc.msg})") from None


def save_policy(policy: PromotionPolicy, home: Path) -> Path:
    path = policy_path(home)
    atomic_write_json(path, policy.to_json(), 0o600)
    return path


def policy_hash(policy: PromotionPolicy) -> str:
    return hashlib.sha256(json.dumps(policy.to_json(), sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def check_promotable(
    candidate: dict[str, Any],
    evaluations: list[dict[str, Any]],
    shadows: list[dict[str, Any]],
    active: Optional[dict[str, Any]],
    policy: PromotionPolicy,
    confirmed: bool,
) -> list[str]:
    """Everything that currently blocks promotion (empty list == promotable)."""
    failures: list[str] = []
    if candidate.get("rejected"):
        failures.append("candidate was rejected")
    if not confirmed:
        failures.append("no manual confirmation (promotion is never automatic)")

    by_kind: dict[str, list[dict]] = {}
    for e in evaluations:
        by_kind.setdefault(e["kind"], []).append(e)

    for kind in policy.required_kinds:
        if kind not in by_kind:
            failures.append(f"no '{kind}' evaluation recorded")

    for e in by_kind.get("permanent", []) + by_kind.get("project", []):
        tag = f"{e['kind']} suite '{e['suite']}'"
        if e["n_examples"] < policy.min_eval_examples:
            failures.append(f"{tag}: only {e['n_examples']} example(s) (need >= {policy.min_eval_examples})")
        baselines = e.get("baselines", {})
        if "untrained" not in baselines:
            failures.append(f"{tag}: no untrained-baseline comparison")
        if active is not None:
            if "active" not in baselines:
                failures.append(f"{tag}: no comparison against the active version ({active['model_id']})")
            elif e.get("active_model_id") is not None and e["active_model_id"] != active["model_id"]:
                failures.append(
                    f"{tag}: active baseline comparison was against {e['active_model_id']}, not current active {active['model_id']}"
                )
        metric, higher = e["primary_metric"], e["higher_is_better"]
        score = e["metrics"].get(metric)
        for name, bmetrics in baselines.items():
            base = bmetrics.get(metric)
            if (
                score is None
                or base is None
                or isinstance(score, bool)
                or isinstance(base, bool)
                or not isinstance(score, (int, float))
                or not isinstance(base, (int, float))
                or not math.isfinite(score)
                or not math.isfinite(base)
            ):
                failures.append(f"{tag}: primary metric '{metric}' missing or non-finite for candidate or baseline '{name}'")
                continue
            delta = (score - base) if higher else (base - score)
            if not math.isfinite(delta) or delta < policy.min_improvement:
                failures.append(f"{tag}: does not beat baseline '{name}' by {policy.min_improvement} on {metric} (delta {delta:+.4f})")
        lat = e.get("latency_p95_ms")
        if policy.max_latency_p95_ms is not None and (
            lat is None
            or isinstance(lat, bool)
            or not isinstance(lat, (int, float))
            or not math.isfinite(lat)
            or lat > policy.max_latency_p95_ms
        ):
            failures.append(f"{tag}: p95 latency {lat} exceeds {policy.max_latency_p95_ms} ms")
        cost = e.get("cost_micro_usd")
        if policy.max_cost_micro_usd is not None and (
            cost is None
            or isinstance(cost, bool)
            or not isinstance(cost, (int, float))
            or not math.isfinite(cost)
            or cost > policy.max_cost_micro_usd
        ):
            failures.append(f"{tag}: cost {cost} exceeds {policy.max_cost_micro_usd} micro-USD")

    for kind in ("regression", "safety"):
        for e in by_kind.get(kind, []):
            failed = [c["name"] for c in e.get("checks", []) if not c.get("passed")]
            if failed or not e.get("checks"):
                failures.append(f"{kind} suite '{e['suite']}': " + (f"failing check(s): {', '.join(failed)}" if failed else "no checks recorded"))

    sessions = sum(s["sessions"] for s in shadows)
    problems = sum(s["problems"] for s in shadows)
    if sessions < policy.min_shadow_sessions:
        failures.append(f"only {sessions} shadow/canary session(s) recorded (need >= {policy.min_shadow_sessions})")
    if problems > policy.max_shadow_problems:
        failures.append(f"{problems} problem(s) flagged during shadow/canary (max {policy.max_shadow_problems})")
    return failures
