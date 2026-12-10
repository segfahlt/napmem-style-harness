"""The compiler: candidates in, gated examples out. One gate for everything.

Every candidate example, whichever builder made it, passes the same checks in this
module (builders enforce nothing, so a new builder cannot forget one):

1. **Eligibility** -- every source event must be usable per
   :class:`~napmem.datasets.governance.Governance` (unknown == excluded; invalidated,
   sensitive, excluded, ineligible and policy-excluded events are out).
2. **Provider terms** -- every model-generated piece must come from an allowed provider
   (``policy.allowed_providers``); unattributed model output is excluded unless the
   policy explicitly allows it. User-authored content needs no provider.
3. **Label strength** -- the weakest label must meet ``policy.min_label_strength``.
4. **Secrets** -- anything the *current* scrubber patterns still match excludes the
   example (or, if ``on_secret == "redact"``, is redacted in the dataset copy only).
5. **Split** -- the example inherits its group's permanent split from the ledger.
6. **No leakage** -- a training example whose content duplicates any evaluation
   example (even an otherwise-ineligible one) is excluded; so are duplicates within a
   split.

Nothing here mutates raw capture. The result carries enough detail (``excluded`` with
reasons and sources) to answer "why is this not in the dataset?".
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

from napmem.datasets.governance import Governance
from napmem.datasets.loader import Corpus, load_corpus
from napmem.datasets.policy import LABEL_STRENGTHS, DatasetPolicy
from napmem.datasets.products import BUILDERS, PRODUCTS, BuildContext, RawExample
from napmem.datasets.sessions import Session, build_sessions
from napmem.datasets.splits import SplitLedger
from napmem.events.scrubber import find_secret_patterns, redact_pure

COMPILER_VERSION = "1"
EXAMPLE_SCHEMA_VERSION = 1


def canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def content_hash(product: str, content: dict) -> str:
    return hashlib.sha256(canonical_json({"product": product, "content": content}).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Example:
    example_id: str
    product: str
    split: str                      # "train" | "holdout"
    group_key: str
    session_id: str
    content: dict
    labels: tuple[dict, ...]
    source_event_ids: tuple[str, ...]
    model_outputs: tuple[dict, ...]  # [{"event_id", "provider", "model"}]
    redactions: tuple[str, ...] = ()

    def to_json(self) -> dict:
        return {
            "schema_version": EXAMPLE_SCHEMA_VERSION,
            "example_id": self.example_id,
            "product": self.product,
            "split": self.split,
            "group_key": self.group_key,
            "session_id": self.session_id,
            "content": self.content,
            "labels": list(self.labels),
            "source_event_ids": list(self.source_event_ids),
            "model_outputs": list(self.model_outputs),
            "redactions": list(self.redactions),
        }


@dataclass(frozen=True)
class Excluded:
    product: str
    session_id: str
    reasons: tuple[str, ...]
    source_event_ids: tuple[str, ...]
    content_hash: str


@dataclass
class CompileResult:
    examples: list[Example] = field(default_factory=list)
    excluded: list[Excluded] = field(default_factory=list)
    policy_hash: str = ""
    snapshot_hash: str = ""
    ledger_tip: str = ""
    corpus: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    split_conflicts: list[str] = field(default_factory=list)
    anomalies: dict[str, list[str]] = field(default_factory=dict)

    def counts(self) -> dict:
        return {
            "examples": len(self.examples),
            "by_product_split": dict(sorted(Counter(f"{e.product}/{e.split}" for e in self.examples).items())),
            "excluded": len(self.excluded),
            "excluded_reasons": dict(sorted(Counter(r.split(":")[0] if r.startswith(("policy:", "invalidated")) else r for x in self.excluded for r in x.reasons).items())),
        }


def snapshot_hash(corpus: Corpus) -> str:
    lines = sorted(f"{e.event_id}:{e.integrity_hash}" for e in corpus.events.values())
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def group_key_for(session: Session, policy: DatasetPolicy) -> str:
    if policy.holdout_group_by == "repository" and session.repository:
        return f"repo:{session.repository}"
    return f"session:{session.session_id}"


def _rank(strength: str) -> int:
    return LABEL_STRENGTHS.index(strength)


def compile_examples(
    home,
    policy: DatasetPolicy,
    products: tuple[str, ...] = PRODUCTS,
    record_splits: bool = True,
) -> CompileResult:
    unknown = set(products) - set(PRODUCTS)
    if unknown:
        raise ValueError(f"unknown product(s): {', '.join(sorted(unknown))}")

    corpus = load_corpus(home)
    sessions = build_sessions(corpus)
    gov = Governance(corpus, sessions, policy)
    ledger = SplitLedger(home)  # raises LedgerCorruptError if it was tampered with
    result = CompileResult(
        policy_hash=policy.canonical_hash(),
        snapshot_hash=snapshot_hash(corpus),
        corpus=corpus.summary(),
        warnings=list(gov.warnings),
        anomalies={sid: s.anomalies for sid, s in sessions.items() if s.anomalies},
    )

    # Permanent split for every group seen (assigned on first sight, even with no examples yet).
    # Also guard against holdout_group_by switching (session <-> repository): if any session
    # was already recorded under the alternate key format, honor its prior split and record a conflict
    # if the new group would disagree.
    group_of = {sid: group_key_for(s, policy) for sid, s in sessions.items()}
    pinned_groups = {group_of[sid] for sid in gov.pinned_eval_sessions if sid in group_of}
    for sid, s in sessions.items():
        gk = group_of[sid]
        alt_keys = [f"session:{sid}"]
        if s.repository:
            alt_keys.append(f"repo:{s.repository}")
        for alt in alt_keys:
            if alt != gk:
                prior = ledger.get(alt)
                if prior is not None and prior.split == "holdout":
                    pinned_groups.add(gk)
    split_of: dict[str, str] = {}
    for gk in sorted(set(group_of.values())):
        decision = ledger.decide(gk, policy.holdout_bp, gk in pinned_groups, record=record_splits)
        split_of[gk] = decision.split
        if decision.conflict:
            result.split_conflicts.append(f"{gk}: {decision.conflict}")
    # Also check if a session previously trained under the alternate key would now land in holdout.
    for sid, s in sessions.items():
        gk = group_of[sid]
        alt_keys = [f"session:{sid}"] + ([f"repo:{s.repository}"] if s.repository else [])
        for alt in alt_keys:
            if alt != gk:
                prior = ledger.get(alt)
                if prior is not None and prior.split != split_of[gk]:
                    result.split_conflicts.append(
                        f"{gk}: session {sid} was previously assigned {prior.split!r} under {alt!r}"
                    )
    result.ledger_tip = ledger.tip

    ctx = BuildContext(home, corpus, sessions, policy)
    candidates: list[RawExample] = []
    for name in sorted(products):
        candidates.extend(BUILDERS[name](ctx))

    # Pre-gate content hashes (both pre- and post-redaction) of everything that falls in a holdout
    # group (eligible or not): the leakage guard must know about evaluation content even if it is
    # itself ineligible or redacted.
    holdout_hashes: set[str] = set()
    for c in candidates:
        if split_of[group_of[c.session_id]] == "holdout":
            holdout_hashes.add(content_hash(c.product, c.content))
            if policy.on_secret == "redact" and find_secret_patterns(c.content):
                redacted_content, _ = redact_pure(c.content)
                holdout_hashes.add(content_hash(c.product, redacted_content))

    seen_ids: dict[str, str] = {}
    # Process holdout candidates before train candidates so holdout examples are never bumped by
    # train duplicates.
    for c in sorted(
        candidates,
        key=lambda c: (
            0 if split_of[group_of[c.session_id]] == "holdout" else 1,
            c.product,
            content_hash(c.product, c.content),
            c.session_id,
        ),
    ):
        session = sessions[c.session_id]
        gk = group_of[c.session_id]
        split = split_of[gk]
        original_hash = content_hash(c.product, c.content)
        reasons: list[str] = []

        source_events = [corpus.events[i] for i in sorted(c.sources) if i in corpus.events]
        if len(source_events) != len(c.sources):
            reasons.append("missing_source_event")
        reasons.extend(gov.verdicts(source_events).reasons)

        model_outputs: list[dict] = []
        for eid in sorted(c.model_outputs):
            idx = session.index_of(eid)
            provider, model = session.model_before(idx) if idx is not None else (None, None)
            model_outputs.append({"event_id": eid, "provider": provider, "model": model})
            if provider is None:
                if not policy.allow_unattributed_model_output:
                    reasons.append("provider:unattributed")
            elif not policy.provider_allowed(provider, model):
                reasons.append(f"provider:{provider}:not_allowed")

        if not c.labels:
            reasons.append("label:none")
        elif any(_rank(l.strength) < _rank(policy.min_label_strength) for l in c.labels):
            reasons.append("label:below_min_strength")

        content, redactions = c.content, ()
        hits = find_secret_patterns(c.content)
        if hits:
            if policy.on_secret == "exclude":
                reasons.append("secret:" + ",".join(sorted(hits)))
            else:
                content, found = redact_pure(c.content)
                redactions = tuple(sorted(found))

        if split == "train" and original_hash in holdout_hashes:
            reasons.append("duplicate_of_holdout")

        final_hash = content_hash(c.product, content)
        if not reasons:
            if split == "train" and final_hash in holdout_hashes:
                reasons.append("duplicate_of_holdout")
            elif final_hash in seen_ids:
                reasons.append("duplicate")
        if reasons:
            result.excluded.append(Excluded(c.product, c.session_id, tuple(sorted(set(reasons))), tuple(sorted(c.sources)), original_hash))
            continue
        seen_ids[final_hash] = final_hash
        result.examples.append(Example(
            example_id=final_hash, product=c.product, split=split, group_key=gk, session_id=c.session_id,
            content=content, labels=tuple(l.to_json() for l in c.labels), source_event_ids=tuple(sorted(c.sources)),
            model_outputs=tuple(model_outputs), redactions=redactions,
        ))
    result.examples.sort(key=lambda e: (e.product, e.example_id))
    return result
