"""Candidate-example builders (AGENTS.md "useful dataset products").

Each builder turns reconstructed sessions into :class:`RawExample` *candidates*: the
content, every event it was built from (``sources``), which of those carry
model-generated content (``model_outputs``) and the labels with their strength and
provenance. Builders enforce **nothing** about eligibility, providers, secrets or the
split; the compiler gates every candidate the same way regardless of which builder
made it (``napmem.datasets.compiler``).

What is *never* built (AGENTS.md: "No complaint is not approval. Continuing a
conversation is not proof that the previous answer was correct."):

* an example from a response nobody rated, corrected, accepted or tested;
* an example whose only signal is silence or the session carrying on.

Label strengths: ``explicit`` = a human said so (rating, correction, edit, accept or
reject, decision label); ``verified`` = an objective check (a test, build or lint
result); ``inferred`` = anything weaker, which no builder currently emits.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Optional

from napmem.artifacts.render import is_textual, normalize_content_type, render_artifact_text
from napmem.artifacts.store import ArtifactStore
from napmem.config import artifacts_root
from napmem.datasets.loader import Corpus
from napmem.datasets.policy import DatasetPolicy
from napmem.datasets.sessions import Session, turns
from napmem.events.envelope import EventEnvelope, EventType
from napmem.responses import finish_message, is_assistant_response, is_finish_response

PRODUCTS = ("sft", "preference", "verifiable", "decision", "trajectory")
_CHECK_CATEGORIES = {"test", "build", "lint"}
_MAX_STEPS = 40
_MAX_ARG_CHARS = 2000
_MAX_RESULT_CHARS = 1000


@dataclass(frozen=True)
class Label:
    name: str
    value: Any
    strength: str                      # explicit | verified | inferred
    provenance: tuple[str, ...]        # event ids that justify the label

    def to_json(self) -> dict:
        return {"name": self.name, "value": self.value, "strength": self.strength, "provenance": sorted(self.provenance)}


@dataclass
class RawExample:
    product: str
    session_id: str
    content: dict
    sources: set[str] = field(default_factory=set)
    model_outputs: set[str] = field(default_factory=set)
    labels: list[Label] = field(default_factory=list)


class BuildContext:
    def __init__(self, home, corpus: Corpus, sessions: dict[str, Session], policy: DatasetPolicy):
        self.corpus, self.sessions, self.policy = corpus, sessions, policy
        self.artifacts = ArtifactStore(artifacts_root(home))
        self._refs: dict[str, list[EventEnvelope]] = {}
        for e in corpus.events.values():
            targets = set(e.references)
            t = e.payload.get("target_event_id")
            if isinstance(t, str):
                targets.add(t)
            for target in targets:
                self._refs.setdefault(target, []).append(e)
        for lst in self._refs.values():
            lst.sort(key=lambda e: e.event_id)

    # ── text access ─────────────────────────────────────────────────────────

    def artifact_text(self, event: EventEnvelope) -> Optional[str]:
        ref = event.artifact_ref
        if ref is None or not is_textual(ref.content_type):
            return None
        try:
            return render_artifact_text(normalize_content_type(ref.content_type), self.artifacts.get(ref.sha256))
        except Exception:
            return None  # not stored locally / corrupt: the example simply cannot be built

    def message_text(self, event: EventEnvelope) -> Optional[str]:
        if is_finish_response(event):  # the final answer lives inside the finish action's JSON artifact
            return finish_message(self.artifact_text(event)) or None
        text = self.artifact_text(event)
        if text is None and isinstance(event.payload.get("text"), str):
            text = event.payload["text"]
        return text if text and text.strip() else None

    def annotations(self, event_id: str, *types: EventType) -> list[EventEnvelope]:
        return [e for e in self._refs.get(event_id, []) if e.event_type in types]

    def patch_text(self, event: EventEnvelope) -> Optional[str]:
        text = self.artifact_text(event)
        if text:
            return text
        keep = {k: event.payload[k] for k in ("tool_name", "command", "path") if k in event.payload}
        return json.dumps(keep, sort_keys=True) if keep else None

    def user_message_before(self, session: Session, index: int) -> Optional[EventEnvelope]:
        for e in reversed(session.events[:index]):
            if e.event_type == EventType.MESSAGE_USER and self.message_text(e):
                return e
        return None

    def context(self, session: Session, upto: int) -> tuple[list[dict], set[str], set[str]]:
        """Most recent user/assistant messages before ``upto`` within the character budget."""
        picked: list[tuple[EventEnvelope, str, str]] = []
        used = 0
        for e in reversed(session.events[:upto]):
            if e.event_type != EventType.MESSAGE_USER and not is_assistant_response(e):
                continue
            text = self.message_text(e)
            if text is None:
                continue
            if used + len(text) > self.policy.max_context_chars and picked:
                break
            used += len(text)
            picked.append((e, "user" if e.event_type == EventType.MESSAGE_USER else "assistant", text))
        picked.reverse()
        msgs = [{"role": role, "content": text} for _, role, text in picked]
        sources = {e.event_id for e, _, _ in picked}
        outputs = {e.event_id for e, role, _ in picked if role == "assistant"}
        return msgs, sources, outputs


def _score(e: EventEnvelope) -> Optional[int]:
    s = e.payload.get("score")
    return s if isinstance(s, int) and not isinstance(s, bool) else None


# ── supervised: accepted or user-corrected responses ────────────────────────


def build_sft(ctx: BuildContext) -> list[RawExample]:
    out: list[RawExample] = []
    pol = ctx.policy
    for session in ctx.sessions.values():
        for i, a in enumerate(session.events):
            if not is_assistant_response(a):
                continue
            text = ctx.message_text(a)
            if text is None:
                continue
            msgs, csrc, cout = ctx.context(session, i)
            if not msgs:
                continue
            for corr in ctx.annotations(a.event_id, EventType.USER_CORRECTION):
                corrected = ctx.artifact_text(corr)
                if corrected and corrected.strip():
                    out.append(RawExample(
                        "sft", session.session_id,
                        {"messages": msgs, "target": {"role": "assistant", "content": corrected, "kind": "corrected"}},
                        sources=csrc | {a.event_id, corr.event_id}, model_outputs=set(cout),
                        labels=[Label("correction", "user_corrected", "explicit", (corr.event_id,))],
                    ))
            ratings = [(r, _score(r)) for r in ctx.annotations(a.event_id, EventType.USER_RATING)]
            scores = [s for _, s in ratings if s is not None]
            if scores and max(scores) >= pol.positive_rating_min and min(scores) > pol.negative_rating_max:
                best = max((r for r, s in ratings if s == max(scores)), key=lambda r: r.event_id)
                out.append(RawExample(
                    "sft", session.session_id,
                    {"messages": msgs, "target": {"role": "assistant", "content": text, "kind": "accepted"}},
                    sources=csrc | {a.event_id, best.event_id}, model_outputs=cout | {a.event_id},
                    labels=[Label("rating", max(scores), "explicit", (best.event_id,))],
                ))
    return out


# ── preference pairs: edited / corrected / rejected-then-replaced ───────────


def build_preference(ctx: BuildContext) -> list[RawExample]:
    out: list[RawExample] = []
    for session in ctx.sessions.values():
        events = session.events
        for i, e in enumerate(events):
            if is_assistant_response(e):
                rejected = ctx.message_text(e)
                msgs, csrc, cout = ctx.context(session, i)
                for corr in ctx.annotations(e.event_id, EventType.USER_CORRECTION):
                    chosen = ctx.artifact_text(corr)
                    if rejected and chosen and chosen.strip() and msgs and chosen.strip() != rejected.strip():
                        out.append(RawExample(
                            "preference", session.session_id,
                            {"context": msgs, "chosen": chosen, "rejected": rejected, "kind": "corrected"},
                            sources=csrc | {e.event_id, corr.event_id}, model_outputs=cout | {e.event_id},
                            labels=[Label("correction", "chosen_is_user_correction", "explicit", (corr.event_id,))],
                        ))
            elif e.event_type == EventType.PATCH_PROPOSED:
                proposal = ctx.patch_text(e)
                user = ctx.user_message_before(session, i)
                if not proposal or user is None:
                    continue
                task = ctx.message_text(user)
                for edit in ctx.annotations(e.event_id, EventType.PATCH_EDITED):
                    chosen = ctx.artifact_text(edit)
                    if chosen and chosen.strip() and chosen.strip() != proposal.strip():
                        out.append(RawExample(
                            "preference", session.session_id,
                            {"context": [{"role": "user", "content": task}], "chosen": chosen, "rejected": proposal, "kind": "edited_patch"},
                            sources={e.event_id, edit.event_id, user.event_id}, model_outputs={e.event_id},
                            labels=[Label("edit", "chosen_is_user_edit", "explicit", (edit.event_id,))],
                        ))
                rej = ctx.annotations(e.event_id, EventType.PATCH_REJECTED)
                path = e.payload.get("path")
                if rej and isinstance(path, str):
                    for later in events[i + 1:]:
                        if later.event_type != EventType.PATCH_PROPOSED or later.payload.get("path") != path:
                            continue
                        acc = ctx.annotations(later.event_id, EventType.PATCH_ACCEPTED)
                        better = ctx.patch_text(later)
                        if acc and better and better.strip() != proposal.strip():
                            out.append(RawExample(
                                "preference", session.session_id,
                                {"context": [{"role": "user", "content": task}], "chosen": better, "rejected": proposal, "kind": "rejected_then_accepted"},
                                sources={e.event_id, later.event_id, user.event_id, rej[0].event_id, acc[0].event_id},
                                model_outputs={e.event_id, later.event_id},
                                labels=[Label("reject_accept", "chosen_was_accepted", "explicit", (rej[0].event_id, acc[0].event_id))],
                            ))
                            break
    return out


# ── verifiable: a patch plus an objective test/build/lint outcome ───────────


def build_verifiable(ctx: BuildContext) -> list[RawExample]:
    out: list[RawExample] = []
    for session in ctx.sessions.values():
        events = session.events
        for i, p in enumerate(events):
            if p.event_type != EventType.PATCH_PROPOSED:
                continue
            patch = ctx.patch_text(p)
            user = ctx.user_message_before(session, i)
            if not patch or user is None:
                continue
            checks: list[tuple[EventEnvelope, str, bool]] = []
            for later in events[i + 1:]:
                if later.event_type in (EventType.PATCH_PROPOSED, EventType.MESSAGE_USER):
                    break
                if later.event_type == EventType.COMMAND_OUTCOME:
                    cat, err = later.payload.get("category"), later.payload.get("is_error")
                    if cat in _CHECK_CATEGORIES and isinstance(err, bool):
                        checks.append((later, cat, err))
            if not checks:
                continue
            reverted = ctx.annotations(p.event_id, EventType.PATCH_REVERTED)
            failed = any(err for _, _, err in checks) or bool(reverted)
            prov = tuple(sorted({c.event_id for c, _, _ in checks} | {r.event_id for r in reverted}))
            out.append(RawExample(
                "verifiable", session.session_id,
                {
                    "task": ctx.message_text(user), "patch": patch,
                    "outcome": {
                        "reward": -1 if failed else 1, "reverted": bool(reverted),
                        "checks": [{"category": cat, "failed": err} for _, cat, err in checks],
                    },
                },
                sources={p.event_id, user.event_id} | set(prov), model_outputs={p.event_id},
                labels=[Label("verified_outcome", "failure" if failed else "success", "verified", prov)],
            ))
    return out


# ── decision / context selection: human-labelled memory-gate decisions ──────


def build_decision(ctx: BuildContext) -> list[RawExample]:
    out: list[RawExample] = []
    for session in ctx.sessions.values():
        for i, d in enumerate(session.events):
            if d.event_type != EventType.DECISION_MADE:
                continue
            user = ctx.user_message_before(session, i)
            if user is None:
                continue
            for lab in ctx.annotations(d.event_id, EventType.DECISION_LABELED):
                expected = lab.payload.get("expected_decision")
                if not isinstance(expected, dict):
                    continue
                # Input is ONLY the user's own words: the provider-visible context may contain
                # model output we cannot attribute, so it is deliberately not included.
                out.append(RawExample(
                    "decision", session.session_id,
                    {
                        "decision_type": d.payload.get("decision_type"),
                        "user_message": ctx.message_text(user),
                        "expected_decision": expected,
                    },
                    sources={d.event_id, lab.event_id, user.event_id}, model_outputs=set(),
                    labels=[Label("human_decision_label", "expected_decision", "explicit", (lab.event_id,))],
                ))
    return out


# ── tool-navigation trajectories (successful AND unsuccessful) ──────────────


def build_trajectory(ctx: BuildContext) -> list[RawExample]:
    out: list[RawExample] = []
    pol = ctx.policy
    for session in ctx.sessions.values():
        for user, body in turns(session):
            task = ctx.message_text(user)
            if not task:
                continue
            invoked = [e for e in body if e.event_type == EventType.TOOL_INVOKED]
            if not invoked:
                continue
            results: dict[str, EventEnvelope] = {}
            for e in body:
                if e.event_type in (EventType.TOOL_COMPLETED, EventType.TOOL_FAILED, EventType.TOOL_DENIED):
                    key = e.payload.get("tool_call_id") or e.parent_event_id
                    if isinstance(key, str):
                        results[key] = e
            steps, sources, outputs = [], {user.event_id}, set()
            for inv in invoked[:_MAX_STEPS]:
                res = results.get(inv.payload.get("tool_call_id")) or results.get(inv.event_id)
                status = {EventType.TOOL_COMPLETED: "completed", EventType.TOOL_FAILED: "failed", EventType.TOOL_DENIED: "denied"}.get(
                    res.event_type if res else None, "unknown"
                )
                steps.append({
                    "tool": inv.payload.get("tool_name"),
                    "args": (ctx.artifact_text(inv) or "")[:_MAX_ARG_CHARS],
                    "status": status,
                    "result": ((ctx.artifact_text(res) if res else None) or "")[:_MAX_RESULT_CHARS],
                })
                sources.add(inv.event_id)
                outputs.add(inv.event_id)
                if res:
                    sources.add(res.event_id)
            labels: list[Label] = []
            checks = [e for e in body if e.event_type == EventType.COMMAND_OUTCOME
                      and e.payload.get("category") in _CHECK_CATEGORIES and isinstance(e.payload.get("is_error"), bool)]
            if checks:
                failed = any(e.payload["is_error"] for e in checks)
                labels.append(Label("verified_outcome", "failure" if failed else "success", "verified", tuple(e.event_id for e in checks)))
                sources.update(e.event_id for e in checks)
            rated: list[tuple[EventEnvelope, int]] = []
            for e in body:
                if is_assistant_response(e):
                    for r in ctx.annotations(e.event_id, EventType.USER_RATING):
                        if (s := _score(r)) is not None:
                            rated.append((r, s))
                            sources.update({e.event_id, r.event_id})
            if rated:
                pos = any(s >= pol.positive_rating_min for _, s in rated)
                neg = any(s <= pol.negative_rating_max for _, s in rated)
                if pos != neg:
                    labels.append(Label("rating_outcome", "success" if pos else "failure", "explicit", tuple(r.event_id for r, _ in rated)))
            if not labels:
                continue  # unlabeled = passive: never turned into a training signal
            values = {l.value for l in labels}
            if values == {"success", "failure"}:
                continue  # signals disagree: ambiguous, skip
            outcome = "success" if "success" in values else "failure"
            out.append(RawExample(
                "trajectory", session.session_id,
                {"user_message": task, "steps": steps, "outcome": outcome},
                sources=sources, model_outputs=outputs, labels=labels,
            ))
    return out


BUILDERS = {
    "sft": build_sft,
    "preference": build_preference,
    "verifiable": build_verifiable,
    "decision": build_decision,
    "trajectory": build_trajectory,
}
