"""Products and the central gate, rule by rule (each test checks in AND out)."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from napmem.annotations import invalidate
from napmem.datasets.compiler import compile_examples
from napmem.datasets.policy import DatasetPolicy
from napmem.events.envelope import DataClassification, EventType, TrainingEligibility

from tests.unit.dataset_helpers import Builder

ELIGIBLE, UNKNOWN = TrainingEligibility.ELIGIBLE, TrainingEligibility.UNKNOWN
POL = DatasetPolicy(allowed_providers=("deepseek",), holdout_bp=0)
SECRET = "gh" + "p_" + "abcdefghijklmnopqrstuvwxyz0123"


def build(home: Path, policy: DatasetPolicy = POL, products=("sft", "preference", "verifiable", "decision", "trajectory"), **kw):
    return compile_examples(home, policy, products=products, **kw)


def by_product(res, product, split=None):
    return [e for e in res.examples if e.product == product and (split is None or e.split == split)]


def reasons(res, product):
    return sorted(r for x in res.excluded if x.product == product for r in x.reasons)


def convo(b: Builder, session="S1", provider="deepseek"):
    """model, q1, a1, q2, a2 -> returns (q1, a1, q2, a2)."""
    b.ev(EventType.SESSION_STARTED, session)
    b.model(provider, session=session)
    q1 = b.msg("user", "how do I reverse a list?", session)
    a1 = b.msg("assistant", "use list.reverse() or reversed()", session)
    q2 = b.msg("user", "and sort descending?", session)
    a2 = b.msg("assistant", "sorted(xs, reverse=True)", session)
    return q1, a1, q2, a2


# ── SFT ─────────────────────────────────────────────────────────────────────


def test_sft_needs_an_explicit_positive_rating_or_a_correction(napmem_home: Path):
    b = Builder(napmem_home)
    q1, a1, q2, a2 = convo(b)
    q3 = b.msg("user", "what about stable sorts?")
    a3 = b.msg("assistant", "sorted() is stable")
    b.rate(a2, 5)                                   # explicit positive -> accepted example
    b.rate(a3, 3)                                   # middling -> nothing
    q4 = b.msg("user", "and dedupe?")
    a4 = b.msg("assistant", "list(set(xs))")
    b.correct(a4, "list(dict.fromkeys(xs)) keeps order")
    b.msg("user", "thanks, moving on")              # passive continuation is NOT approval of a1/a3/a4
    b.flush()
    res = build(napmem_home, products=("sft",))
    sft = by_product(res, "sft")
    kinds = sorted(e.content["target"]["kind"] for e in sft)
    assert kinds == ["accepted", "corrected"]
    accepted = next(e for e in sft if e.content["target"]["kind"] == "accepted")
    assert accepted.content["target"]["content"] == "sorted(xs, reverse=True)"
    assert [m["role"] for m in accepted.content["messages"]] == ["user", "assistant", "user"]
    corrected = next(e for e in sft if e.content["target"]["kind"] == "corrected")
    assert corrected.content["target"]["content"].startswith("list(dict.fromkeys")
    assert all(l["strength"] == "explicit" and l["provenance"] for e in sft for l in e.labels)


def test_contradictory_ratings_produce_no_accepted_example(napmem_home: Path):
    b = Builder(napmem_home)
    _, _, _, a2 = convo(b)
    b.rate(a2, 5)
    b.rate(a2, 1)
    b.flush()
    assert by_product(build(napmem_home, products=("sft",)), "sft") == []


def test_provider_terms_gate_model_output_but_not_user_authored_targets(napmem_home: Path):
    b = Builder(napmem_home)
    q1 = b.msg("user", "first question")
    b.model("openai", "gpt-x")                      # provider NOT on the allowlist
    a1 = b.msg("assistant", "first answer")
    q2 = b.msg("user", "second question")
    a2 = b.msg("assistant", "second answer")
    b.correct(a1, "the human-written better answer")   # context = user message only
    b.rate(a2, 5)                                      # target is openai output, context has openai output
    b.flush()
    res = build(napmem_home, products=("sft",))
    sft = by_product(res, "sft")
    assert [e.content["target"]["kind"] for e in sft] == ["corrected"]      # user-authored target: allowed
    assert "provider:openai:not_allowed" in reasons(res, "sft")              # accepted openai output: blocked
    allowed = build(napmem_home, DatasetPolicy(allowed_providers=("openai/gpt-x",), holdout_bp=0), products=("sft",))
    assert sorted(e.content["target"]["kind"] for e in by_product(allowed, "sft")) == ["accepted", "corrected"]


def test_unattributed_model_output_is_excluded_unless_the_policy_allows_it(napmem_home: Path):
    b = Builder(napmem_home)
    b.msg("user", "q")
    a = b.msg("assistant", "a")                     # no model.request_metadata anywhere
    b.rate(a, 5)
    b.flush()
    assert by_product(build(napmem_home, products=("sft",)), "sft") == []
    assert "provider:unattributed" in reasons(build(napmem_home, products=("sft",)), "sft")
    lax = DatasetPolicy(allow_unattributed_model_output=True, holdout_bp=0)
    assert len(by_product(build(napmem_home, lax, products=("sft",)), "sft")) == 1


def test_ineligible_unknown_sensitive_and_invalidated_sources_exclude_the_example(napmem_home: Path):
    for case in ("unknown", "sensitive", "invalidated", "session_invalidated"):
        home = napmem_home / case
        b = Builder(home)
        b.model()
        q = b.msg("user", "q", eligible=UNKNOWN if case == "unknown" else ELIGIBLE,
                  classification=DataClassification.SENSITIVE if case == "sensitive" else DataClassification.UNCLASSIFIED)
        a = b.msg("assistant", "a")
        b.rate(a, 5)
        b.flush()
        assert len(by_product(build(home, products=("sft",)), "sft")) == (0 if case in ("unknown", "sensitive") else 1), case
        if case == "invalidated":
            invalidate(home, "event", q.event_id, reason="deleted")
        if case == "session_invalidated":
            invalidate(home, "session", "S1", reason="private")
        if case in ("invalidated", "session_invalidated"):
            assert by_product(build(home, products=("sft",)), "sft") == [], case


# ── preference ──────────────────────────────────────────────────────────────


def test_preference_pairs_from_corrections_edits_and_reject_then_accept(napmem_home: Path):
    b = Builder(napmem_home)
    q1, a1, q2, a2 = convo(b)
    b.correct(a2, "sorted(xs, key=lambda x: -x)")
    task = b.msg("user", "write the fix to util.py")
    p1 = b.ev(EventType.PATCH_PROPOSED, "S1", {"path": "util.py", "tool_name": "file_editor"}, artifact=b.artifact('{"new_str":"v1"}', "application/json"))
    b.ev(EventType.PATCH_REJECTED, "ANN", {"target_event_id": p1.event_id}, references=(p1.event_id,))
    p2 = b.ev(EventType.PATCH_PROPOSED, "S1", {"path": "util.py", "tool_name": "file_editor"}, artifact=b.artifact('{"new_str":"v2"}', "application/json"))
    b.ev(EventType.PATCH_ACCEPTED, "ANN", {"target_event_id": p2.event_id}, references=(p2.event_id,))
    task2 = b.msg("user", "now another file")
    p3 = b.ev(EventType.PATCH_PROPOSED, "S1", {"path": "other.py"}, artifact=b.artifact('{"new_str":"orig"}', "application/json"))
    b.ev(EventType.PATCH_EDITED, "ANN", {"target_event_id": p3.event_id}, references=(p3.event_id,), artifact=b.artifact("hand edited version"))
    p4 = b.ev(EventType.PATCH_PROPOSED, "S1", {"path": "same.py"}, artifact=b.artifact("identical"))
    b.ev(EventType.PATCH_EDITED, "ANN", {"target_event_id": p4.event_id}, references=(p4.event_id,), artifact=b.artifact("identical"))
    b.flush()
    res = build(napmem_home, products=("preference",))
    kinds = sorted(e.content["kind"] for e in by_product(res, "preference"))
    assert kinds == ["corrected", "edited_patch", "rejected_then_accepted"]      # the no-op edit made no pair
    rta = next(e for e in res.examples if e.content["kind"] == "rejected_then_accepted")
    assert '"v2"' in rta.content["chosen"] and '"v1"' in rta.content["rejected"]
    edit = next(e for e in res.examples if e.content["kind"] == "edited_patch")
    assert edit.content["chosen"] == "hand edited version" and edit.content["context"][0]["content"] == "now another file"


# ── verifiable ──────────────────────────────────────────────────────────────


def test_verifiable_patches_use_objective_outcomes_only(napmem_home: Path):
    b = Builder(napmem_home)
    b.model()
    b.msg("user", "fix the bug")
    ok = b.ev(EventType.PATCH_PROPOSED, "S1", {"path": "a.py"}, artifact=b.artifact('{"new_str":"good"}', "application/json"))
    b.ev(EventType.COMMAND_OUTCOME, "S1", {"category": "test", "is_error": False})
    bad = b.ev(EventType.PATCH_PROPOSED, "S1", {"path": "b.py"}, artifact=b.artifact('{"new_str":"bad"}', "application/json"))
    b.ev(EventType.COMMAND_OUTCOME, "S1", {"category": "test", "is_error": True})
    reverted = b.ev(EventType.PATCH_PROPOSED, "S1", {"path": "c.py"}, artifact=b.artifact('{"new_str":"later reverted"}', "application/json"))
    b.ev(EventType.COMMAND_OUTCOME, "S1", {"category": "lint", "is_error": False})
    b.ev(EventType.PATCH_REVERTED, "ANN", {"target_event_id": reverted.event_id}, references=(reverted.event_id,))
    untested = b.ev(EventType.PATCH_PROPOSED, "S1", {"path": "d.py"})                      # no outcome at all
    b.ev(EventType.COMMAND_OUTCOME, "S1", {"category": "command", "is_error": False})       # not a check
    b.ev(EventType.COMMAND_OUTCOME, "S1", {"category": "test"})                              # is_error missing
    b.flush()
    res = build(napmem_home, products=("verifiable",))
    v = by_product(res, "verifiable")
    rewards = sorted(e.content["outcome"]["reward"] for e in v)
    assert rewards == [-1, -1, 1] and len(v) == 3                      # untested patch produced nothing
    assert all(l["strength"] == "verified" for e in v for l in e.labels)
    assert next(e for e in v if e.content["outcome"]["reverted"]).content["outcome"]["reward"] == -1
    # raising the bar to explicit-only removes objective-only products
    strict = DatasetPolicy(allowed_providers=("deepseek",), holdout_bp=0, min_label_strength="explicit")
    assert by_product(build(napmem_home, strict, products=("verifiable",)), "verifiable") == []


# ── decision / context selection ────────────────────────────────────────────


def test_decision_examples_contain_only_user_words_and_the_human_label(napmem_home: Path):
    b = Builder(napmem_home)
    b.model(provider="whoever-not-allowed")
    b.msg("assistant", "SECRET-MODEL-OUTPUT must not appear")
    u = b.msg("user", "use the migration style we agreed")
    d = b.ev(EventType.DECISION_MADE, "S1", {"decision_type": "memory_gate", "provider": "snap", "decision": {"needs_memory": False}})
    b.ev(EventType.DECISION_LABELED, "ANN", {"target_event_id": d.event_id, "expected_decision": {"needs_memory": True, "scope": "repository"}}, references=(d.event_id,))
    b.flush()
    res = build(napmem_home, DatasetPolicy(holdout_bp=0), products=("decision",))        # NO allowed providers at all
    (ex,) = by_product(res, "decision")
    assert ex.content == {"decision_type": "memory_gate", "user_message": "use the migration style we agreed", "expected_decision": {"needs_memory": True, "scope": "repository"}}
    assert "SECRET-MODEL-OUTPUT" not in json.dumps(ex.content) and ex.model_outputs == ()


# ── trajectories ────────────────────────────────────────────────────────────


def traj(b: Builder, session: str, signal: str | None):
    b.model(session=session)
    b.msg("user", f"task for {session}", session)
    inv = b.ev(EventType.TOOL_INVOKED, session, {"tool_name": "terminal", "tool_call_id": f"c-{session}"}, artifact=b.artifact('{"command":"pytest"}', "application/json"))
    b.ev(EventType.TOOL_COMPLETED, session, {"tool_name": "terminal", "tool_call_id": f"c-{session}"}, parent=inv.event_id, artifact=b.artifact('{"out":"ok"}', "application/json"))
    a = b.msg("assistant", "done", session)
    if signal == "test_pass":
        b.ev(EventType.COMMAND_OUTCOME, session, {"category": "test", "is_error": False})
    elif signal == "test_fail":
        b.ev(EventType.COMMAND_OUTCOME, session, {"category": "test", "is_error": True})
    elif signal == "good":
        b.rate(a, 5)
    elif signal == "conflict":
        b.ev(EventType.COMMAND_OUTCOME, session, {"category": "test", "is_error": False})
        b.rate(a, 1)
    return a


def test_trajectories_need_a_real_signal_and_keep_failures_too(napmem_home: Path):
    b = Builder(napmem_home)
    for sid, sig in (("T1", None), ("T2", "test_pass"), ("T3", "test_fail"), ("T4", "good"), ("T5", "conflict")):
        traj(b, sid, sig)
    b.flush()
    res = build(napmem_home, products=("trajectory",))
    got = {e.session_id: e.content["outcome"] for e in by_product(res, "trajectory")}
    assert got == {"T2": "success", "T3": "failure", "T4": "success"}      # unlabeled T1 and conflicting T5 skipped
    step = by_product(res, "trajectory")[0].content["steps"][0]
    assert step["tool"] == "terminal" and step["status"] == "completed" and "pytest" in step["args"]


# ── label strength, secrets ─────────────────────────────────────────────────


def test_secret_handling_exclude_or_redact(napmem_home: Path):
    b = Builder(napmem_home)
    b.model()
    b.msg("user", f"deploy with {SECRET} please")
    a = b.msg("assistant", "ok")
    b.rate(a, 5)
    b.flush()
    res = build(napmem_home, products=("sft",))
    assert by_product(res, "sft") == [] and "secret:github_token" in reasons(res, "sft")
    redact = DatasetPolicy(allowed_providers=("deepseek",), holdout_bp=0, on_secret="redact")
    (ex,) = by_product(build(napmem_home, redact, products=("sft",)), "sft")
    assert SECRET not in json.dumps(ex.to_json()) and ex.redactions == ("github_token",)
    assert "[REDACTED:github_token]" in ex.content["messages"][0]["content"]


# ── split, holdout and leakage ──────────────────────────────────────────────


def test_pinned_sessions_become_eval_and_never_train(napmem_home: Path):
    from napmem.annotations import pin_eval

    b = Builder(napmem_home)
    for sid in ("S1", "S2"):
        b.model(session=sid)
        b.msg("user", f"question {sid}", sid)
        a = b.msg("assistant", f"answer {sid}", sid)
        b.rate(a, 5)
    b.flush()
    pin_eval(napmem_home, "S2")
    res = build(napmem_home, products=("sft",))
    assert {e.session_id: e.split for e in res.examples} == {"S1": "train", "S2": "holdout"}


def test_a_trained_group_can_never_be_pinned_afterwards(napmem_home: Path):
    from napmem.annotations import pin_eval

    b = Builder(napmem_home)
    b.model()
    b.msg("user", "q")
    a = b.msg("assistant", "a")
    b.rate(a, 5)
    b.flush()
    assert by_product(build(napmem_home, products=("sft",)), "sft", "train")        # trained on (ledger records train)
    pin_eval(napmem_home, "S1")
    res = build(napmem_home, products=("sft",))
    assert by_product(res, "sft", "train") and not by_product(res, "sft", "holdout")
    assert any("cannot un-train" in c for c in res.split_conflicts)


def test_duplicate_of_holdout_content_is_excluded_from_train_even_if_the_holdout_copy_is_ineligible(napmem_home: Path):
    from napmem.annotations import pin_eval

    b = Builder(napmem_home)
    for sid, elig in (("EVAL", UNKNOWN), ("TRAIN", ELIGIBLE)):              # identical conversations
        b.model(session=sid, eligible=elig)
        b.msg("user", "the very same question", sid, eligible=elig)
        a = b.msg("assistant", "the very same answer", sid, eligible=elig)
        b.rate(a, 5, eligible=ELIGIBLE)
    b.flush()
    pin_eval(napmem_home, "EVAL")
    res = build(napmem_home, products=("sft",))
    assert res.examples == []                                                # EVAL is ineligible; TRAIN duplicates it
    assert any("duplicate_of_holdout" in x.reasons for x in res.excluded)


def test_duplicates_within_a_split_are_collapsed(napmem_home: Path):
    b = Builder(napmem_home)
    for sid in ("A", "B"):
        b.model(session=sid)
        b.msg("user", "same q", sid)
        a = b.msg("assistant", "same a", sid)
        b.rate(a, 5)
    b.flush()
    res = build(napmem_home, products=("sft",))
    assert len(res.examples) == 1 and any("duplicate" in x.reasons for x in res.excluded)


def test_ledger_first_assignment_wins_across_compiles(napmem_home: Path):
    b = Builder(napmem_home)
    b.model(session="G1")
    b.msg("user", "q", "G1")
    a = b.msg("assistant", "a", "G1")
    b.rate(a, 5)
    b.flush()
    r1 = build(napmem_home, DatasetPolicy(allowed_providers=("deepseek",), holdout_bp=0), products=("sft",))
    r2 = build(napmem_home, DatasetPolicy(allowed_providers=("deepseek",), holdout_bp=5000), products=("sft",))
    assert r1.examples[0].split == r2.examples[0].split == "train"


def test_dry_run_does_not_touch_the_ledger(napmem_home: Path):
    from napmem.datasets.splits import SplitLedger

    b = Builder(napmem_home)
    b.msg("user", "q")
    b.flush()
    build(napmem_home, record_splits=False)
    assert len(SplitLedger(napmem_home)) == 0
    build(napmem_home)
    assert len(SplitLedger(napmem_home)) == 1


# ── determinism & misc ──────────────────────────────────────────────────────


def test_compilation_is_deterministic_and_independent_of_ingestion_order(napmem_home: Path, tmp_path: Path):
    b = Builder(napmem_home)
    q1, a1, q2, a2 = convo(b)
    b.rate(a2, 5)
    b.correct(a1, "a corrected first answer")
    b.ev(EventType.PATCH_PROPOSED, "S1", {"path": "x.py"}, artifact=b.artifact('{"new_str":"x"}', "application/json"))
    b.ev(EventType.COMMAND_OUTCOME, "S1", {"category": "test", "is_error": False})
    events = list(b.events)
    b.flush()
    base = build(napmem_home)
    again = build(napmem_home)
    assert [e.to_json() for e in base.examples] == [e.to_json() for e in again.examples]
    assert base.snapshot_hash == again.snapshot_hash and base.policy_hash == again.policy_hash

    for seed in range(3):
        home = tmp_path / f"h{seed}"
        shuffled = events[:]
        random.Random(seed).shuffle(shuffled)
        h = Builder(home)
        h.events = shuffled
        h.flush()
        # artifacts must exist in the shuffled home too
        from napmem.artifacts.store import ArtifactStore
        from napmem.config import artifacts_root

        for e in events:
            if e.artifact_ref is not None:
                src = ArtifactStore(artifacts_root(napmem_home)).get(e.artifact_ref.sha256)
                ArtifactStore(artifacts_root(home)).put(src, e.artifact_ref.content_type)
        other = build(home)
        assert [e.example_id for e in other.examples] == [e.example_id for e in base.examples]
        assert other.snapshot_hash == base.snapshot_hash


def test_unknown_product_is_rejected_and_subsets_work(napmem_home: Path):
    b = Builder(napmem_home)
    b.msg("user", "q")
    b.flush()
    with pytest.raises(ValueError, match="unknown product"):
        build(napmem_home, products=("nope",))
    assert build(napmem_home, products=("sft",)).examples == []


# ── the two holdout-leakage guards each cover a distinct case ───────────────


def _rated_pair(b: Builder, session: str, user_text: str, elig=ELIGIBLE):
    b.model(session=session)
    b.msg("user", user_text, session, eligible=elig)
    a = b.msg("assistant", "an answer", session, eligible=elig)
    b.rate(a, 5)


def test_leak_guard_catches_identical_content_that_still_contains_a_secret(napmem_home: Path):
    """Both copies hold the same (unredacted) secret: only the PRE-redaction guard sees the duplicate."""
    from napmem.annotations import pin_eval

    b = Builder(napmem_home)
    _rated_pair(b, "EVAL", f"use token {SECRET} now")
    _rated_pair(b, "TRAIN", f"use token {SECRET} now")
    b.flush()
    pin_eval(napmem_home, "EVAL")
    redact = DatasetPolicy(allowed_providers=("deepseek",), holdout_bp=0, on_secret="redact")
    res = build(napmem_home, redact, products=("sft",))
    assert [e.session_id for e in res.examples] == ["EVAL"]
    assert any(x.session_id == "TRAIN" and "duplicate_of_holdout" in x.reasons for x in res.excluded)


def test_leak_guard_catches_content_that_only_matches_after_redaction(napmem_home: Path):
    """Holdout text was scrubbed at capture; the train copy was captured before the pattern existed.
    Redaction makes them equal: only the POST-redaction guard sees the duplicate."""
    from napmem.annotations import pin_eval

    b = Builder(napmem_home)
    _rated_pair(b, "EVAL", "use token [REDACTED:github_token] now")
    _rated_pair(b, "TRAIN", f"use token {SECRET} now")
    b.flush()
    pin_eval(napmem_home, "EVAL")
    redact = DatasetPolicy(allowed_providers=("deepseek",), holdout_bp=0, on_secret="redact")
    res = build(napmem_home, redact, products=("sft",))
    assert [e.session_id for e in res.examples] == ["EVAL"]
    assert any(x.session_id == "TRAIN" and "duplicate_of_holdout" in x.reasons for x in res.excluded)


def test_builders_themselves_never_emit_unlabeled_examples(napmem_home: Path):
    """The central gate would also reject these ('label:none'); the builders must not rely on that."""
    from napmem.datasets.loader import load_corpus
    from napmem.datasets.products import BUILDERS, BuildContext
    from napmem.datasets.sessions import build_sessions

    b = Builder(napmem_home)
    traj(b, "T1", None)                                           # tools used, nothing rated or tested
    b.msg("user", "unrated chat")
    b.msg("assistant", "unrated answer")
    b.ev(EventType.PATCH_PROPOSED, "T1", {"path": "a.py"}, artifact=b.artifact("x"))     # no outcome
    b.flush()
    corpus = load_corpus(napmem_home)
    ctx = BuildContext(napmem_home, corpus, build_sessions(corpus), POL)
    for name, builder in BUILDERS.items():
        assert builder(ctx) == [], name


# ── OpenHands answers arrive as `finish` tool calls, not message.assistant ──


def test_finish_answers_are_the_assistants_responses_for_sft_context_and_preference(napmem_home: Path):
    """Regression: real OpenHands sessions have no message.assistant for the final answer, so no example was ever
    built and earlier answers vanished from conversation context."""
    b = Builder(napmem_home)
    b.model()
    b.msg("user", "how do I reverse a list?")
    first = b.finish("use list.reverse() or reversed()")
    b.msg("user", "and sort descending?")
    second = b.finish("sorted(xs, reverse=True)")
    b.rate(second, 5)
    b.msg("user", "what about stability?")
    third = b.finish("sorted() is stable")
    b.correct(third, "Python's sort is guaranteed stable (see the docs)")
    b.rate(first, 3)                                    # middling: no example for the first answer
    b.flush()
    res = build(napmem_home, products=("sft", "preference"))
    sft = {e.content["target"]["kind"]: e for e in by_product(res, "sft")}
    assert set(sft) == {"accepted", "corrected"}
    accepted = sft["accepted"]
    assert accepted.content["target"]["content"] == "sorted(xs, reverse=True)"
    roles = [(m["role"], m["content"]) for m in accepted.content["messages"]]
    assert roles == [("user", "how do I reverse a list?"), ("assistant", "use list.reverse() or reversed()"), ("user", "and sort descending?")]
    assert {"event_id": second.event_id, "provider": "deepseek", "model": "chat"} in [dict(m) for m in accepted.model_outputs]
    pref = by_product(res, "preference")
    assert len(pref) == 1 and pref[0].content["rejected"] == "sorted() is stable" and pref[0].content["chosen"].startswith("Python's sort")


def test_a_finish_without_a_message_is_not_an_answer(napmem_home: Path):
    b = Builder(napmem_home)
    b.model()
    b.msg("user", "q")
    art = b.artifact('{"kind": "FinishAction"}', "application/json")
    empty = b.ev(EventType.TOOL_INVOKED, "S1", {"tool_name": "finish"}, artifact=art)
    other = b.ev(EventType.TOOL_INVOKED, "S1", {"tool_name": "terminal"}, artifact=b.artifact('{"command":"ls"}', "application/json"))
    b.rate(empty, 5)
    b.rate(other, 5)
    b.flush()
    assert by_product(build(napmem_home, products=("sft",)), "sft") == []
