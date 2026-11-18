from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from napmem.derived.query import iter_all_derived
from napmem.events.envelope import EventType
from napmem.memory import records as R
from napmem.recorder import EventRecorder

U = R.scope_user()
REPO = R.scope_repo("acme", "widgets")


def ev(home: Path, session: str = "s1", text: str = "evidence"):
    rec = EventRecorder(source_harness="openhands", session_id=session, home=home)
    e = rec.record(EventType.MESSAGE_USER, payload={"text": text})
    rec.close()
    return e


def snapshot(home: Path) -> dict[str, str]:
    return {r.derived_id: r.integrity_hash for r in iter_all_derived(home)}


def texts(home, **kw):
    return [r.text for r in R.current_records(home, **kw)]


# ── validation ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(record_type="nope"), dict(scope="everywhere"), dict(scope="repo:onlyone"), dict(text="  "),
        dict(statement="maybe"), dict(source_event_ids=[]), dict(valid_from="yesterday"),
        dict(valid_from="2026-01-02T00:00:00+00:00", valid_until="2026-01-01T00:00:00+00:00"), dict(derivation_method="magic"),
    ],
)
def test_invalid_proposals_are_rejected(napmem_home: Path, kwargs):
    e = ev(napmem_home)
    base = dict(text="a fact", record_type="fact", scope=U, source_event_ids=[e.event_id])
    base.update(kwargs)
    with pytest.raises(R.MemoryRecordError):
        R.propose_record(napmem_home, **base)
    assert snapshot(napmem_home) == {}


# ── reconciliation ──────────────────────────────────────────────────────────


def test_store_and_skip_duplicate(napmem_home: Path):
    e = ev(napmem_home)
    r1 = R.propose_record(napmem_home, "The team uses pytest.", "fact", U, [e.event_id])
    assert r1.action == "store" and r1.record.statement == "explicit" and r1.record.source_event_ids == (e.event_id,)
    before = snapshot(napmem_home)
    r2 = R.propose_record(napmem_home, "the team uses   PYTEST", "fact", U, [e.event_id])         # same words, same evidence
    assert r2.action == "skip_duplicate" and r2.record is None and r2.related == [r1.record.derived_id]
    assert snapshot(napmem_home) == before                                                         # nothing was written


def test_update_with_evidence_keeps_history_and_unions_provenance(napmem_home: Path):
    e1, e2 = ev(napmem_home, "s1"), ev(napmem_home, "s2")
    first = R.propose_record(napmem_home, "Deploys go through Railway", "fact", U, [e1.event_id], statement="inferred")
    before = snapshot(napmem_home)
    again = R.propose_record(napmem_home, "Deploys go through Railway", "fact", U, [e2.event_id], statement="explicit")
    assert again.action == "update_evidence" and again.record.statement == "explicit"
    assert set(again.record.source_event_ids) == {e1.event_id, e2.event_id}
    assert again.record.supersedes == first.record.derived_id
    current = R.current_records(napmem_home)
    assert [r.derived_id for r in current] == [again.record.derived_id]                            # one current record
    assert all(snapshot(napmem_home)[k] == v for k, v in before.items())                           # the old one is untouched, still there
    assert len(snapshot(napmem_home)) == 2


def test_supersede_by_key_preserves_the_old_statement(napmem_home: Path):
    e = ev(napmem_home)
    old_time = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
    old = R.propose_record(napmem_home, "Use tabs", "preference", U, [e.event_id], key="indent", valid_from=old_time)
    new = R.propose_record(napmem_home, "Use two spaces", "preference", U, [e.event_id], key="indent")
    assert new.action == "supersede" and new.record.supersedes == old.record.derived_id
    assert texts(napmem_home) == ["Use two spaces"]
    assert old.record.derived_id in snapshot(napmem_home)                                          # history preserved


def test_contradiction_is_recorded_never_silently_resolved(napmem_home: Path):
    e1, e2 = ev(napmem_home, "s1"), ev(napmem_home, "s2")
    explicit = R.propose_record(napmem_home, "Always run the linter first", "instruction", U, [e1.event_id], key="lint")
    inferred = R.propose_record(napmem_home, "Linting is optional", "instruction", U, [e2.event_id], statement="inferred", key="lint",
                                derivation_method="model", derivation_tool="fake")
    assert inferred.action == "contradict" and inferred.related == [explicit.record.derived_id]
    assert sorted(texts(napmem_home)) == ["Always run the linter first", "Linting is optional"]      # BOTH remain current
    pairs = R.unresolved_contradictions(napmem_home)
    assert [(a.text, b.text) for a, b in pairs] == [("Linting is optional", "Always run the linter first")]
    R.retire_record(napmem_home, inferred.record.derived_id, "the user confirmed linting is required")   # a human decides
    assert texts(napmem_home) == ["Always run the linter first"] and R.unresolved_contradictions(napmem_home) == []
    assert inferred.record.derived_id in snapshot(napmem_home)


def test_same_standing_older_candidate_is_a_contradiction_not_a_replacement(napmem_home: Path):
    e = ev(napmem_home)
    R.propose_record(napmem_home, "Port is 8080", "fact", U, [e.event_id], key="port")
    older = (datetime.now(timezone.utc) - timedelta(days=3)).isoformat()
    res = R.propose_record(napmem_home, "Port is 9090", "fact", U, [e.event_id], key="port", valid_from=older)
    assert res.action == "contradict" and len(texts(napmem_home)) == 2


def test_merge_near_duplicates_keeps_the_longer_wording(napmem_home: Path):
    e1, e2 = ev(napmem_home, "s1"), ev(napmem_home, "s2")
    a = R.propose_record(napmem_home, "we always squash merge pull requests into main", "instruction", U, [e1.event_id])
    b = R.propose_record(napmem_home, "we always squash merge pull requests into main branch", "instruction", U, [e2.event_id])
    assert b.action == "merge" and b.record.text.endswith("main branch") and b.record.supersedes == a.record.derived_id
    assert set(b.record.source_event_ids) == {e1.event_id, e2.event_id} and len(R.current_records(napmem_home)) == 1
    unrelated = R.propose_record(napmem_home, "releases are cut on fridays", "instruction", U, [e1.event_id])
    assert unrelated.action == "store" and len(R.current_records(napmem_home)) == 2


def test_one_event_never_becomes_a_stable_preference(napmem_home: Path):
    e1, e1b, e2 = ev(napmem_home, "s1", "a"), ev(napmem_home, "s1", "b"), ev(napmem_home, "s2", "c")
    one = R.propose_record(napmem_home, "prefers dark mode", "preference", U, [e1.event_id, e1b.event_id], statement="inferred", derivation_method="model")
    assert one.record.record_type == "event" and "at least 2 sessions" in one.note          # same session twice is still one session
    two = R.propose_record(napmem_home, "prefers vim keybindings", "preference", U, [e1.event_id, e2.event_id], statement="inferred", derivation_method="model")
    assert two.record.record_type == "preference"
    explicit = R.propose_record(napmem_home, "prefers tabs", "preference", U, [e1.event_id])         # the user said so
    assert explicit.record.record_type == "preference"


def test_scopes_are_isolated_and_expiry_hides_records(napmem_home: Path):
    e = ev(napmem_home)
    a = R.propose_record(napmem_home, "uses postgres", "fact", REPO, [e.event_id])
    b = R.propose_record(napmem_home, "uses postgres", "fact", U, [e.event_id])
    assert a.action == b.action == "store"                                                    # same words, different scope: no dedupe
    assert [r.scope for r in R.current_records(napmem_home, scope=REPO)] == [REPO]
    past = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
    long_ago = (datetime.now(timezone.utc) - timedelta(days=9)).isoformat()
    R.propose_record(napmem_home, "temporary freeze", "constraint", U, [e.event_id], valid_from=long_ago, valid_until=past)
    assert "temporary freeze" not in texts(napmem_home) and "temporary freeze" in texts(napmem_home, include_expired=True)


def test_retire_requires_a_current_record(napmem_home: Path):
    with pytest.raises(R.MemoryRecordError):
        R.retire_record(napmem_home, "nope", "x")


# ── profiles ────────────────────────────────────────────────────────────────


def test_profile_is_deterministic_idempotent_versioned_and_lists_contradictions(napmem_home: Path):
    e = ev(napmem_home)
    for text, t, key in (("uses pytest", "fact", None), ("Use tabs", "preference", "indent"), ("Run the linter", "instruction", "lint")):
        R.propose_record(napmem_home, text, t, U, [e.event_id], key=key)
    R.propose_record(napmem_home, "Linting is optional", "instruction", U, [e.event_id], statement="inferred", key="lint")
    R.propose_record(napmem_home, "uses django", "fact", REPO, [e.event_id])                     # other scope: not in the user profile
    p1, changed1 = R.build_profile(napmem_home, U)
    assert changed1 and [x["type"] for x in p1.content["entries"]] == ["fact", "preference", "instruction", "instruction"]
    assert "uses django" not in str(p1.content) and len(p1.content["contradictions"]) == 1
    assert p1.source_derived_ids and p1.source_event_ids == [e.event_id]
    p2, changed2 = R.build_profile(napmem_home, U)
    assert not changed2 and p2.derived_id == p1.derived_id                                      # idempotent: nothing written
    R.propose_record(napmem_home, "deploys on railway", "fact", U, [e.event_id])
    p3, changed3 = R.build_profile(napmem_home, U)
    assert changed3 and p3.supersedes == p1.derived_id and len(p3.content["entries"]) == 5      # versioned
    trunc, _ = R.build_profile(napmem_home, U, max_entries=2)
    assert trunc.content["truncated"] and len(trunc.content["entries"]) == 2
    with pytest.raises(R.MemoryRecordError):
        R.build_profile(napmem_home, "galaxy")


def test_profile_order_does_not_depend_on_insertion_order(napmem_home: Path, tmp_path: Path):
    items = [("alpha fact", "fact"), ("beta pref", "preference"), ("gamma rule", "instruction"), ("delta fact", "fact")]
    results = []
    for n, order in enumerate((items, list(reversed(items)))):
        home = tmp_path / f"h{n}"
        e = ev(home)
        for text, t in order:
            R.propose_record(home, text, t, U, [e.event_id])
        profile, _ = R.build_profile(home, U)
        results.append([(x["type"], x["text"]) for x in profile.content["entries"]])
    assert results[0] == results[1]


# ── topic tracks ────────────────────────────────────────────────────────────


def test_topic_track_shows_how_a_subject_changed_over_time(napmem_home: Path):
    e = ev(napmem_home)
    early = (datetime.now(timezone.utc) - timedelta(days=20)).isoformat()
    R.propose_record(napmem_home, "database is sqlite", "fact", REPO, [e.event_id], key="db", topic="database", valid_from=early)
    R.propose_record(napmem_home, "database is postgres", "fact", REPO, [e.event_id], key="db", topic="database")
    R.propose_record(napmem_home, "prefers pgbouncer", "preference", U, [e.event_id], topic="database")
    R.propose_record(napmem_home, "unrelated", "fact", U, [e.event_id], topic="other")
    track, changed = R.update_topic_track(napmem_home, "database")
    assert changed and [t["text"] for t in track.content["timeline"]] == ["database is sqlite", "database is postgres", "prefers pgbouncer"]
    assert [t["current"] for t in track.content["timeline"]] == [False, True, True]               # history visible, current marked
    again, changed2 = R.update_topic_track(napmem_home, "database")
    assert not changed2 and again.derived_id == track.derived_id
    assert R.update_topic_track(napmem_home, "no such topic") == (None, False)
    R.propose_record(napmem_home, "database backups nightly", "fact", REPO, [e.event_id], topic="database")
    newer, changed3 = R.update_topic_track(napmem_home, "database")
    assert changed3 and newer.supersedes == track.derived_id and len(newer.content["timeline"]) == 4


# ── problem queue ───────────────────────────────────────────────────────────


def test_problem_queue_is_reviewable_and_never_edits_the_record(napmem_home: Path):
    e = ev(napmem_home)
    rec = R.propose_record(napmem_home, "the build uses bazel", "fact", U, [e.event_id]).record
    before = snapshot(napmem_home)
    p = R.report_problem(napmem_home, rec.derived_id, "wrong", "we moved to gradle", reporter="model")
    assert p.derivation_method == "model" and p.content["status"] == "open"
    assert [x.derived_id for x in R.list_problems(napmem_home)] == [p.derived_id]
    assert R.current_records(napmem_home)[0].derived_id == rec.derived_id                          # the record is untouched
    assert all(snapshot(napmem_home)[k] == v for k, v in before.items())
    done = R.resolve_problem(napmem_home, p.derived_id, "retired it")
    assert done.supersedes == p.derived_id and R.list_problems(napmem_home) == [] and len(R.list_problems(napmem_home, open_only=False)) == 1
    for bad in (lambda: R.report_problem(napmem_home, "missing", "wrong"), lambda: R.report_problem(napmem_home, rec.derived_id, "bogus"),
                lambda: R.report_problem(napmem_home, rec.derived_id, "wrong", reporter="robot"), lambda: R.resolve_problem(napmem_home, "nope", "x")):
        with pytest.raises(R.MemoryRecordError):
            bad()


def test_history_is_never_rewritten_by_any_operation(napmem_home: Path):
    e1, e2 = ev(napmem_home, "s1"), ev(napmem_home, "s2")
    seen: dict[str, str] = {}
    steps = [
        lambda: R.propose_record(napmem_home, "x runs on node 20", "fact", U, [e1.event_id], key="node"),
        lambda: R.propose_record(napmem_home, "x runs on node 22", "fact", U, [e2.event_id], key="node"),
        lambda: R.propose_record(napmem_home, "x runs on node 22", "fact", U, [e1.event_id]),
        lambda: R.propose_record(napmem_home, "linting required always", "instruction", U, [e1.event_id], key="lint"),
        lambda: R.propose_record(napmem_home, "linting optional", "instruction", U, [e2.event_id], statement="inferred", key="lint"),
        lambda: R.build_profile(napmem_home, U),
        lambda: R.update_topic_track(napmem_home, "none"),
    ]
    for step in steps:
        step()
        now = snapshot(napmem_home)
        assert all(now[k] == v for k, v in seen.items()), "an existing record changed or vanished"
        seen = now
    assert len(seen) >= 6


def test_provenance_must_be_a_real_event(napmem_home: Path):
    with pytest.raises(R.MemoryRecordError, match="not found locally"):
        R.propose_record(napmem_home, "a fact", "fact", U, ["01NOSUCHEVENT0000000000000"])
    assert snapshot(napmem_home) == {}
