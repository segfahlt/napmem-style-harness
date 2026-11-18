from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from napmem.annotations import invalidate, pin_eval, revoke, set_eligibility
from napmem.datasets.governance import Governance
from napmem.datasets.loader import load_corpus
from napmem.datasets.policy import DatasetPolicy, PolicyError, load_policy, parse_policy, save_policy
from napmem.datasets.sessions import build_sessions, turns
from napmem.datasets.splits import LedgerCorruptError, SplitLedger, hash_bucket, rule_split
from napmem.events.envelope import ArtifactRef, DataClassification, EventType, TrainingEligibility
from napmem.query import iter_all_events

from tests.unit.dataset_helpers import Builder

ELIGIBLE = TrainingEligibility.ELIGIBLE
UNKNOWN = TrainingEligibility.UNKNOWN


def gov(home: Path, policy: DatasetPolicy | None = None) -> Governance:
    corpus = load_corpus(home)
    return Governance(corpus, build_sessions(corpus), policy or DatasetPolicy())


# ── policy ──────────────────────────────────────────────────────────────────


def test_policy_defaults_are_fail_closed():
    p = DatasetPolicy()
    assert p.default_eligibility == "unknown"
    assert p.allowed_providers == () and not p.provider_allowed("deepseek", "m")
    assert p.on_secret == "exclude" and p.min_label_strength == "verified"
    assert not p.allow_unattributed_model_output


def test_policy_round_trip_hash_and_provider_matching(napmem_home: Path):
    p = DatasetPolicy(allowed_providers=("deepseek", "openai/gpt-x"), exclude_paths=("secrets/*",), holdout_bp=500)
    assert parse_policy(p.to_json()) == p
    assert p.canonical_hash() == parse_policy(p.to_json()).canonical_hash()
    assert p.canonical_hash() != DatasetPolicy().canonical_hash()
    assert p.provider_allowed("deepseek", "anything") and p.provider_allowed("openai", "gpt-x")
    assert not p.provider_allowed("openai", "gpt-y") and not p.provider_allowed(None, "x")
    save_policy(p, napmem_home)
    assert load_policy(napmem_home) == p


def test_missing_policy_file_means_restrictive_defaults(napmem_home: Path):
    assert load_policy(napmem_home) == DatasetPolicy()


@pytest.mark.parametrize(
    "raw",
    [
        [], {"nope": 1}, {"default_eligibility": "yes"}, {"holdout_bp": -1}, {"holdout_bp": 9999},
        {"holdout_bp": True}, {"allowed_providers": "deepseek"}, {"exclude_paths": [""]}, {"on_secret": "ignore"},
        {"min_label_strength": "weak"}, {"max_context_chars": 5}, {"positive_rating_min": 2, "negative_rating_max": 3}, {"version": 2}, {"allow_unattributed_model_output": "y"},
    ],
)
def test_malformed_policies_are_rejected(raw):
    with pytest.raises(PolicyError):
        parse_policy(raw)


# ── loader ──────────────────────────────────────────────────────────────────


def test_loader_reads_all_devices_and_counts(napmem_home: Path):
    a, b = Builder(napmem_home, "dev-A"), Builder(napmem_home, "dev-B")
    a.ev(EventType.MESSAGE_USER, "S1", {"text": "hi"})
    b.ev(EventType.MESSAGE_USER, "S2", {"text": "yo"})
    a.flush(); b.flush()
    c = load_corpus(napmem_home)
    assert len(c.events) == 2 and c.files_scanned == 2 and not c.quarantined and not c.conflicts


def test_loader_dedups_identical_copies_and_drops_conflicting_ones(napmem_home: Path):
    a = Builder(napmem_home, "dev-A")
    good = a.ev(EventType.MESSAGE_USER, "S1", {"text": "same"}, event_id="E-SAME")
    a.flush()
    a.events = [good]; a.flush()                       # the same event in a second segment
    c = load_corpus(napmem_home)
    assert len(c.events) == 1 and c.duplicates == 1

    b = Builder(napmem_home, "dev-B")
    b.ev(EventType.MESSAGE_USER, "S1", {"text": "A"}, event_id="E-CONFLICT", seq=1)
    b.flush()
    a2 = Builder(napmem_home, "dev-B")
    a2.ev(EventType.MESSAGE_USER, "S1", {"text": "B"}, event_id="E-CONFLICT", seq=2)
    a2.flush()
    c = load_corpus(napmem_home)
    assert "E-CONFLICT" not in c.events and c.conflicts == ["E-CONFLICT"]
    assert any(q.reason.startswith("conflicting") for q in c.quarantined)


def test_loader_quarantines_tampered_truncated_and_unreadable(napmem_home: Path):
    from napmem.config import events_root

    a = Builder(napmem_home, "dev-A")
    a.ev(EventType.MESSAGE_USER, "S1", {"text": "keep me"})
    a.ev(EventType.MESSAGE_USER, "S1", {"text": "tamper me"})
    a.flush()
    part = events_root(napmem_home) / "dev-A" / "2026" / "11" / "01" / "01JTAMPER0000000000000000AA.jsonl.part"
    part.parent.mkdir(parents=True, exist_ok=True)
    good_line = json.loads(next(iter_all_events(napmem_home)).model_dump_json())
    forged = dict(good_line, event_id="E-FORGED", payload={"text": "forged"})        # hash no longer matches
    part.write_bytes(json.dumps(forged).encode() + b"\n" + b'{"truncated": tru')
    (part.parent / "01JBAD00000000000000000000.jsonl.zst").write_bytes(b"not zstd")
    c = load_corpus(napmem_home)
    reasons = sorted(q.reason for q in c.quarantined)
    assert "E-FORGED" not in c.events
    assert "integrity hash mismatch" in reasons
    assert "invalid or truncated envelope" in reasons
    assert any(r.startswith("unreadable segment") for r in reasons)
    assert len(c.events) == 2  # the two honest events survived


# ── sessions ────────────────────────────────────────────────────────────────


def test_session_order_follows_seq_not_timestamps_and_reports_clock_regression(napmem_home: Path):
    from datetime import timedelta

    from tests.unit.dataset_helpers import T0

    b = Builder(napmem_home)
    first = b.ev(EventType.MESSAGE_USER, "S1", {"text": "one"}, at=T0 + timedelta(hours=5))   # later clock, earlier seq
    second = b.ev(EventType.MESSAGE_ASSISTANT, "S1", {"text": "two"}, at=T0)
    b.flush()
    s = build_sessions(load_corpus(napmem_home))["S1"]
    assert [e.event_id for e in s.events] == [first.event_id, second.event_id]
    assert any(a.startswith("clock_regression") for a in s.anomalies)


def test_parent_is_placed_before_child_and_anomalies_are_reported(napmem_home: Path):
    b = Builder(napmem_home)
    child = b.ev(EventType.TOOL_COMPLETED, "S1", {}, parent="E-PARENT", event_id="E-CHILD")      # seq 1, parent comes later
    parent = b.ev(EventType.TOOL_INVOKED, "S1", {}, event_id="E-PARENT")                          # seq 2
    orphan = b.ev(EventType.MESSAGE_USER, "S1", {}, parent="E-NOWHERE", event_id="E-ORPHAN")
    b.flush()
    s = build_sessions(load_corpus(napmem_home))["S1"]
    ids = [e.event_id for e in s.events]
    assert ids.index("E-PARENT") < ids.index("E-CHILD")
    assert any(a.startswith("missing_parent:E-ORPHAN") for a in s.anomalies)

    c = Builder(napmem_home, "dev-C")
    c.ev(EventType.TOOL_INVOKED, "S9", {}, parent="E-Y", event_id="E-X")
    c.ev(EventType.TOOL_INVOKED, "S9", {}, parent="E-X", event_id="E-Y")
    c.flush()
    s9 = build_sessions(load_corpus(napmem_home))["S9"]
    assert any(a.startswith("parent_cycle") for a in s9.anomalies) and len(s9.events) == 2


def test_turns_and_model_attribution(napmem_home: Path):
    b = Builder(napmem_home)
    b.ev(EventType.SESSION_STARTED, "S1")
    b.ev(EventType.MODEL_REQUEST_METADATA, "S1", {"provider": "deepseek", "model": "chat"})
    u1 = b.ev(EventType.MESSAGE_USER, "S1", {"text": "q1"})
    a1 = b.ev(EventType.MESSAGE_ASSISTANT, "S1", {"text": "a1"})
    b.ev(EventType.MODEL_REQUEST_METADATA, "S1", {"provider": "openai", "model": "gpt"})
    u2 = b.ev(EventType.MESSAGE_USER, "S1", {"text": "q2"})
    a2 = b.ev(EventType.MESSAGE_ASSISTANT, "S1", {"text": "a2"})
    b.flush()
    s = build_sessions(load_corpus(napmem_home))["S1"]
    got = [(u.event_id, [e.event_id for e in body]) for u, body in turns(s)]
    assert got == [(u1.event_id, [a1.event_id, s.events[4].event_id]), (u2.event_id, [a2.event_id])]
    assert s.model_before(s.index_of(a1.event_id)) == ("deepseek", "chat")
    assert s.model_before(s.index_of(a2.event_id)) == ("openai", "gpt")
    assert s.model_before(0) == (None, None)


# ── governance ──────────────────────────────────────────────────────────────


def test_unknown_eligibility_is_excluded_and_eligible_passes(napmem_home: Path):
    b = Builder(napmem_home)
    unk = b.ev(EventType.MESSAGE_USER, "S1", eligible=UNKNOWN)
    ok = b.ev(EventType.MESSAGE_USER, "S1", eligible=ELIGIBLE)
    b.flush()
    g = gov(napmem_home)
    assert g.verdict(unk).reasons == ("eligibility:unknown",) and not g.verdict(unk).eligible
    assert g.verdict(ok).eligible
    assert gov(napmem_home, DatasetPolicy(default_eligibility="eligible")).verdict(unk).eligible


@pytest.mark.parametrize("cls", [DataClassification.SENSITIVE, DataClassification.EXCLUDED])
def test_sensitive_and_excluded_are_never_usable_even_when_marked_eligible(napmem_home: Path, cls):
    b = Builder(napmem_home)
    e = b.ev(EventType.MESSAGE_USER, "S1", classification=cls, eligible=ELIGIBLE)
    b.flush()
    g = gov(napmem_home, DatasetPolicy(default_eligibility="eligible"))
    assert not g.verdict(e).eligible and f"classification:{cls.value}" in g.verdict(e).reasons


def test_annotations_invalidate_restrict_and_qualify(napmem_home: Path):
    b = Builder(napmem_home)
    evs = {n: b.ev(EventType.MESSAGE_USER, f"S-{n}", eligible=UNKNOWN) for n in "abcdefg"}
    art = ArtifactRef(sha256="a" * 64, size=1, content_type="text/plain")
    withart = b.ev(EventType.TOOL_COMPLETED, "S-art", eligible=ELIGIBLE, artifact=art)
    b.flush()
    set_eligibility(napmem_home, "event", evs["a"].event_id, training_eligible="eligible")
    set_eligibility(napmem_home, "session", "S-b", training_eligible="eligible")
    set_eligibility(napmem_home, "event", evs["c"].event_id, training_eligible="eligible")
    set_eligibility(napmem_home, "event", evs["c"].event_id, training_eligible="ineligible")       # restrictive wins
    set_eligibility(napmem_home, "event", evs["d"].event_id, training_eligible="eligible", classification="sensitive")
    invalidate(napmem_home, "event", evs["a"].event_id, reason="secret")
    invalidate(napmem_home, "session", "S-e", reason="private")
    invalidate(napmem_home, "artifact", "a" * 64, reason="license")
    g = gov(napmem_home)
    assert not g.verdict(evs["a"]).eligible and "invalidated:secret" in g.verdict(evs["a"]).reasons
    assert g.verdict(evs["b"]).eligible                                   # session-level eligibility
    assert "ineligible:annotation" in g.verdict(evs["c"]).reasons
    assert "classification(annotation):sensitive" in g.verdict(evs["d"]).reasons
    assert "invalidated_session:private" in g.verdict(evs["e"]).reasons
    assert "invalidated_artifact:license" in g.verdict(withart).reasons
    assert g.verdict(evs["f"]).reasons == ("eligibility:unknown",)


def test_revoking_an_annotation_lifts_only_that_restriction(napmem_home: Path):
    b = Builder(napmem_home)
    plain = b.ev(EventType.MESSAGE_USER, "S1", eligible=ELIGIBLE)
    capture_time_restricted = b.ev(EventType.MESSAGE_USER, "S1", eligible=TrainingEligibility.INELIGIBLE)
    b.flush()
    ann_a = invalidate(napmem_home, "event", plain.event_id, reason="deleted")
    ann_b = set_eligibility(napmem_home, "event", capture_time_restricted.event_id, training_eligible="eligible")
    assert not gov(napmem_home).verdict(plain).eligible
    revoke(napmem_home, [ann_a.event_id, ann_b.event_id])
    g = gov(napmem_home)
    assert g.verdict(plain).eligible                                       # annotation restriction lifted
    assert "ineligible:event" in g.verdict(capture_time_restricted).reasons  # capture-time field is immutable


def test_policy_exclusions(napmem_home: Path):
    b = Builder(napmem_home)
    harness = b.ev(EventType.MESSAGE_USER, "S1", harness="private-tool")
    etype = b.ev(EventType.USER_RATING, "S1")
    tool = b.ev(EventType.TOOL_INVOKED, "S1", {"tool_name": "browser"})
    win_path = b.ev(EventType.PATCH_PROPOSED, "S1", {"path": "C:\\proj\\secrets\\prod.env"})
    ftype = b.ev(EventType.PATCH_PROPOSED, "S1", {"paths": ["src/a.py", "keys/server.pem"]})
    repo = b.ev(EventType.SESSION_STARTED, "S-repo", {"repository": "acme/internal-tool"})
    in_repo = b.ev(EventType.MESSAGE_USER, "S-repo")
    sess = b.ev(EventType.MESSAGE_USER, "S-skip")
    ok = b.ev(EventType.MESSAGE_USER, "S1")
    b.flush()
    pol = DatasetPolicy(
        exclude_harnesses=("private-tool",), exclude_event_types=("user.rating",), exclude_tools=("browser",),
        exclude_paths=("*/secrets/*", "*.pem"), exclude_repositories=("acme/internal-*",), exclude_sessions=("S-skip",),
    )
    g = gov(napmem_home, pol)
    assert "policy:harness:private-tool" in g.verdict(harness).reasons
    assert "policy:event_type:user.rating" in g.verdict(etype).reasons
    assert "policy:tool:browser" in g.verdict(tool).reasons
    assert "policy:path" in g.verdict(win_path).reasons          # backslash path normalised
    assert "policy:path" in g.verdict(ftype).reasons             # file-type glob on one of several paths
    assert "policy:repository" in g.verdict(in_repo).reasons and "policy:repository" in g.verdict(repo).reasons
    assert "policy:session" in g.verdict(sess).reasons
    assert g.verdict(ok).eligible


def test_malformed_annotations_are_ignored_and_reported(napmem_home: Path):
    b = Builder(napmem_home)
    target = b.ev(EventType.MESSAGE_USER, "S1")
    b.ev(EventType.DATA_INVALIDATED, "X1", {"target_kind": "nonsense", "target_id": 5})
    b.ev(EventType.DATA_ELIGIBILITY_SET, "X2", {"target_kind": "event"})
    b.ev(EventType.DATA_REVOKED, "X3", {"revokes": []})
    b.ev(EventType.EVAL_PINNED, "X4", {"target_kind": "event", "target_id": "x"})
    b.flush()
    g = gov(napmem_home)
    assert len(g.warnings) == 4 and g.verdict(target).eligible


def test_verdicts_are_independent_of_event_arrival_order(napmem_home: Path, tmp_path: Path):
    """Deterministic-union property: the same set of events in any order => same verdicts."""
    rng = random.Random(7)
    plan = []
    b = Builder(napmem_home)
    base = [b.ev(EventType.MESSAGE_USER, f"S{i % 4}", eligible=rng.choice([ELIGIBLE, UNKNOWN])) for i in range(24)]
    anns = [
        b.ev(EventType.DATA_INVALIDATED, f"A{i}", {"target_kind": "event", "target_id": rng.choice(base).event_id, "reason": "deleted"})
        for i in range(5)
    ] + [
        b.ev(EventType.DATA_ELIGIBILITY_SET, f"B{i}", {"target_kind": "session", "target_id": f"S{i}", "training_eligible": rng.choice(["eligible", "ineligible"])})
        for i in range(4)
    ] + [b.ev(EventType.DATA_REVOKED, "R", {"revokes": [rng.choice(anns_ids).event_id]}) for anns_ids in [[]] if False]
    revoked = b.ev(EventType.DATA_REVOKED, "R1", {"revokes": [anns[0].event_id]})
    everything = list(b.events)

    def verdicts(order_seed: int, home: Path) -> dict:
        shuffled = everything[:]
        random.Random(order_seed).shuffle(shuffled)
        h = Builder(home, "dev-A")
        h.events = shuffled
        h.flush()
        g = gov(home)
        return {e.event_id: g.verdict(e) for e in everything}

    results = [verdicts(seed, tmp_path / f"h{seed}") for seed in range(4)]
    assert all(r == results[0] for r in results[1:])


def test_pinned_sessions_are_collected(napmem_home: Path):
    b = Builder(napmem_home)
    b.ev(EventType.MESSAGE_USER, "S1")
    b.flush()
    pin_eval(napmem_home, "S1")
    ann = pin_eval(napmem_home, "S2")
    revoke(napmem_home, [ann.event_id])
    assert gov(napmem_home).pinned_eval_sessions == {"S1"}


# ── annotation API validation ───────────────────────────────────────────────


def test_governance_annotation_validation_and_payloads(napmem_home: Path):
    inv = invalidate(napmem_home, "event", "E1", reason="secret", note="leaked key sk-abcdefghijklmnopqrstuv")
    assert inv.event_type == EventType.DATA_INVALIDATED and inv.references == ["E1"]
    assert "sk-abcdefghijklmnopqrstuv" not in json.dumps(inv.payload)           # payloads are scrubbed
    assert invalidate(napmem_home, "session", "S1").references == []
    for bad in (
        lambda: invalidate(napmem_home, "repo", "x"),
        lambda: invalidate(napmem_home, "event", " "),
        lambda: invalidate(napmem_home, "event", "E", reason="because"),
        lambda: set_eligibility(napmem_home, "artifact", "x", "eligible"),
        lambda: set_eligibility(napmem_home, "event", "E"),
        lambda: set_eligibility(napmem_home, "event", "E", "maybe"),
        lambda: set_eligibility(napmem_home, "event", "E", classification="secret"),
        lambda: revoke(napmem_home, []),
        lambda: pin_eval(napmem_home, ""),
    ):
        with pytest.raises(ValueError):
            bad()


# ── split ledger ────────────────────────────────────────────────────────────


def test_hash_rule_is_stable_and_roughly_proportional():
    assert hash_bucket("session:A") == hash_bucket("session:A") and hash_bucket("session:A") != hash_bucket("session:B")
    share = sum(rule_split(f"session:{i}", 1000) == "holdout" for i in range(20_000)) / 20_000
    assert 0.09 < share < 0.11
    assert rule_split("session:x", 0) == "train" and rule_split("session:x", 5000) in ("train", "holdout")


def test_first_assignment_wins_even_if_the_policy_changes(napmem_home: Path):
    L = SplitLedger(napmem_home)
    first = L.decide("session:A", 0, pinned=False, record=True)
    assert first.split == "train" and first.source == "hash"
    again = L.decide("session:A", 5000, pinned=False, record=True)     # a policy that would now hold everything out
    assert again.split == "train" and again.source == "ledger"
    assert SplitLedger(napmem_home).get("session:A")["split"] == "train"   # persisted


def test_pins_and_pin_conflicts(napmem_home: Path):
    L = SplitLedger(napmem_home)
    pinned = L.decide("session:P", 0, pinned=True, record=True)
    assert pinned.split == "holdout" and pinned.source == "pin"
    L.decide("session:T", 0, pinned=False, record=True)                # trained-on
    late = L.decide("session:T", 0, pinned=True, record=True)
    assert late.split == "train" and "cannot un-train" in late.conflict


def test_dry_run_records_nothing(napmem_home: Path):
    L = SplitLedger(napmem_home)
    assert L.decide("session:D", 1000, False, record=False).source == "hash"
    assert not L.path.exists() and len(SplitLedger(napmem_home)) == 0


def test_ledger_detects_tampering_truncation_and_double_assignment(napmem_home: Path):
    L = SplitLedger(napmem_home)
    L.decide("session:A", 0, False, True)
    L.decide("session:B", 0, False, True)
    good = L.path.read_bytes()
    L.path.write_bytes(good.replace(b'"train"', b'"holdout"', 1))
    with pytest.raises(LedgerCorruptError):
        SplitLedger(napmem_home)
    L.path.write_bytes(good[:-5])
    with pytest.raises(LedgerCorruptError, match="truncated"):
        SplitLedger(napmem_home)
    lines = good.split(b"\n")
    L.path.write_bytes(lines[1] + b"\n" + lines[0] + b"\n")            # reordered entries
    with pytest.raises(LedgerCorruptError):
        SplitLedger(napmem_home)
    L.path.write_bytes(good)
    assert len(SplitLedger(napmem_home)) == 2


def test_concurrent_assignment_never_duplicates_or_disagrees(napmem_home: Path):
    keys = [f"session:{i}" for i in range(20)]

    def work(_):
        L = SplitLedger(napmem_home)
        return {k: L.decide(k, 1000, False, True).split for k in keys}

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(work, range(8)))
    assert all(r == results[0] for r in results[1:])
    final = SplitLedger(napmem_home)                                    # loads (and verifies the chain)
    assert len(final) == 20


# ── CLI ─────────────────────────────────────────────────────────────────────


def test_data_and_policy_cli(napmem_home: Path):
    from typer.testing import CliRunner

    from napmem.cli.main import app

    def run(*args):
        return CliRunner().invoke(app, list(args), env={"NAPMEM_HOME": str(napmem_home)})

    shown = run("datasets", "policy", "show")
    assert shown.exit_code == 0 and "default_eligibility: unknown" in shown.output
    assert run("datasets", "policy", "init").exit_code == 0
    assert run("datasets", "policy", "init").exit_code == 1                     # refuses to overwrite
    assert run("datasets", "policy", "init", "--force").exit_code == 0
    assert run("data", "invalidate", "--session", "S1", "--reason", "private").exit_code == 0
    assert run("data", "invalidate").exit_code == 2                              # needs exactly one target
    assert run("data", "invalidate", "--event", "E", "--session", "S").exit_code == 2
    assert run("data", "invalidate", "--event", "E", "--reason", "because").exit_code == 2
    ok = run("data", "eligibility", "--session", "S1", "--eligible")
    assert ok.exit_code == 0 and "data.eligibility_set" in ok.output
    assert run("data", "eligibility", "--session", "S1", "--eligible", "--ineligible").exit_code == 2
    assert run("data", "eligibility", "--session", "S1").exit_code == 2
    assert run("data", "pin-eval", "--session", "S1").exit_code == 0
    types = [e.event_type.value for e in iter_all_events(napmem_home)]
    assert types.count("data.invalidated") == 1 and "eval.pinned" in types
    rid = next(e.event_id for e in iter_all_events(napmem_home) if e.event_type.value == "data.invalidated")
    assert run("data", "revoke", rid).exit_code == 0


# ── pure redaction (no audit-log side effects) ──────────────────────────────


def test_redact_pure_redacts_recursively_without_writing_any_log(napmem_home: Path):
    from napmem.config import capture_errors_log
    from napmem.events.scrubber import redact_pure

    secret = "gh" + "p_" + "abcdefghijklmnopqrstuvwxyz0123"
    value = {"a": f"token {secret}", "b": [f"Bearer {'x' * 30}", {"c": "clean"}], "n": 5}
    out, hits = redact_pure(value)
    assert secret not in json.dumps(out) and "[REDACTED:github_token]" in out["a"]
    assert out["b"][1] == {"c": "clean"} and out["n"] == 5
    assert sorted(hits) == ["bearer_token", "github_token"]
    assert not capture_errors_log(napmem_home).exists()        # unlike scrub_value, nothing is logged
    assert redact_pure("nothing secret here") == ("nothing secret here", [])
