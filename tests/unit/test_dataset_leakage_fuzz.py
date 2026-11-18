"""Adversarial / randomized proof that nothing forbidden reaches a dataset.

For many random corpora (random classification, eligibility, invalidations, revocations,
pins, providers, secrets, duplicated content) this compiles, writes and audits a dataset
and then re-checks the invariants *with its own simple code*, never calling the library's
governance or audit to judge itself.
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from napmem.annotations import invalidate, pin_eval, revoke, set_eligibility
from napmem.datasets import audit as audit_mod
from napmem.datasets import store
from napmem.datasets.compiler import compile_examples
from napmem.datasets.loader import load_corpus
from napmem.datasets.policy import DatasetPolicy
from napmem.events.envelope import DataClassification, EventType, TrainingEligibility
from napmem.events.scrubber import find_secret_patterns

from tests.unit.dataset_helpers import Builder

SECRET = "gh" + "p_" + "abcdefghijklmnopqrstuvwxyz0123"
PROVIDERS = ["deepseek", "openai", "anthropic", None]
ELIG = [TrainingEligibility.ELIGIBLE] * 4 + [TrainingEligibility.UNKNOWN, TrainingEligibility.INELIGIBLE]
CLASS = [DataClassification.UNCLASSIFIED] * 8 + [DataClassification.SENSITIVE, DataClassification.EXCLUDED]
PHRASES = ["how do I parse json", "fix the failing test", "rename this function", "why is this slow", "explain the diff"]


def random_corpus(home: Path, rng: random.Random):
    b = Builder(home)
    sessions = [f"S{i}" for i in range(rng.randint(4, 9))]
    all_events = []
    for sid in sessions:
        provider = rng.choice(PROVIDERS)
        if provider:
            all_events.append(b.model(provider, "m", session=sid, eligible=rng.choice(ELIG)))
        for turn in range(rng.randint(1, 3)):
            phrase = rng.choice(PHRASES)                                   # collisions across sessions are intended
            text = phrase + (f" {SECRET}" if rng.random() < 0.12 else "")
            u = b.msg("user", text, sid, eligible=rng.choice(ELIG), classification=rng.choice(CLASS))
            a = b.msg("assistant", f"answer to {phrase}", sid, eligible=rng.choice(ELIG), classification=rng.choice(CLASS))
            all_events += [u, a]
            roll = rng.random()
            if roll < 0.4:
                all_events.append(b.rate(a, rng.choice([1, 3, 5]), eligible=rng.choice(ELIG)))
            elif roll < 0.6:
                all_events.append(b.correct(a, f"better: {phrase}", eligible=rng.choice(ELIG)))
            if rng.random() < 0.4:
                p = b.ev(EventType.PATCH_PROPOSED, sid, {"path": rng.choice(["a.py", "secrets/k.pem", "b.py"])},
                         artifact=b.artifact(f'{{"new_str":"{phrase}"}}', "application/json"), eligible=rng.choice(ELIG))
                o = b.ev(EventType.COMMAND_OUTCOME, sid, {"category": "test", "is_error": rng.random() < 0.4}, eligible=rng.choice(ELIG))
                all_events += [p, o]
    b.flush()
    return sessions, all_events


def random_policy(rng: random.Random) -> DatasetPolicy:
    if rng.random() < 0.5:   # "friendly" half: lots of data qualifies, so the invariants are exercised on many examples
        return DatasetPolicy(
            default_eligibility="eligible",
            allowed_providers=("deepseek", "openai", "anthropic"),
            allow_unattributed_model_output=True,
            holdout_bp=rng.choice([0, 1500, 3000]),
            on_secret=rng.choice(["exclude", "redact"]),
            min_label_strength="verified",
        )
    return DatasetPolicy(
        default_eligibility=rng.choice(["unknown", "eligible"]),
        allowed_providers=tuple(rng.sample(["deepseek", "openai", "anthropic"], rng.randint(0, 3))),
        allow_unattributed_model_output=rng.random() < 0.2,
        exclude_paths=rng.choice([(), ("*.pem",), ("secrets/*",)]),
        holdout_bp=rng.choice([0, 500, 1500, 3000]),
        on_secret=rng.choice(["exclude", "redact"]),
        min_label_strength=rng.choice(["inferred", "verified", "explicit"]),
    )


STATS = {"seeds": 0, "train": 0, "holdout": 0, "pinned_with_examples": 0, "redacted": 0}


@pytest.mark.parametrize("seed", range(60))
def test_nothing_forbidden_ever_reaches_a_dataset(tmp_path: Path, seed: int):
    rng = random.Random(seed)
    home = tmp_path / "home"
    sessions, events = random_corpus(home, rng)

    # random governance annotations, written as real events
    annotations = []
    for _ in range(rng.randint(0, 6)):
        t = rng.choice(["event", "session", "elig_event", "elig_session"])
        if t == "event":
            annotations.append(invalidate(home, "event", rng.choice(events).event_id, reason="deleted"))
        elif t == "session":
            annotations.append(invalidate(home, "session", rng.choice(sessions), reason="private"))
        elif t == "elig_event":
            annotations.append(set_eligibility(home, "event", rng.choice(events).event_id, training_eligible=rng.choice(["eligible", "ineligible"]), classification=rng.choice([None, "sensitive"])))
        else:
            annotations.append(set_eligibility(home, "session", rng.choice(sessions), training_eligible=rng.choice(["eligible", "ineligible"])))
    if annotations and rng.random() < 0.5:
        revoke(home, [rng.choice(annotations).event_id])
    for sid in rng.sample(sessions, rng.randint(0, 3)):
        pin_eval(home, sid)

    policy = random_policy(rng)
    result = compile_examples(home, policy)
    products = tuple(sorted({e.product for e in result.examples} | {"sft"}))
    ref, manifest, _ = store.write_dataset(home, "fuzz", result, policy, products)

    # ---- invariants, checked with independent code on the raw events ----
    corpus = load_corpus(home)
    revoked = {i for e in corpus.events.values() if e.event_type == EventType.DATA_REVOKED for i in e.payload.get("revokes", [])}
    dead_events, dead_sessions, restricted_events, restricted_sessions, eligible_events, eligible_sessions = set(), set(), set(), set(), set(), set()
    for e in corpus.events.values():
        if e.event_id in revoked:
            continue
        p = e.payload
        if e.event_type == EventType.DATA_INVALIDATED:
            (dead_events if p.get("target_kind") == "event" else dead_sessions if p.get("target_kind") == "session" else set()).add(p.get("target_id"))
        if e.event_type == EventType.DATA_ELIGIBILITY_SET:
            tgt_e, tgt_s = (restricted_events, restricted_sessions) if (p.get("training_eligible") == "ineligible" or p.get("classification") in ("sensitive", "excluded")) else (set(), set())
            (tgt_e if p.get("target_kind") == "event" else tgt_s).add(p.get("target_id"))
            if p.get("training_eligible") == "eligible":
                (eligible_events if p.get("target_kind") == "event" else eligible_sessions).add(p.get("target_id"))
    pinned = {e.payload["target_id"] for e in corpus.events.values() if e.event_type == EventType.EVAL_PINNED and e.event_id not in revoked}

    train_ids, eval_ids = set(), set()
    train_groups, eval_groups = set(), set()
    for ex in store.iter_examples(ref, manifest):
        (train_ids if ex["split"] == "train" else eval_ids).add(ex["example_id"])
        (train_groups if ex["split"] == "train" else eval_groups).add(ex["group_key"])
        assert not find_secret_patterns(ex), "a secret reached a dataset"
        for sid in ex["source_event_ids"]:
            e = corpus.events[sid]
            assert e.classification == DataClassification.UNCLASSIFIED, "sensitive/excluded source in a dataset"
            assert e.training_eligible != TrainingEligibility.INELIGIBLE, "ineligible source in a dataset"
            assert sid not in dead_events and e.session_id not in dead_sessions, "invalidated source in a dataset"
            assert sid not in restricted_events and e.session_id not in restricted_sessions, "restricted source in a dataset"
            opted_in = (e.training_eligible == TrainingEligibility.ELIGIBLE or sid in eligible_events
                        or e.session_id in eligible_sessions or policy.default_eligibility == "eligible")
            assert opted_in, "a source nobody opted in reached a dataset"
        for mo in ex["model_outputs"]:
            if mo["provider"] is None:
                assert policy.allow_unattributed_model_output
            else:
                assert mo["provider"] in policy.allowed_providers
        STATS[ex["split"]] += 1
        STATS["redacted"] += 1 if ex["redactions"] else 0
        if ex["session_id"] in pinned:
            STATS["pinned_with_examples"] += 1
            assert ex["split"] == "holdout", "a pinned evaluation session produced a TRAIN example"
        assert ex["labels"], "unlabeled example (passive signal)"
    assert not (train_ids & eval_ids), "train and eval overlap"
    assert not (train_groups & eval_groups), "a group straddles the train/eval boundary"
    assert all((ref.path / f["path"]).parent.name in ("train", "eval") for f in manifest["files"])

    # and the library's own audit agrees on the same dataset
    assert audit_mod.audit(home, ref).problems == []
    STATS["seeds"] += 1


def test_the_fuzz_actually_exercised_the_invariants():
    """Guard against a vacuous pass: the random corpora must have produced plenty of both kinds of example,
    including pinned evaluation sessions and redactions."""
    if STATS["seeds"] < 60:
        pytest.skip("run the whole file to check coverage")
    # Seeds are fixed, so these measured figures are stable (train 63, holdout 44, pinned 24 when written).
    assert STATS["train"] >= 40 and STATS["holdout"] >= 25, STATS
    assert STATS["pinned_with_examples"] >= 12, STATS
    assert STATS["redacted"] >= 1, STATS
