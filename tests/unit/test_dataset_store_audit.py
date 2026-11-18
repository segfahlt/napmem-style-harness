from __future__ import annotations

import copy
import json
import os
import random
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from napmem.annotations import invalidate, pin_eval
from napmem.cli.main import app
from napmem.datasets import audit as audit_mod
from napmem.datasets import store
from napmem.datasets.compiler import canonical_json, compile_examples
from napmem.datasets.policy import DatasetPolicy, save_policy
from napmem.datasets.store import DatasetRef
from napmem.events.envelope import DataClassification, EventType, TrainingEligibility

from tests.unit.dataset_helpers import Builder

POL = DatasetPolicy(allowed_providers=("deepseek",), holdout_bp=0)
SECRET = "gh" + "p_" + "abcdefghijklmnopqrstuvwxyz0123"


def good_corpus(home: Path, sessions=("TRAIN1", "TRAIN2", "EVAL1")) -> Builder:
    b = Builder(home)
    for sid in sessions:
        b.model(session=sid)
        b.msg("user", f"how to do thing number {sid}?", sid)
        a = b.msg("assistant", f"do the thing {sid} like so", sid)
        b.rate(a, 5)
        b.msg("user", f"and the follow-up for {sid}?", sid)
        a2 = b.msg("assistant", f"follow-up answer {sid}", sid)
        b.correct(a2, f"a better follow-up for {sid}")
        patch = b.ev(EventType.PATCH_PROPOSED, sid, {"path": f"{sid}.py"}, artifact=b.artifact(f'{{"new_str":"{sid}"}}', "application/json"))
        b.ev(EventType.COMMAND_OUTCOME, sid, {"category": "test", "is_error": False})
    b.flush()
    return b


def build_and_write(home: Path, policy=POL, name="ds", pins=("EVAL1",)):
    for p in pins:
        pin_eval(home, p)
    res = compile_examples(home, policy)
    return store.write_dataset(home, name, res, policy, tuple(sorted({e.product for e in res.examples} | {"sft"}))), res


# ── writing ─────────────────────────────────────────────────────────────────


def test_dataset_layout_manifest_and_privacy(napmem_home: Path):
    good_corpus(napmem_home)
    (ref, manifest, created), res = build_and_write(napmem_home)
    assert created and ref.version.startswith("0001-") and manifest["dataset_id"][:16] in ref.version
    files = {f["path"]: f for f in manifest["files"]}
    assert "train/sft.jsonl" in files and "eval/sft.jsonl" in files
    assert all(f["path"].split("/")[0] in ("train", "eval") for f in manifest["files"])
    for rel, f in files.items():
        import hashlib

        data = (ref.path / rel).read_bytes()
        assert hashlib.sha256(data).hexdigest() == f["sha256"] and len(data) == f["bytes"]
    assert manifest["policy"]["hash"] == POL.canonical_hash() and manifest["policy"]["values"]["holdout_bp"] == 0
    assert manifest["usage"]["eval"].startswith("Files under eval/")
    eval_ex = list(store.iter_examples(ref, split="eval"))
    assert eval_ex and all(e["session_id"] == "EVAL1" and e["split"] == "holdout" for e in eval_ex)
    train_ex = list(store.iter_examples(ref, split="train"))
    assert train_ex and all(e["session_id"] != "EVAL1" for e in train_ex)
    excluded = (ref.path / "excluded.jsonl").read_text(encoding="utf-8")          # reasons + provenance, never content
    assert "how to do thing" not in excluded and "do the thing" not in excluded


def test_rebuilding_is_idempotent_and_policy_changes_make_a_new_version(napmem_home: Path):
    good_corpus(napmem_home)
    (ref1, m1, c1), _ = build_and_write(napmem_home)
    res = compile_examples(napmem_home, POL)
    ref2, _, created2 = store.write_dataset(napmem_home, "ds", res, POL, tuple(m1["products"]))
    assert c1 and not created2 and ref2.version == ref1.version                    # identical content: same version
    # unrelated new data does not churn the version when the examples are identical
    extra = Builder(napmem_home, "dev-Z")
    extra.msg("user", "unrelated chatter nobody rated", "NOISE")
    extra.flush()
    res = compile_examples(napmem_home, POL)
    ref3, _, created3 = store.write_dataset(napmem_home, "ds", res, POL, tuple(m1["products"]))
    assert not created3 and ref3.version == ref1.version
    # a different policy => a different dataset
    lax = DatasetPolicy(allowed_providers=("deepseek",), holdout_bp=0, on_secret="redact")
    res = compile_examples(napmem_home, lax)
    ref4, _, created4 = store.write_dataset(napmem_home, "ds", res, lax, tuple(m1["products"]))
    assert created4 and ref4.version.startswith("0002-")
    assert [r.version for r in store.list_datasets(napmem_home)["ds"]] == [ref1.version, ref4.version]


@pytest.mark.skipif(os.name == "nt", reason="POSIX mode bits; Windows relies on never rewriting a version")
def test_written_files_are_read_only(napmem_home: Path):
    good_corpus(napmem_home)
    (ref, _, _), _ = build_and_write(napmem_home)
    for p in ref.path.rglob("*"):
        if p.is_file():
            assert not os.access(p, os.W_OK) or os.geteuid() == 0, p


def test_dataset_ids_and_bytes_are_reproducible_across_machines(napmem_home: Path, tmp_path: Path):
    b = good_corpus(napmem_home)
    (ref_a, man_a, _), _ = build_and_write(napmem_home)
    other = tmp_path / "other"
    events = [copy.deepcopy(e) for e in b.events] or None
    # same events, other machine, shuffled arrival order, artifacts copied over
    from napmem.artifacts.store import ArtifactStore
    from napmem.config import artifacts_root
    from napmem.query import iter_all_events

    raw = [e for e in iter_all_events(napmem_home) if e.event_type != EventType.EVAL_PINNED]
    random.Random(3).shuffle(raw)
    h = Builder(other)
    h.events = raw
    h.flush()
    for e in raw:
        if e.artifact_ref is not None:
            ArtifactStore(artifacts_root(other)).put(ArtifactStore(artifacts_root(napmem_home)).get(e.artifact_ref.sha256), e.artifact_ref.content_type)
    (ref_b, man_b, _), _ = build_and_write(other)
    assert man_a["dataset_id"] == man_b["dataset_id"]
    for f in man_a["files"]:
        assert (ref_a.path / f["path"]).read_bytes() == (ref_b.path / f["path"]).read_bytes()


# ── verify ──────────────────────────────────────────────────────────────────


def test_verify_detects_tampering_with_files_and_manifest(napmem_home: Path):
    good_corpus(napmem_home)
    (ref, manifest, _), _ = build_and_write(napmem_home)
    assert audit_mod.verify(napmem_home, ref).ok
    data = ref.path / "train" / "sft.jsonl"
    original = data.read_bytes()
    os.chmod(data, 0o644)
    data.write_bytes(original.replace(b"thing", b"THING", 1))
    problems = audit_mod.verify(napmem_home, ref).problems
    assert any("does not match the manifest hash" in p for p in problems) and any("not the hash of its content" in p for p in problems)
    data.write_bytes(original)
    mp = ref.path / "manifest.json"
    os.chmod(mp, 0o644)
    m = json.loads(mp.read_text(encoding="utf-8"))
    m["policy"]["hash"] = "0" * 64
    mp.write_text(json.dumps(m), encoding="utf-8")
    assert any("dataset_id" in p for p in audit_mod.verify(napmem_home, ref).problems)


def test_a_later_invalidation_taints_a_built_dataset(napmem_home: Path):
    good_corpus(napmem_home)
    (ref, _, _), _ = build_and_write(napmem_home)
    assert audit_mod.verify(napmem_home, ref).ok and not audit_mod.is_tainted(napmem_home, ref)
    victim = next(iter(store.iter_examples(ref, split="train")))["source_event_ids"][0]
    invalidate(napmem_home, "event", victim, reason="deleted")
    rep = audit_mod.verify(napmem_home, ref, record_taint=True)
    assert not rep.ok and rep.tainted_examples and any("invalidated" in r for rs in rep.tainted_examples.values() for r in rs)
    assert audit_mod.is_tainted(napmem_home, ref)
    assert any("invalidated" in p for p in audit_mod.audit(napmem_home, ref).problems)     # the audit refuses it too


# ── audit: a forged-but-consistent dataset must still be caught ─────────────


def forge(ref: DatasetRef, tmp: Path, mutate) -> DatasetRef:
    """Copy a dataset, let ``mutate({path: [examples]})`` change it, then recompute EVERY hash and the id
    so integrity checks pass: the audit has to catch the violation from the raw events alone."""
    import hashlib

    dest = tmp / "forged" / "9999-forged"
    shutil.rmtree(dest.parent, ignore_errors=True)
    shutil.copytree(ref.path, dest)
    for p in dest.rglob("*"):
        if p.is_file():
            os.chmod(p, 0o644)
    manifest = json.loads((dest / "manifest.json").read_text(encoding="utf-8"))
    contents = {f["path"]: [json.loads(l) for l in (dest / f["path"]).read_bytes().split(b"\n") if l.strip()] for f in manifest["files"]}
    contents = mutate(contents)
    manifest["files"] = [f for f in manifest["files"] if f["path"] in contents or True]
    known = {f["path"]: f for f in manifest["files"]}
    for path, exs in contents.items():
        data = b"".join(canonical_json(e).encode("utf-8") + b"\n" for e in exs)
        (dest / path).parent.mkdir(exist_ok=True)
        (dest / path).write_bytes(data)
        entry = known.get(path) or {"path": path, "split": path.split("/")[0], "product": Path(path).stem}
        entry.update({"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "lines": len(exs)})
        known[path] = entry
    manifest["files"] = list(known.values())
    manifest["dataset_id"] = store.dataset_id(manifest)
    manifest["version"] = "9999-" + manifest["dataset_id"][:16]
    final = dest.parent / manifest["version"]
    dest.rename(final)
    (final / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return DatasetRef(ref.name, manifest["version"], final)


def rehash(ex: dict) -> dict:
    from napmem.datasets.compiler import content_hash

    ex["example_id"] = content_hash(ex["product"], ex["content"])
    return ex


@pytest.fixture
def clean(napmem_home: Path):
    good_corpus(napmem_home)
    (ref, manifest, _), _ = build_and_write(napmem_home)
    assert audit_mod.audit(napmem_home, ref).problems == []
    return ref


def test_audit_passes_a_clean_dataset(napmem_home: Path, clean):
    rep = audit_mod.audit(napmem_home, clean)
    assert rep.ok and rep.checked > 0


def test_audit_catches_each_kind_of_violation_even_when_hashes_are_consistent(napmem_home: Path, clean, tmp_path: Path):
    train = "train/sft.jsonl"
    def with_sources(sources):
        def m(c):
            ex = c[train][0]
            ex["source_event_ids"] = sorted(set(ex["source_event_ids"]) | set(sources))
            return c
        return m

    sens_b, inel_b = Builder(napmem_home, "dev-Q"), Builder(napmem_home, "dev-R")
    s_ev = sens_b.ev(EventType.MESSAGE_USER, "BAD", {"text": "x"}, classification=DataClassification.SENSITIVE)
    i_ev = inel_b.ev(EventType.MESSAGE_USER, "BAD2", {"text": "y"}, eligible=TrainingEligibility.INELIGIBLE)
    sens_b.flush(); inel_b.flush()

    def secret(c):
        ex = c[train][0]
        ex["content"]["messages"][0]["content"] = f"token {SECRET}"
        rehash(ex)
        return c

    def bad_provider(c):
        c[train][0]["model_outputs"] = [{"event_id": "x", "provider": "evilcorp", "model": "m"}]
        return c

    def weak_label(c):
        c[train][0]["labels"] = [{"name": "guess", "value": 1, "strength": "inferred", "provenance": []}]
        return c

    def no_label(c):
        c[train][0]["labels"] = []
        return c

    def eval_in_train(c):
        stolen = copy.deepcopy(c["eval/sft.jsonl"][0])
        stolen["split"] = "train"
        c[train].append(stolen)                                   # an evaluation example smuggled into training
        return c

    def in_both(c):
        c["eval/sft.jsonl"].append(copy.deepcopy(c[train][0]))
        return c

    def wrong_label(c):
        c[train][0]["split"] = "holdout"
        return c

    def missing_source(c):
        c[train][0]["source_event_ids"] = c[train][0]["source_event_ids"] + ["E-DOES-NOT-EXIST"]
        return c

    def unledgered_group(c):
        c[train][0]["group_key"] = "session:NEVER-ASSIGNED"
        return c

    unk_b = Builder(napmem_home, "dev-U")
    unk_ev = unk_b.ev(EventType.MESSAGE_USER, "BAD3", {"text": "z"}, eligible=TrainingEligibility.UNKNOWN)
    unk_b.flush()
    cases = {
        "unknown eligibility source (resolver only)": (with_sources([unk_ev.event_id]), "eligibility:unknown"),
        "sensitive source": (with_sources([s_ev.event_id]), "classified sensitive"),
        "ineligible source": (with_sources([i_ev.event_id]), "marked ineligible"),
        "secret in content": (secret, "secret pattern"),
        "disallowed provider": (bad_provider, "not allowed by the dataset's policy"),
        "weaker than policy": (weak_label, "weaker than the policy minimum"),
        "unlabeled": (no_label, "has no label"),
        "eval smuggled into train": (eval_in_train, "ledger says group"),
        "in both splits": (in_both, "BOTH train and eval"),
        "split label mismatch": (wrong_label, "does not match the train/ file"),
        "unknown source": (missing_source, "not in the local corpus"),
        "group never assigned": (unledgered_group, "no ledger entry"),
    }
    for label, (mutate, expect) in cases.items():
        forged = forge(clean, tmp_path, mutate)
        assert audit_mod.verify(napmem_home, forged).problems == [] or label in ("secret in content",), label    # integrity alone is fooled
        problems = audit_mod.audit(napmem_home, forged).problems
        assert any(expect in p for p in problems), (label, problems)
        assert not audit_mod.audit(napmem_home, forged).ok


# ── CLI end to end ──────────────────────────────────────────────────────────


def run(home: Path, *args: str):
    return CliRunner().invoke(app, list(args), env={"NAPMEM_HOME": str(home)})


def test_cli_build_inspect_explain_verify_audit_ledger(napmem_home: Path):
    good_corpus(napmem_home)
    pin_eval(napmem_home, "EVAL1")
    save_policy(DatasetPolicy(allowed_providers=("deepseek",), holdout_bp=0), napmem_home)

    dry = run(napmem_home, "datasets", "build", "--dry-run")
    assert dry.exit_code == 0 and "dry run" in dry.output and not (napmem_home / "datasets" / "v1" / "splits.jsonl").exists()
    built = run(napmem_home, "datasets", "build", "--name", "mine")
    assert built.exit_code == 0 and "wrote mine@0001-" in built.output and "eval/ is permanent evaluation data" in built.output
    again = run(napmem_home, "datasets", "build", "--name", "mine")
    assert "already exists (identical content)" in again.output
    assert "mine@0001-" in run(napmem_home, "datasets", "list").output
    insp = run(napmem_home, "datasets", "inspect", "mine", "--examples", "2", "--split", "eval")
    assert insp.exit_code == 0 and "eval/sft.jsonl" in insp.output and "NEVER train on them" in insp.output
    ex = next(iter(store.iter_examples(store.resolve(napmem_home, "mine"))))
    expl = run(napmem_home, "datasets", "explain", "mine", ex["example_id"][:10])
    assert expl.exit_code == 0 and ex["product"] in expl.output and "source events:" in expl.output
    assert run(napmem_home, "datasets", "explain", "mine", "ffffffff").exit_code == 1
    assert run(napmem_home, "datasets", "verify", "mine").exit_code == 0
    aud = run(napmem_home, "datasets", "audit", "mine")
    assert aud.exit_code == 0 and "PASS" in aud.output
    led = run(napmem_home, "datasets", "ledger")
    assert led.exit_code == 0 and "holdout 1" in led.output
    assert run(napmem_home, "datasets", "inspect", "nope").exit_code == 1
    assert run(napmem_home, "datasets", "build", "--product", "bogus").exit_code == 1


def test_cli_explains_why_the_default_policy_builds_nothing(napmem_home: Path):
    b = Builder(napmem_home)
    b.model(eligible=TrainingEligibility.UNKNOWN)
    b.msg("user", "q", eligible=TrainingEligibility.UNKNOWN)
    a = b.msg("assistant", "a", eligible=TrainingEligibility.UNKNOWN)
    b.rate(a, 5)
    b.flush()
    out = run(napmem_home, "datasets", "build", "--dry-run")
    assert out.exit_code == 0 and "examples: 0" in out.output and "eligibility:unknown" in out.output
    assert "hint: nothing is eligible yet" in out.output and "default_eligibility" in out.output


def test_cli_verify_and_audit_fail_loudly_when_tainted(napmem_home: Path):
    good_corpus(napmem_home)
    pin_eval(napmem_home, "EVAL1")
    save_policy(DatasetPolicy(allowed_providers=("deepseek",), holdout_bp=0), napmem_home)
    assert run(napmem_home, "datasets", "build", "--name", "d").exit_code == 0
    ref = store.resolve(napmem_home, "d")
    invalidate(napmem_home, "session", "TRAIN1", reason="private")
    v = run(napmem_home, "datasets", "verify", "d", "--record-taint")
    assert v.exit_code == 1 and "TAINTED" in v.output
    assert "TAINTED" in run(napmem_home, "datasets", "list").output
    assert run(napmem_home, "datasets", "audit", "d").exit_code == 1


def test_the_direct_audit_rules_do_not_depend_on_the_governance_resolver(napmem_home: Path, clean, tmp_path: Path, monkeypatch):
    """Independence: if the resolver were wrong (here: always says 'eligible'), the audit's own simple
    rules still catch sensitive / ineligible / invalidated sources."""
    from napmem.datasets.governance import Governance, Verdict

    monkeypatch.setattr(Governance, "verdicts", lambda self, events: Verdict(True))
    monkeypatch.setattr(Governance, "verdict", lambda self, event: Verdict(True))

    s_b, i_b = Builder(napmem_home, "dev-S"), Builder(napmem_home, "dev-I")
    sens = s_b.ev(EventType.MESSAGE_USER, "B1", {"text": "x"}, classification=DataClassification.SENSITIVE)
    inel = i_b.ev(EventType.MESSAGE_USER, "B2", {"text": "y"}, eligible=TrainingEligibility.INELIGIBLE)
    s_b.flush(); i_b.flush()
    victim = next(iter(store.iter_examples(clean, split="train")))["source_event_ids"][0]
    invalidate(napmem_home, "event", victim, reason="deleted")

    def add(ids):
        def m(c):
            c["train/sft.jsonl"][0]["source_event_ids"] = sorted(set(c["train/sft.jsonl"][0]["source_event_ids"]) | set(ids))
            return c
        return m

    for ids, expect in (([sens.event_id], "classified sensitive"), ([inel.event_id], "marked ineligible")):
        problems = audit_mod.audit(napmem_home, forge(clean, tmp_path, add(ids))).problems
        assert any(expect in p for p in problems), (expect, problems)
    assert any("has been invalidated" in p for p in audit_mod.audit(napmem_home, clean).problems)
