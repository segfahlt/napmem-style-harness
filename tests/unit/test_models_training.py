from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from napmem.annotations import invalidate, pin_eval
from napmem.datasets import store as dstore
from napmem.datasets.compiler import compile_examples
from napmem.datasets.policy import DatasetPolicy
from napmem.models import gates
from napmem.models.gates import GatePolicyError, PromotionPolicy, check_promotable, parse_policy
from napmem.models.registry import Registry, RegistryCorruptError, RegistryError
from napmem.training import runner
from napmem.training.hardware import GpuStatus
from napmem.training.job import JobSpec, JobSpecError, Resources, parse_spec, preflight
from napmem.training.runner import FakeBackend, JobRefused, ResourceGuard, UnavailableBackend, BackendUnavailable

from tests.unit.dataset_helpers import Builder

DPOL = DatasetPolicy(allowed_providers=("deepseek",), holdout_bp=0)
LAX = PromotionPolicy(min_eval_examples=1, min_shadow_sessions=2, min_improvement=0.02)


def rated_session(b: Builder, sid: str, text: str):
    b.model(session=sid)
    b.msg("user", f"question about {text}", sid)
    a = b.msg("assistant", f"answer about {text}", sid)
    b.rate(a, 5)


def make_dataset(home: Path, train=("T1", "T2", "T3"), evals=("E1", "E2"), name="ds"):
    b = Builder(home)
    for sid in (*train, *evals):
        rated_session(b, sid, sid)
    b.flush()
    for sid in evals:
        pin_eval(home, sid)
    res = compile_examples(home, DPOL, products=("sft",))
    ref, manifest, _ = dstore.write_dataset(home, name, res, DPOL, ("sft",))
    return ref, manifest


def spec(**kw) -> JobSpec:
    base = dict(name="nav", purpose="memory_navigation", dataset="ds", products=("sft",), base_model="local/base-7b",
                seed=7, max_steps=6, checkpoint_every=2, resources=Resources(allow_cpu=True))
    base.update(kw)
    return JobSpec(**base)


def ids(ref, split):
    return [e["example_id"] for e in dstore.iter_examples(ref, split=split)]


def report(ref, example_ids, kind="permanent", suite="perm-1", score=0.80, base=0.70, active=None, checks=None, **kw):
    baselines = {"untrained": {"acc": base}}
    if active is not None:
        baselines["active"] = {"acc": active}
    r = {"suite": suite, "kind": kind, "dataset": f"{ref.name}@{ref.version}", "example_ids": example_ids,
         "metrics": {"acc": score}, "primary_metric": "acc", "higher_is_better": True, "baselines": baselines}
    if checks is not None:
        r["checks"] = checks
    r.update(kw)
    return r


# ── gates (pure) ────────────────────────────────────────────────────────────


def eval_rec(kind="permanent", n=50, score=0.8, baselines=None, higher=True, **kw):
    return {"model_id": "m", "suite": "s", "kind": kind, "n_examples": n, "primary_metric": "acc", "higher_is_better": higher,
            "metrics": {"acc": score}, "baselines": baselines if baselines is not None else {"untrained": {"acc": 0.6}},
            "checks": kw.pop("checks", []), **kw}


def good_evals():
    return [eval_rec(), eval_rec("regression", checks=[{"name": "r1", "passed": True}]), eval_rec("safety", checks=[{"name": "s1", "passed": True}])]


SHADOW = [{"sessions": 25, "problems": 0}]
CAND = {"model_id": "m"}


def test_a_candidate_with_all_evidence_and_a_confirmation_is_promotable():
    assert check_promotable(CAND, good_evals(), SHADOW, None, PromotionPolicy(), confirmed=True) == []


@pytest.mark.parametrize(
    "case, evals, shadows, active, confirmed, expect",
    [
        ("unconfirmed", good_evals(), SHADOW, None, False, "no manual confirmation"),
        ("no permanent suite", good_evals()[1:], SHADOW, None, True, "no 'permanent' evaluation"),
        ("no regression suite", [good_evals()[0], good_evals()[2]], SHADOW, None, True, "no 'regression' evaluation"),
        ("no safety suite", good_evals()[:2], SHADOW, None, True, "no 'safety' evaluation"),
        ("tiny eval", [eval_rec(n=5)] + good_evals()[1:], SHADOW, None, True, "only 5 example"),
        ("a tie is not a win", [eval_rec(score=0.6)] + good_evals()[1:], SHADOW, None, True, "does not beat baseline 'untrained'"),
        ("below margin", [eval_rec(score=0.61)] + good_evals()[1:], SHADOW, None, True, "does not beat baseline"),
        ("worse than baseline", [eval_rec(score=0.5)] + good_evals()[1:], SHADOW, None, True, "does not beat baseline"),
        ("lower-is-better handled", [eval_rec(score=0.9, higher=False)] + good_evals()[1:], SHADOW, None, True, "does not beat baseline"),
        ("no untrained baseline", [eval_rec(baselines={"x": {"acc": 0.1}})] + good_evals()[1:], SHADOW, None, True, "no untrained-baseline"),
        ("must compare to active when one exists", good_evals(), SHADOW, {"model_id": "old"}, True, "against the active version"),
        ("beats untrained but not the active", [eval_rec(baselines={"untrained": {"acc": 0.5}, "active": {"acc": 0.79}})] + good_evals()[1:], SHADOW, {"model_id": "old"}, True, "baseline 'active'"),
        ("failing regression check", [good_evals()[0], eval_rec("regression", checks=[{"name": "r1", "passed": False}]), good_evals()[2]], SHADOW, None, True, "failing check(s): r1"),
        ("safety with no checks", good_evals()[:2] + [eval_rec("safety")], SHADOW, None, True, "no checks recorded"),
        ("no shadow sessions", good_evals(), [], None, True, "0 shadow/canary session"),
        ("few shadow sessions", good_evals(), [{"sessions": 3, "problems": 0}], None, True, "only 3 shadow"),
        ("shadow problems", good_evals(), [{"sessions": 30, "problems": 2}], None, True, "2 problem(s) flagged"),
    ],
)
def test_each_gate_blocks_promotion(case, evals, shadows, active, confirmed, expect):
    failures = check_promotable(CAND, evals, shadows, active, PromotionPolicy(), confirmed)
    assert any(expect in f for f in failures), (case, failures)


def test_latency_cost_and_rejection_gates():
    pol = PromotionPolicy(max_latency_p95_ms=500, max_cost_micro_usd=100)
    slow = [eval_rec(latency_p95_ms=900, cost_micro_usd=10)] + good_evals()[1:]
    assert any("p95 latency" in f for f in check_promotable(CAND, slow, SHADOW, None, pol, True))
    missing = [eval_rec()] + good_evals()[1:]
    assert any("p95 latency None" in f for f in check_promotable(CAND, missing, SHADOW, None, pol, True))
    pricey = [eval_rec(latency_p95_ms=10, cost_micro_usd=5000)] + good_evals()[1:]
    assert any("cost" in f for f in check_promotable(CAND, pricey, SHADOW, None, pol, True))
    assert any("rejected" in f for f in check_promotable({"model_id": "m", "rejected": "bad"}, good_evals(), SHADOW, None, PromotionPolicy(), True))


@pytest.mark.parametrize("raw", [[], {"nope": 1}, {"required_kinds": []}, {"required_kinds": ["regression"]}, {"required_kinds": ["permanent", "bogus"]},
                                  {"min_improvement": -1}, {"min_eval_examples": 0}, {"min_shadow_sessions": True}])
def test_unsafe_promotion_policies_are_rejected(raw):
    with pytest.raises(GatePolicyError):
        parse_policy(raw)


def test_policy_round_trip_and_the_permanent_suite_can_never_be_dropped(napmem_home: Path):
    p = PromotionPolicy(min_improvement=0.05, max_latency_p95_ms=300)
    gates.save_policy(p, napmem_home)
    assert gates.load_policy(napmem_home) == p
    assert gates.load_policy(Path(napmem_home / "nowhere")) == PromotionPolicy()


# ── registry ────────────────────────────────────────────────────────────────


def candidate(home: Path, ref, **kw) -> str:
    rec = {"job_id": "J1", "job_record_sha256": "a" * 64, "dataset": {"name": ref.name, "version": ref.version, "dataset_id": "d" * 64},
           "artifact": {"path": "x", "sha256": "b" * 64, "bytes": 1}, "purpose": "memory_navigation", "base_model": "local/base", "method": "qlora"}
    rec.update(kw)
    return Registry(home).register_candidate(**rec)


def test_registry_ledger_is_tamper_evident(napmem_home: Path):
    ref, _ = make_dataset(napmem_home)
    candidate(napmem_home, ref)
    reg = Registry(napmem_home)
    good = reg.path.read_bytes()
    reg.path.write_bytes(good.replace(b"memory_navigation", b"routing", 1))
    with pytest.raises(RegistryCorruptError):
        Registry(napmem_home)
    reg.path.write_bytes(good[:-3])
    with pytest.raises(RegistryCorruptError, match="truncated"):
        Registry(napmem_home)
    reg.path.write_bytes(good)
    assert len(Registry(napmem_home).models()) == 1


def test_registration_validation(napmem_home: Path):
    ref, _ = make_dataset(napmem_home)
    with pytest.raises(RegistryError, match="purpose"):
        candidate(napmem_home, ref, purpose="world_domination")
    with pytest.raises(RegistryError, match="dataset must include"):
        candidate(napmem_home, ref, dataset={"name": "x"})
    candidate(napmem_home, ref)
    with pytest.raises(RegistryError, match="already registered"):
        candidate(napmem_home, ref)


def test_evaluations_must_use_only_held_out_data(napmem_home: Path):
    ref, _ = make_dataset(napmem_home)
    mid = candidate(napmem_home, ref)
    reg = Registry(napmem_home)
    ev, tr = ids(ref, "eval"), ids(ref, "train")
    assert ev and tr
    ok = reg.record_evaluation(mid, report(ref, ev))
    assert ok["payload"]["n_examples"] == len(ev) and ok["payload"]["example_ids_sha256"]
    with pytest.raises(RegistryError, match="not in the eval/ split"):
        reg.record_evaluation(mid, report(ref, ev + tr[:1]))                    # a TRAIN example smuggled into the evaluation
    with pytest.raises(RegistryError, match="not in the eval/ split"):
        reg.record_evaluation(mid, report(ref, ["f" * 64]))
    for bad in ({"example_ids": []}, {"example_ids": ev + ev[:1]}, {"kind": "vibes"}):
        with pytest.raises(RegistryError):
            reg.record_evaluation(mid, {**report(ref, ev), **bad})
    with pytest.raises(RegistryError, match="missing"):
        reg.record_evaluation(mid, {"suite": "x"})
    with pytest.raises(RegistryError, match="must list its checks"):
        reg.record_evaluation(mid, report(ref, ev, kind="safety", suite="s"))
    with pytest.raises(RegistryError, match="no model"):
        reg.record_evaluation("nope", report(ref, ev))


def test_an_evaluation_example_the_candidate_trained_on_is_refused(napmem_home: Path):
    """Realistic leak: trained on dataset v1; later an identical conversation lands in the NEW eval split."""
    b = Builder(napmem_home)
    rated_session(b, "A", "shared topic")
    rated_session(b, "OTHER", "other topic")
    b.flush()
    res1 = compile_examples(napmem_home, DPOL, products=("sft",))
    ref1, _, _ = dstore.write_dataset(napmem_home, "ds", res1, DPOL, ("sft",))
    trained_ids = set(ids(ref1, "train"))
    assert len(trained_ids) == 2
    mid = candidate(napmem_home, ref1)                                           # candidate trained on v1

    b2 = Builder(napmem_home, "dev-B")
    rated_session(b2, "B", "shared topic")                                       # same content as A, new group
    b2.flush()
    pin_eval(napmem_home, "B")
    res2 = compile_examples(napmem_home, DPOL, products=("sft",))
    ref2, _, _ = dstore.write_dataset(napmem_home, "ds", res2, DPOL, ("sft",))
    ev2 = ids(ref2, "eval")
    assert ev2 and set(ev2) & trained_ids                                        # the new eval split holds content v1 trained on
    with pytest.raises(RegistryError, match="contaminated evaluation refused"):
        Registry(napmem_home).record_evaluation(mid, report(ref2, ev2))


def test_an_evaluation_on_a_tainted_dataset_is_refused(napmem_home: Path):
    ref, _ = make_dataset(napmem_home)
    mid = candidate(napmem_home, ref)
    victim = next(iter(dstore.iter_examples(ref, split="eval")))["source_event_ids"][0]
    invalidate(napmem_home, "event", victim, reason="deleted")      # nobody ran `verify --record-taint`: the live state must still decide
    with pytest.raises(RegistryError, match="tainted"):
        Registry(napmem_home).record_evaluation(mid, report(ref, ids(ref, "eval")))


def full_evidence(home: Path, ref, mid: str, *, active_score=None, shadow=(5, 0)):
    reg = Registry(home)
    ev = ids(ref, "eval")
    reg.record_evaluation(mid, report(ref, ev, active=active_score))
    reg.record_evaluation(mid, report(ref, ev, kind="regression", suite="reg", checks=[{"name": "no-regress", "passed": True}]))
    reg.record_evaluation(mid, report(ref, ev, kind="safety", suite="safe", checks=[{"name": "injection", "passed": True}]))
    reg.record_shadow(mid, sessions=shadow[0], problems=shadow[1])
    return reg


def test_promotion_requires_every_gate_and_a_human_and_never_happens_by_itself(napmem_home: Path):
    ref, _ = make_dataset(napmem_home)
    mid = candidate(napmem_home, ref)
    reg = Registry(napmem_home)
    assert reg.active("memory_navigation") is None
    with pytest.raises(RegistryError, match="not promotable") as exc:
        reg.promote(mid, confirmed=True, policy=LAX)                             # nothing evaluated yet
    assert "no 'permanent' evaluation" in str(exc.value) and "shadow" in str(exc.value)
    full_evidence(napmem_home, ref, mid)
    reg = Registry(napmem_home)
    with pytest.raises(RegistryError, match="no manual confirmation"):
        reg.promote(mid, confirmed=False, policy=LAX)                            # evidence is complete; still needs a human
    assert reg.active("memory_navigation") is None                               # nothing active so far
    entry = reg.promote(mid, confirmed=True, policy=LAX)
    assert entry["payload"]["confirmed_by"] == "human" and reg.active("memory_navigation") == reg.get(mid).candidate["model_id"]


def test_active_stack_replacement_rollback_and_rejection(napmem_home: Path):
    b = Builder(napmem_home)
    for sid in ("T1", "T2", "E1", "E2"):
        rated_session(b, sid, sid)
    b.flush()
    pin_eval(napmem_home, "E1"); pin_eval(napmem_home, "E2")
    ref, _, _ = dstore.write_dataset(napmem_home, "ds", compile_examples(napmem_home, DPOL, products=("sft",)), DPOL, ("sft",))
    m1 = candidate(napmem_home, ref, job_record_sha256="1" * 64, artifact={"path": "x", "sha256": "1" * 64, "bytes": 1})
    m2 = candidate(napmem_home, ref, job_record_sha256="2" * 64, artifact={"path": "x", "sha256": "2" * 64, "bytes": 1})
    reg = full_evidence(napmem_home, ref, m1)
    reg.promote(m1, confirmed=True, policy=LAX)
    with pytest.raises(RegistryError, match="cannot be rejected"):
        reg.reject(m1, "oops")
    # the second candidate must beat the ACTIVE one as well as the untrained baseline
    full_evidence(napmem_home, ref, m2, active_score=0.95)
    reg = Registry(napmem_home)
    with pytest.raises(RegistryError, match="baseline 'active'"):
        reg.promote(m2, confirmed=True, policy=LAX)
    full = Registry(napmem_home)
    full.record_evaluation(m2, report(ref, ids(ref, "eval"), suite="perm-2", score=0.99, active=0.80))     # later, a better run
    reg = Registry(napmem_home)
    blockers = reg.blockers(m2, confirmed=True, policy=LAX)
    assert any("baseline 'active'" in f for f in blockers)                       # the earlier weak evaluation still counts against it
    reg.reject(m2, "did not hold up against the active model")
    with pytest.raises(RegistryError, match="rejected"):
        reg.promote(m2, confirmed=True, policy=LAX)
    assert reg.active("memory_navigation") == reg.get(m1).candidate["model_id"]
    reg.rollback("memory_navigation", "regression found in production use")
    assert reg.active("memory_navigation") is None
    with pytest.raises(RegistryError, match="no promoted model"):
        reg.rollback("memory_navigation", "again")
    with pytest.raises(RegistryError, match="give a reason"):
        reg.reject(m1, " ")


def test_rollback_restores_the_previous_version(napmem_home: Path):
    ref, _ = make_dataset(napmem_home)
    m1 = candidate(napmem_home, ref, job_record_sha256="1" * 64, artifact={"path": "x", "sha256": "1" * 64, "bytes": 1})
    m2 = candidate(napmem_home, ref, job_record_sha256="2" * 64, artifact={"path": "x", "sha256": "2" * 64, "bytes": 1})
    reg = full_evidence(napmem_home, ref, m1)
    reg.promote(m1, confirmed=True, policy=LAX)
    full_evidence(napmem_home, ref, m2, active_score=0.70)                       # beats the active (0.70) with 0.80
    reg = Registry(napmem_home)
    reg.promote(m2, confirmed=True, policy=LAX)
    assert reg.active("memory_navigation") == reg.get(m2).candidate["model_id"]
    entry = reg.rollback("memory_navigation", "bad canary")
    assert entry["payload"]["to_model_id"] == reg.get(m1).candidate["model_id"]
    assert reg.active("memory_navigation") == reg.get(m1).candidate["model_id"]


# ── training jobs ───────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "raw, msg",
    [
        ([], "JSON object"), ({"name": "x"}, "missing field"),
        (dict(name="x", purpose="nope", dataset="d", products=["sft"], base_model="b"), "purpose"),
        (dict(name="bad name!", purpose="routing", dataset="d", products=["sft"], base_model="b"), "name"),
        (dict(name="x", purpose="routing", dataset="d", products=[], base_model="b"), "products"),
        (dict(name="x", purpose="routing", dataset="d", products=["sft"], base_model="b", method="magic"), "method"),
        (dict(name="x", purpose="routing", dataset="d", products=["sft"], base_model="b", max_steps=0), "max_steps"),
        (dict(name="x", purpose="routing", dataset="d", products=["sft"], base_model="b", surprise=1), "unknown field"),
        (dict(name="x", purpose="routing", dataset="d", products=["sft"], base_model="b", resources={"gpu": 1}), "resources"),
    ],
)
def test_job_spec_validation(raw, msg):
    with pytest.raises(JobSpecError, match=msg):
        parse_spec(raw)


def test_preflight_passes_on_a_clean_dataset_and_only_exposes_train_files(napmem_home: Path):
    ref, manifest = make_dataset(napmem_home)
    pf = preflight(napmem_home, spec(), probe=lambda: None)
    assert pf.ok, pf.problems
    assert pf.train_files and all(p.parent.name == "train" for p in pf.train_files)
    assert pf.train_example_count == len(ids(ref, "train")) and pf.dataset["dataset_id"] == manifest["dataset_id"]
    assert preflight(napmem_home, spec(), probe=lambda: None).train_data_sha256 == pf.train_data_sha256


def test_preflight_refuses_tainted_tampered_and_missing_data(napmem_home: Path):
    ref, _ = make_dataset(napmem_home)
    assert "no dataset named" in preflight(napmem_home, spec(dataset="nope"), probe=lambda: None).problems[0]
    assert any("no train/ data for product" in p for p in preflight(napmem_home, spec(products=("preference",)), probe=lambda: None).problems)
    data = ref.path / "train" / "sft.jsonl"
    original = data.read_bytes()
    os.chmod(data, 0o644)
    data.write_bytes(original.replace(b"answer", b"ANSWER", 1))
    assert any("verify:" in p for p in preflight(napmem_home, spec(), probe=lambda: None).problems)
    data.write_bytes(original)
    assert preflight(napmem_home, spec(), probe=lambda: None).ok
    victim = next(iter(dstore.iter_examples(ref, split="train")))["source_event_ids"][0]
    invalidate(napmem_home, "event", victim, reason="deleted")
    problems = preflight(napmem_home, spec(), probe=lambda: None).problems
    assert any("tainted" in p or "invalidated" in p for p in problems)


def test_a_completed_job_records_everything_and_only_ever_sees_train_data(napmem_home: Path):
    ref, manifest = make_dataset(napmem_home)
    backend = FakeBackend()
    rec = runner.run_job(napmem_home, spec(), backend, probe=lambda: None)
    assert rec["status"] == "completed" and rec["backend"] == "fake" and rec["seed"] == 7 and rec["steps"] == 6
    for key in ("code_version", "config_hash", "base_model", "dataset", "train_data_sha256", "hardware", "metrics", "artifact", "record_sha256", "started_at", "ended_at"):
        assert key in rec, key
    assert rec["dataset"]["dataset_id"] == manifest["dataset_id"] and rec["resumes"] == 0
    assert all(p.parent.name == "train" for p in backend.files)                 # the trainer never saw eval/
    assert not any("eval" in str(p) for p in backend.files)
    assert backend.steps_run == list(range(6)) and rec["metrics"]["points"] == 6
    assert "nothing here changes the active model" in rec["note"]
    assert Registry(napmem_home).models() == {} and Registry(napmem_home).active("memory_navigation") is None   # no registration, no promotion
    assert runner.load_record(napmem_home, rec["job_id"])["record_sha256"] == rec["record_sha256"]
    assert [j["status"] for j in runner.list_jobs(napmem_home)] == ["completed"]


def test_resource_thresholds_gate_the_start(napmem_home: Path):
    make_dataset(napmem_home)
    no_cpu = spec(resources=Resources(allow_cpu=False))
    with pytest.raises(JobRefused, match="no GPU detected"):
        runner.run_job(napmem_home, no_cpu, FakeBackend(), probe=lambda: None)
    small = lambda: [GpuStatus("g", 24000, 2000, 5)]            # noqa: E731
    busy = lambda: [GpuStatus("g", 24000, 20000, 95)]           # noqa: E731
    roomy = lambda: [GpuStatus("g", 24000, 20000, 5)]           # noqa: E731
    with pytest.raises(JobRefused, match="MB VRAM free"):
        runner.run_job(napmem_home, no_cpu, FakeBackend(), probe=small)
    with pytest.raises(JobRefused, match="busy"):
        runner.run_job(napmem_home, no_cpu, FakeBackend(), probe=busy)
    assert runner.run_job(napmem_home, no_cpu, FakeBackend(), probe=roomy)["status"] == "completed"
    states = {j["status"] for j in runner.list_jobs(napmem_home)}
    assert "refused" in states and "completed" in states


def test_a_job_yields_to_interactive_work_and_resumes_from_its_checkpoint(napmem_home: Path):
    make_dataset(napmem_home)
    spec_ = spec(max_steps=8, checkpoint_every=3)
    first = FakeBackend()
    calls = {"n": 0}

    class Guard(ResourceGuard):
        def should_yield(self):                                  # interactive work grabs the GPU at step 5
            calls["n"] += 1
            return "interactive session started" if calls["n"] == 6 else None

    out = runner.run_job(napmem_home, spec_, first, guard=Guard(spec_.resources, probe=lambda: None), probe=lambda: None)
    assert out["status"] == "paused" and out["step"] == 5 and first.steps_run == [0, 1, 2, 3, 4]
    job_id = out["job_id"]
    state = json.loads((runner.jobs_dir(napmem_home) / job_id / "state.json").read_text(encoding="utf-8"))
    assert state["status"] == "paused" and state["checkpoint"] == "checkpoints/step-5"

    second = FakeBackend()
    rec = runner.run_job(napmem_home, spec_, second, resume=job_id, probe=lambda: None)
    assert rec["status"] == "completed" and rec["resumes"] == 1 and rec["job_id"] == job_id
    assert second.loaded_from == 5 and second.steps_run == [5, 6, 7]       # continued, did not redo 0..4
    with pytest.raises(JobRefused, match="already completed"):
        runner.run_job(napmem_home, spec_, FakeBackend(), resume=job_id, probe=lambda: None)


def test_pause_file_and_other_gpu_users_make_a_job_yield(napmem_home: Path):
    make_dataset(napmem_home)
    s = spec(max_steps=5)
    runner.pause_file(napmem_home).parent.mkdir(parents=True, exist_ok=True)
    runner.pause_file(napmem_home).write_text("interactive work", encoding="utf-8")
    out = runner.run_job(napmem_home, s, FakeBackend(), probe=lambda: None)
    assert out["status"] == "paused" and "pause file" in out["reason"] and out["step"] == 0
    runner.pause_file(napmem_home).unlink()
    greedy = ResourceGuard(s.resources, probe=lambda: None, other_gpu_mb=lambda: 5000)
    assert "other processes" in greedy.should_yield()
    assert ResourceGuard(s.resources, probe=lambda: None, other_gpu_mb=lambda: 10).should_yield() is None


def test_resume_cannot_change_the_configuration_or_run_on_a_dataset_that_went_bad(napmem_home: Path):
    ref, _ = make_dataset(napmem_home)
    s = spec(max_steps=8)

    class Pause(ResourceGuard):
        def should_yield(self):
            return "pause"

    job = runner.run_job(napmem_home, s, FakeBackend(), guard=Pause(s.resources, probe=lambda: None), probe=lambda: None)["job_id"]
    changed = spec(max_steps=8, seed=99)
    with pytest.raises(JobRefused, match="spec differs"):
        runner.run_job(napmem_home, changed, FakeBackend(), resume=job, probe=lambda: None)
    victim = next(iter(dstore.iter_examples(ref, split="train")))["source_event_ids"][0]
    invalidate(napmem_home, "event", victim, reason="deleted")
    with pytest.raises(JobRefused):
        runner.run_job(napmem_home, s, FakeBackend(), resume=job, probe=lambda: None)          # preflight runs again on resume
    with pytest.raises(JobRefused, match="no job"):
        runner.run_job(napmem_home, s, FakeBackend(), resume="01NOPE", probe=lambda: None)


def test_the_real_trainer_slot_is_honestly_unavailable(napmem_home: Path):
    make_dataset(napmem_home)
    with pytest.raises(BackendUnavailable, match="no real trainer backend"):
        runner.run_job(napmem_home, spec(), UnavailableBackend(), probe=lambda: None)


def test_end_to_end_job_to_candidate_to_promotion(napmem_home: Path):
    ref, _ = make_dataset(napmem_home)
    rec = runner.run_job(napmem_home, spec(), FakeBackend(), probe=lambda: None)
    with pytest.raises(RegistryError, match="fake test backend"):
        runner.register_candidate(napmem_home, rec["job_id"])                     # a fake run can never become a candidate
    mid = runner.register_candidate(napmem_home, rec["job_id"], note="first attempt", allow_fake=True)      # tests only
    reg = Registry(napmem_home)
    assert reg.active("memory_navigation") is None                              # registered, NOT active
    assert reg.get(mid).candidate["job_record_sha256"] == rec["record_sha256"] and reg.get(mid).candidate["artifact"]["fake"] is True
    full_evidence(napmem_home, ref, mid)
    Registry(napmem_home).promote(mid, confirmed=True, policy=LAX)
    assert Registry(napmem_home).active("memory_navigation") == mid
    with pytest.raises(RuntimeError, match="completed"):
        runner.register_candidate(napmem_home, runner.run_job(napmem_home, spec(max_steps=4), FakeBackend(), guard=type("G", (ResourceGuard,), {"should_yield": lambda self: "x"})(spec().resources, probe=lambda: None), probe=lambda: None)["job_id"])


def test_preflight_refuses_a_forged_but_self_consistent_dataset_via_the_audit_layer(napmem_home: Path):
    """An evaluation example moved into train/ with every hash recomputed: verify() sees nothing wrong (all
    hashes consistent, sources still eligible); only the audit, which checks the permanent split ledger, objects."""
    import copy

    from napmem.config import datasets_root
    from napmem.datasets import audit as daudit
    from tests.unit.test_dataset_store_audit import forge

    ref, _ = make_dataset(napmem_home)

    def smuggle(contents):
        stolen = copy.deepcopy(contents["eval/sft.jsonl"][0])
        stolen["split"] = "train"
        contents["train/sft.jsonl"].append(stolen)
        return contents

    forged = forge(ref, datasets_root(napmem_home), smuggle)
    assert daudit.verify(napmem_home, forged).ok                   # the integrity layer alone is fooled
    pf = preflight(napmem_home, spec(dataset=f"forged@{forged.version}"), probe=lambda: None)
    assert any(p.startswith("audit:") and "ledger says group" in p for p in pf.problems), pf.problems
    with pytest.raises(JobRefused):
        runner.run_job(napmem_home, spec(dataset=f"forged@{forged.version}"), FakeBackend(), probe=lambda: None)


def test_the_live_taint_check_blocks_a_job_even_if_the_audit_layer_were_broken(napmem_home: Path, monkeypatch):
    from napmem.datasets import audit as daudit

    ref, _ = make_dataset(napmem_home)
    victim = next(iter(dstore.iter_examples(ref, split="train")))["source_event_ids"][0]
    invalidate(napmem_home, "event", victim, reason="deleted")                 # no taint marker was ever written
    monkeypatch.setattr(daudit, "audit", lambda home, r: daudit.Report("x"))   # pretend the audit layer found nothing
    problems = preflight(napmem_home, spec(), probe=lambda: None).problems
    assert any(p.startswith("verify: tainted example") for p in problems), problems


# ── CLI ─────────────────────────────────────────────────────────────────────


def cli(home: Path, *args: str):
    from typer.testing import CliRunner

    from napmem.cli.main import app

    return CliRunner().invoke(app, list(args), env={"NAPMEM_HOME": str(home)})


def test_cli_train_and_models_flow(napmem_home: Path, tmp_path: Path):
    ref, _ = make_dataset(napmem_home)
    spec_file = tmp_path / "job.json"
    spec_file.write_text(json.dumps({"name": "nav", "purpose": "memory_navigation", "dataset": "ds", "products": ["sft"],
                                      "base_model": "local/base", "max_steps": 4, "checkpoint_every": 2,
                                      # explicit limits: this test must not depend on whatever the real GPU is doing
                                      "resources": {"allow_cpu": True, "min_free_vram_mb": 0, "max_gpu_util_pct": 100}}), encoding="utf-8")
    pre = cli(napmem_home, "train", "preflight", str(spec_file))
    assert pre.exit_code == 0 and "train/ only" in pre.output and "preflight OK" in pre.output

    real = cli(napmem_home, "train", "run", str(spec_file))                       # default backend: the honest "not implemented"
    assert real.exit_code == 1 and "no real trainer backend" in real.output
    fake = cli(napmem_home, "train", "run", str(spec_file), "--backend", "fake")
    assert fake.exit_code == 0 and "FAKE backend" in fake.output and "completed job" in fake.output
    job_id = runner.list_jobs(napmem_home)[-1]["job_id"]
    reg = cli(napmem_home, "train", "register", job_id)
    assert reg.exit_code == 1 and "fake test backend" in reg.output                # a pipeline dry run can never become a candidate
    assert "no candidate models" in cli(napmem_home, "models", "list").output

    assert cli(napmem_home, "train", "pause").exit_code == 0
    paused = cli(napmem_home, "train", "run", str(spec_file), "--backend", "fake")
    assert "paused at step 0" in paused.output
    assert cli(napmem_home, "train", "unpause").exit_code == 0
    assert any(j["status"] == "paused" for j in runner.list_jobs(napmem_home))
    assert cli(napmem_home, "train", "run", str(spec_file), "--backend", "bogus").exit_code == 2
    assert cli(napmem_home, "train", "run", str(tmp_path / "missing.json")).exit_code == 2
    assert cli(napmem_home, "train", "jobs").exit_code == 0


def test_cli_models_promotion_flow(napmem_home: Path, tmp_path: Path):
    ref, _ = make_dataset(napmem_home)
    mid = candidate(napmem_home, ref)
    assert mid in cli(napmem_home, "models", "list").output and "candidate" in cli(napmem_home, "models", "list").output
    chk = cli(napmem_home, "models", "check", mid)
    assert chk.exit_code == 1 and "BLOCKED" in chk.output and "no 'permanent' evaluation" in chk.output
    assert cli(napmem_home, "models", "promote", mid).exit_code == 1               # no --confirm, no evidence
    leaked = tmp_path / "bad.json"
    leaked.write_text(json.dumps(report(ref, ids(ref, "train")[:1])), encoding="utf-8")
    refused = cli(napmem_home, "models", "eval", mid, str(leaked))
    assert refused.exit_code == 1 and "not in the eval/ split" in refused.output   # evaluation on train data is refused
    for name, rep in (("perm.json", report(ref, ids(ref, "eval"))),
                      ("reg.json", report(ref, ids(ref, "eval"), kind="regression", suite="reg", checks=[{"name": "c", "passed": True}])),
                      ("safe.json", report(ref, ids(ref, "eval"), kind="safety", suite="safe", checks=[{"name": "c", "passed": True}]))):
        f = tmp_path / name
        f.write_text(json.dumps(rep), encoding="utf-8")
        assert cli(napmem_home, "models", "eval", mid, str(f)).exit_code == 0
    assert cli(napmem_home, "models", "shadow", mid, "--sessions", "30", "--problems", "0").exit_code == 0
    gates.save_policy(LAX, napmem_home)
    assert cli(napmem_home, "models", "check", mid).exit_code == 0
    assert cli(napmem_home, "models", "promote", mid).exit_code == 1               # still needs a human
    ok = cli(napmem_home, "models", "promote", mid, "--confirm")
    assert ok.exit_code == 0 and "promoted" in ok.output and f"active[memory_navigation] = {mid}" in cli(napmem_home, "models", "list").output
    assert cli(napmem_home, "models", "show", mid).exit_code == 0
    back = cli(napmem_home, "models", "rollback", "--purpose", "memory_navigation", "--reason", "regressed")
    assert back.exit_code == 0 and "no active model" in back.output
    assert cli(napmem_home, "models", "reject", mid, "--reason", "superseded").exit_code == 0
    assert cli(napmem_home, "models", "policy", "show").exit_code == 0
    assert cli(napmem_home, "models", "policy", "init").exit_code == 1 and cli(napmem_home, "models", "policy", "init", "--force").exit_code == 0
    assert cli(napmem_home, "models", "show", "nope").exit_code == 1
