"""``napmem status``: how far along is this toward trainable data, and what is the next step?

Read-only. Collects what has been captured, the feedback given (the training signal), what a
dataset build would produce under the current policy (a *dry run*: nothing is written, the split
ledger is not touched), progress against the thresholds the rest of the system uses, and
concrete next steps. Nothing is trained yet (``docs/training.md``); this is about the data.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from napmem.config import sync_state_file
from napmem.datasets import audit as dataset_audit
from napmem.datasets import store as dataset_store
from napmem.datasets.compiler import compile_examples
from napmem.datasets.governance import Governance
from napmem.datasets.loader import load_corpus
from napmem.datasets.policy import PolicyError, load_policy
from napmem.datasets.sessions import build_sessions
from napmem.datasets.splits import LedgerCorruptError, SplitLedger
from napmem.events.envelope import EventType
from napmem.imports import _local_device_id
from napmem.memory import records as mem
from napmem.responses import is_assistant_response
from napmem.sync.remotes import RemoteConfigError, load_remotes

# Thresholds used elsewhere in the system (kept in step with their defaults).
LABELLED_DECISIONS_FOR_VERDICT = 50      # napmem eval decisions --min-labeled
EVAL_EXAMPLES_FOR_PROMOTION = 30         # promotion policy min_eval_examples
_CHECKS = {"test", "build", "lint"}


def collect(home: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    corpus = load_corpus(home)
    sessions = build_sessions(corpus)
    events = list(corpus.events.values())

    harnesses = Counter(e.source_harness for e in events if e.event_type == EventType.SESSION_STARTED)
    started = [e for e in events if e.event_type == EventType.SESSION_STARTED]
    out["capture"] = {
        "events": len(events),
        "sessions": len(started),
        "by_harness": dict(sorted(harnesses.items())),
        "devices": len({e.device_id for e in events}),
        "first": min((e.observed_at for e in events), default=None),
        "last": max((e.observed_at for e in events), default=None),
        "assistant_answers": sum(1 for e in events if is_assistant_response(e)),
        "quarantined": len(corpus.quarantined),
        "conflicts": len(corpus.conflicts),
    }

    ratings = [e.payload.get("score") for e in events if e.event_type == EventType.USER_RATING]
    ints = [s for s in ratings if isinstance(s, int) and not isinstance(s, bool)]
    checks = [e for e in events if e.event_type == EventType.COMMAND_OUTCOME and e.payload.get("category") in _CHECKS
              and isinstance(e.payload.get("is_error"), bool)]
    count = lambda t: sum(1 for e in events if e.event_type == t)  # noqa: E731
    out["feedback"] = {
        "rated_good": sum(1 for s in ints if s >= 4), "rated_bad": sum(1 for s in ints if s <= 2),
        "rated_other": sum(1 for s in ints if 2 < s < 4),
        "corrections": count(EventType.USER_CORRECTION), "patches_accepted": count(EventType.PATCH_ACCEPTED),
        "patches_rejected": count(EventType.PATCH_REJECTED), "patches_edited": count(EventType.PATCH_EDITED),
        "decisions_made": count(EventType.DECISION_MADE), "decisions_labelled": count(EventType.DECISION_LABELED),
        "checks_passed": sum(1 for e in checks if not e.payload["is_error"]),
        "checks_failed": sum(1 for e in checks if e.payload["is_error"]),
    }
    fb = out["feedback"]
    out["feedback"]["explicit_total"] = (fb["rated_good"] + fb["rated_bad"] + fb["rated_other"] + fb["corrections"]
                                         + fb["patches_accepted"] + fb["patches_rejected"] + fb["patches_edited"] + fb["decisions_labelled"])

    # ── what a dataset build would produce (dry run) ────────────────────────
    try:
        policy = load_policy(home)
    except PolicyError as exc:
        out["dataset"] = {"error": f"dataset policy problem: {exc}"}
        policy = None
    if policy is not None:
        try:
            gov = Governance(corpus, sessions, policy)
            eligible = sum(1 for e in events if gov.verdict(e).eligible)
            result = compile_examples(home, policy, record_splits=False)
            counts = result.counts()
            reasons = Counter()
            for x in result.excluded:
                for r in x.reasons:
                    reasons[r] += 1
            ledger = SplitLedger(home)
            out["dataset"] = {
                "policy": {"default_eligibility": policy.default_eligibility, "allowed_providers": list(policy.allowed_providers),
                           "allow_unattributed": policy.allow_unattributed_model_output, "holdout_bp": policy.holdout_bp,
                           "min_label_strength": policy.min_label_strength},
                "events_eligible": eligible,
                "examples": counts["examples"],
                "by_product_split": counts["by_product_split"],
                "train": sum(1 for e in result.examples if e.split == "train"),
                "eval": sum(1 for e in result.examples if e.split == "holdout"),
                "candidates_excluded": counts["excluded"],
                "top_exclusions": reasons.most_common(6),
                "groups_assigned": len(ledger), "groups_holdout": len(ledger.groups("holdout")),
                "pinned_sessions": len(gov.pinned_eval_sessions),
                "warnings": result.warnings, "split_conflicts": result.split_conflicts,
            }
        except LedgerCorruptError as exc:
            out["dataset"] = {"error": f"split ledger problem: {exc}"}

    built = []
    for name, refs in dataset_store.list_datasets(home).items():
        for ref in refs:
            m = dataset_store.load_manifest(ref)
            built.append({"name": name, "version": ref.version, "examples": m["counts"]["examples"], "tainted": dataset_audit.is_tainted(home, ref)})
    out["datasets_built"] = built

    recs = mem.current_records(home)
    out["memory"] = {"records": len(recs), "topics": len(mem.list_topic_names(home)),
                     "contradictions": len(mem.unresolved_contradictions(home)), "open_problems": len(mem.list_problems(home))}

    sync: dict[str, Any] = {"remotes": [], "problem": None}
    try:
        sync["remotes"] = sorted(load_remotes(home))
    except RemoteConfigError as exc:
        sync["problem"] = str(exc)
    device = _local_device_id(home)
    out["sync"] = sync
    out["device_id"] = device

    out["readiness"] = _readiness(out)
    out["next_steps"] = _next_steps(out)
    return out


def _readiness(r: dict) -> list[dict[str, Any]]:
    ds, fb = r.get("dataset", {}), r["feedback"]
    rows = [
        {"name": "explicit feedback given (ratings, corrections, edits, accept/reject, labels)", "have": fb["explicit_total"], "need": 1, "hard": True},
        {"name": "memory-gate decisions you have labelled (for `napmem eval decisions`)", "have": fb["decisions_labelled"], "need": LABELLED_DECISIONS_FOR_VERDICT, "hard": False},
    ]
    if "examples" in ds:
        rows += [
            {"name": "training examples a build would produce", "have": ds["train"], "need": 1, "hard": True},
            {"name": "held-out evaluation examples (promotion default)", "have": ds["eval"], "need": EVAL_EXAMPLES_FOR_PROMOTION, "hard": False},
            {"name": "evaluation groups reserved", "have": ds["groups_holdout"], "need": 1, "hard": False},
        ]
    for row in rows:
        row["ok"] = row["have"] >= row["need"]
    return rows


def _next_steps(r: dict) -> list[str]:
    steps: list[str] = []
    cap, fb, ds = r["capture"], r["feedback"], r.get("dataset", {})
    if cap["sessions"] == 0:
        steps.append("Capture some work: `napmem chat` records everything you do with the agent.")
        return steps
    if cap["assistant_answers"] > 0 and fb["explicit_total"] == 0:
        steps.append("Give feedback as you work: in `napmem chat` type /good or /bad after an answer, /correct to supply the right one, "
                     "/accept /reject /edit for file changes. Unrated answers become no training data.")
    if "error" in ds:
        steps.append("Fix this first: " + ds["error"])
        return steps
    reasons = dict(ds.get("top_exclusions", []))
    all_reasons = {k: v for k, v in reasons.items()}
    if ds.get("examples", 0) == 0 and all_reasons.get("eligibility:unknown"):
        steps.append("Opt data in (eligibility is opt-in): `napmem datasets policy init`, then set \"default_eligibility\": \"eligible\" in "
                     "~/.napmem/dataset_policy.json, or per session: `napmem data eligibility --session <id> --eligible`.")
    if any(k.startswith("provider:") for k in all_reasons) or (ds.get("candidates_excluded", 0) and not ds["policy"]["allowed_providers"]
                                                                and any(k.startswith("provider") for k in all_reasons)):
        steps.append("Model-written content needs an allowed provider: after you have reviewed that provider's terms, add it to "
                     "\"allowed_providers\" in the dataset policy.")
    if fb["decisions_made"] > 0 and fb["decisions_labelled"] < LABELLED_DECISIONS_FOR_VERDICT:
        steps.append(f"Label memory-gate decisions ({fb['decisions_labelled']}/{LABELLED_DECISIONS_FOR_VERDICT}): `napmem label <decision_event_id> --expected '{{...}}'`.")
    if ds.get("examples", 0) > 0 and not r["datasets_built"]:
        steps.append("You have eligible examples: `napmem datasets build --name personal`, then `napmem datasets audit personal`.")
    if any(d["tainted"] for d in r["datasets_built"]):
        steps.append("A built dataset is tainted by a later deletion: rebuild it (`napmem datasets verify <name>`).")
    if ds.get("groups_holdout", 0) == 0 and cap["sessions"] >= 5:
        steps.append("No sessions are reserved for evaluation yet: they are assigned at the next real build (10% by default), or pin one now "
                     "with `napmem data pin-eval --session <id>` BEFORE training on anything.")
    if not r["sync"]["remotes"] and not r["sync"]["problem"]:
        steps.append("Optional: share data between machines: `napmem sync remote add ...` (see docs/storage-and-sync.md).")
    if not steps:
        steps.append("Keep going: nothing is blocking you. Check back as the numbers above grow.")
    return steps


def render(r: dict[str, Any]) -> str:
    cap, fb, ds = r["capture"], r["feedback"], r.get("dataset", {})
    L: list[str] = []
    when = f"{cap['first']:%Y-%m-%d} -> {cap['last']:%Y-%m-%d %H:%M}" if cap["last"] else "nothing yet"
    harness = ", ".join(f"{k} {v}" for k, v in cap["by_harness"].items()) or "none"
    L.append("CAPTURE")
    L.append(f"  {cap['sessions']} session(s) ({harness}), {cap['events']} event(s) on {cap['devices']} device(s); {when}")
    L.append(f"  {cap['assistant_answers']} assistant answer(s)")
    if cap["quarantined"] or cap["conflicts"]:
        L.append(f"  WARNING: {cap['quarantined']} event(s) quarantined, {cap['conflicts']} conflicting id(s) (run `napmem datasets build --dry-run`)")
    L.append("YOUR FEEDBACK (the training signal)")
    L.append(f"  ratings: {fb['rated_good']} good, {fb['rated_bad']} bad, {fb['rated_other']} middling; corrections: {fb['corrections']}")
    L.append(f"  file changes: {fb['patches_accepted']} accepted, {fb['patches_rejected']} rejected, {fb['patches_edited']} edited")
    L.append(f"  decisions: {fb['decisions_labelled']} labelled of {fb['decisions_made']} made; checks: {fb['checks_passed']} passed, {fb['checks_failed']} failed")
    L.append("WHAT A DATASET BUILD WOULD PRODUCE (dry run, current policy)")
    if "error" in ds:
        L.append(f"  {ds['error']}")
    else:
        p = ds["policy"]
        L.append(f"  policy: eligibility default '{p['default_eligibility']}', providers allowed: {', '.join(p['allowed_providers']) or 'none'}, "
                 f"{p['holdout_bp'] / 100:g}% of sessions held out")
        L.append(f"  events eligible under the policy: {ds['events_eligible']} of {cap['events']}")
        split = ", ".join(f"{k}: {v}" for k, v in ds["by_product_split"].items()) or "none"
        L.append(f"  examples: {ds['examples']} ({ds['train']} train, {ds['eval']} eval)  [{split}]")
        if ds["top_exclusions"]:
            L.append(f"  left out ({ds['candidates_excluded']} candidates): " + "; ".join(f"{k} x{v}" for k, v in ds["top_exclusions"]))
        L.append(f"  evaluation split: {ds['groups_holdout']} of {ds['groups_assigned']} group(s) held out, {ds['pinned_sessions']} pinned")
        for w in ds["warnings"] + ds["split_conflicts"]:
            L.append(f"  note: {w}")
    if r["datasets_built"]:
        L.append("DATASETS BUILT")
        for d in r["datasets_built"]:
            L.append(f"  {d['name']}@{d['version']}  {d['examples']} example(s){'  TAINTED' if d['tainted'] else ''}")
    m = r["memory"]
    L.append(f"MEMORY  {m['records']} record(s), {m['topics']} topic(s), {m['contradictions']} unresolved contradiction(s), {m['open_problems']} open problem(s)")
    s = r["sync"]
    L.append("SYNC    " + (f"remote(s): {', '.join(s['remotes'])}" if s["remotes"] else "no remote configured") + (f"  PROBLEM: {s['problem']}" if s["problem"] else ""))
    L.append("PROGRESS")
    for row in r["readiness"]:
        L.append(f"  [{'x' if row['ok'] else ' '}] {row['name']}: {row['have']}" + ("" if row["need"] <= 1 else f" / {row['need']}"))
    L.append("NEXT")
    for i, step in enumerate(r["next_steps"], 1):
        L.append(f"  {i}. {step}")
    L.append("(nothing is trained yet: this is a report on the data; see docs/training.md)")
    return "\n".join(L)
