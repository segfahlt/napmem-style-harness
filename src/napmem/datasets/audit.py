"""``verify`` and ``audit``: prove what is (and is not) inside a dataset.

``verify`` answers "is this dataset still intact and still allowed?":

* every file matches the hash in the manifest and the manifest matches its own id;
* every example's id is the hash of its content;
* **taint**: re-evaluates every example's source events against the governance
  annotations that exist *now*. A dataset is immutable, so a deletion or
  invalidation recorded after it was built cannot remove anything from it; verify
  reports the examples it now reaches ("tainted") so the dataset can be withdrawn or
  rebuilt, and ``record_taint`` writes a marker next to it.

``audit`` answers AGENTS.md's "Demonstrate that no ineligible, excluded, or
evaluation data enters the dataset". It does not trust the compiler or the manifest:
it re-reads the raw events and checks every example in the data files against
(a) simple direct rules written here, independently of the compiler's code path --
sensitive/excluded/ineligible capture-time fields, invalidations, secrets, split
membership, duplicates across splits -- and (b) the full governance resolver, the
dataset's own recorded policy (providers, label strength, exclusions).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from napmem.config import datasets_root
from napmem.datasets.compiler import canonical_json, content_hash
from napmem.datasets.governance import Governance
from napmem.datasets.loader import load_corpus
from napmem.datasets.policy import LABEL_STRENGTHS, DatasetPolicy, parse_policy
from napmem.datasets.sessions import build_sessions
from napmem.datasets.splits import LedgerCorruptError, SplitLedger
from napmem.datasets.store import DatasetError, DatasetRef, dataset_id, iter_examples, iter_examples_with_file, load_manifest
from napmem.events.envelope import DataClassification, EventType, TrainingEligibility
from napmem.events.scrubber import find_secret_patterns


@dataclass
class Report:
    dataset: str
    checked: int = 0
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    tainted_examples: dict[str, list[str]] = field(default_factory=dict)  # example_id -> reasons

    @property
    def ok(self) -> bool:
        return not self.problems and not self.tainted_examples


def _check_integrity(ref: DatasetRef, manifest: dict, report: Report) -> None:
    if manifest.get("dataset_id") != dataset_id(manifest):
        report.problems.append("manifest does not match its own dataset_id")
    if not manifest.get("version", "").endswith("-" + manifest.get("dataset_id", "?")[:16]):
        report.problems.append("version name does not match dataset_id")
    from napmem.osutil import resolve_within

    for f in manifest["files"]:
        try:
            path = resolve_within(ref.path, f["path"])
            data = path.read_bytes()
        except ValueError:
            report.problems.append(f"{f['path']}: path escapes dataset directory")
            continue
        except OSError:
            report.problems.append(f"{f['path']}: missing")
            continue
        if hashlib.sha256(data).hexdigest() != f["sha256"]:
            report.problems.append(f"{f['path']}: content does not match the manifest hash")
        if len([ln for ln in data.split(b"\n") if ln.strip()]) != f["lines"]:
            report.problems.append(f"{f['path']}: line count does not match the manifest")
    try:
        ex_path = resolve_within(ref.path, manifest["excluded"]["file"])
        ex = ex_path.read_bytes()
        if hashlib.sha256(ex).hexdigest() != manifest["excluded"]["sha256"]:
            report.problems.append("excluded.jsonl does not match the manifest hash")
    except ValueError:
        report.problems.append("excluded.jsonl path escapes dataset directory")
    except OSError:
        report.problems.append("excluded.jsonl missing")


def verify(home: Path, ref: DatasetRef, record_taint: bool = False) -> Report:
    manifest = load_manifest(ref)
    report = Report(f"{ref.name}@{ref.version}")
    _check_integrity(ref, manifest, report)
    policy = parse_policy(manifest["policy"]["values"])
    corpus = load_corpus(home)
    gov = Governance(corpus, build_sessions(corpus), policy)
    for ex in iter_examples(ref, manifest):
        report.checked += 1
        if content_hash(ex["product"], ex["content"]) != ex["example_id"]:
            report.problems.append(f"{ex['example_id'][:12]}: example_id is not the hash of its content")
        reasons: set[str] = set()
        missing = [i for i in ex["source_event_ids"] if i not in corpus.events]
        if missing:
            report.notes.append(f"{ex['example_id'][:12]}: {len(missing)} source event(s) not present locally (not pulled yet?)")
        for i in ex["source_event_ids"]:
            if i in corpus.events:
                reasons.update(gov.verdict(corpus.events[i]).reasons)
        if reasons:
            report.tainted_examples[ex["example_id"]] = sorted(reasons)
    if report.tainted_examples and record_taint:
        tdir = datasets_root(home) / ref.name / "tainted"
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / f"{ref.version}.json").write_text(
            json.dumps({"version": ref.version, "tainted_examples": report.tainted_examples}, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
        )
    return report


def is_tainted(home: Path, ref: DatasetRef) -> bool:
    return (datasets_root(home) / ref.name / "tainted" / f"{ref.version}.json").exists()


def audit(home: Path, ref: DatasetRef) -> Report:
    manifest = load_manifest(ref)
    report = Report(f"{ref.name}@{ref.version}")
    policy: DatasetPolicy = parse_policy(manifest["policy"]["values"])
    corpus = load_corpus(home)
    sessions = build_sessions(corpus)
    gov = Governance(corpus, sessions, policy)
    try:
        ledger = SplitLedger(home)
    except LedgerCorruptError as exc:
        report.problems.append(f"split ledger unusable: {exc}")
        ledger = None

    # Direct, independent scan of the raw annotation events (does not use Governance).
    invalid_events: set[str] = set()
    invalid_sessions: set[str] = set()
    revoked: set[str] = set()
    for e in corpus.events.values():
        if e.event_type == EventType.DATA_REVOKED and isinstance(e.payload.get("revokes"), list):
            revoked.update(x for x in e.payload["revokes"] if isinstance(x, str))
    for e in corpus.events.values():
        if e.event_type == EventType.DATA_INVALIDATED and e.event_id not in revoked:
            kind, target = e.payload.get("target_kind"), e.payload.get("target_id")
            if kind == "event" and isinstance(target, str):
                invalid_events.add(target)
            if kind == "session" and isinstance(target, str):
                invalid_sessions.add(target)

    ids_by_split: dict[str, set[str]] = {"train": set(), "eval": set()}
    min_rank = LABEL_STRENGTHS.index(policy.min_label_strength)
    for f, ex in iter_examples_with_file(ref, manifest):
        report.checked += 1
        eid, split = ex["example_id"][:12], ex["split"]
        file_split = f["split"]                      # "train" or "eval": the directory it was READ from
        tag = f"{ex['product']}/{file_split}/{eid}"
        if ex["example_id"] in ids_by_split["eval" if file_split == "train" else "train"]:
            report.problems.append(f"{tag}: example appears in BOTH train and eval")
        ids_by_split[file_split].add(ex["example_id"])
        if (file_split == "eval" and split != "holdout") or (file_split == "train" and split != "train"):
            report.problems.append(f"{tag}: split label '{split}' does not match the {file_split}/ file it is in")

        # (a) direct rules, independent of the compiler
        for sid in ex["source_event_ids"]:
            ev = corpus.events.get(sid)
            if ev is None:
                report.problems.append(f"{tag}: source event {sid} is not in the local corpus")
                continue
            if ev.classification in (DataClassification.SENSITIVE, DataClassification.EXCLUDED):
                report.problems.append(f"{tag}: source event {sid} is classified {ev.classification.value}")
            if ev.training_eligible == TrainingEligibility.INELIGIBLE:
                report.problems.append(f"{tag}: source event {sid} is marked ineligible")
            if sid in invalid_events or ev.session_id in invalid_sessions:
                report.problems.append(f"{tag}: source event {sid} has been invalidated")
        if find_secret_patterns(ex):
            report.problems.append(f"{tag}: contains text matching a secret pattern")
        if content_hash(ex["product"], ex["content"]) != ex["example_id"]:
            report.problems.append(f"{tag}: example_id is not the hash of its content")
        if ledger is not None:
            entry = ledger.get(ex["group_key"])
            want = "holdout" if file_split == "eval" else "train"
            if entry is None:
                report.problems.append(f"{tag}: group {ex['group_key']} has no ledger entry")
            elif entry["split"] != want:
                report.problems.append(f"{tag}: ledger says group {ex['group_key']} is '{entry['split']}', not '{want}'")

        # (b) the full resolver and the dataset's own policy
        verdict_reasons = gov.verdicts(corpus.events[s] for s in ex["source_event_ids"] if s in corpus.events).reasons
        for r in verdict_reasons:
            report.problems.append(f"{tag}: not eligible ({r})")
        for mo in ex["model_outputs"]:
            if mo["provider"] is None:
                if not policy.allow_unattributed_model_output:
                    report.problems.append(f"{tag}: unattributed model output ({mo['event_id']})")
            elif not policy.provider_allowed(mo["provider"], mo["model"]):
                report.problems.append(f"{tag}: provider {mo['provider']} is not allowed by the dataset's policy")
        for lab in ex["labels"]:
            if lab["strength"] not in LABEL_STRENGTHS or LABEL_STRENGTHS.index(lab["strength"]) < min_rank:
                report.problems.append(f"{tag}: label '{lab['name']}' is weaker than the policy minimum")
        if not ex["labels"]:
            report.problems.append(f"{tag}: example has no label")
    # duplicate content across the two splits (and within each)
    seen: dict[str, str] = {}
    for ex in iter_examples(ref, manifest):
        key = ex["example_id"]
        if key in seen:
            report.problems.append(f"{ex['product']}/{key[:12]}: duplicate example id in the dataset")
        seen[key] = ex["split"]
    return report
