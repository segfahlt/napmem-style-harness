"""The model registry: an append-only, hash-chained ledger of everything that happens to a
candidate model, and the only place a model can become "active".

Events (each carries the hash of the previous one, so edits are detectable):

``candidate_registered``  a trained artifact, with the job record it came from
``evaluation_recorded``   a held-out evaluation (checked for contamination, see below)
``shadow_recorded``       shadow/canary sessions
``rejected``              a candidate that will not be promoted
``promoted``              a candidate becomes active for a purpose (human-confirmed, gates passed)
``rolled_back``           the active model for a purpose reverts to the previous one

Active model per purpose = the most recent ``promoted`` not undone by a ``rolled_back``.
Promotion NEVER happens as a side effect of training or evaluating: it is an explicit
:func:`promote` call that re-runs every gate and requires ``confirmed=True``.

**Contamination check.** An evaluation records the ids of the examples it was run on. At record
time they must (a) all be examples in the ``eval/`` split of the named dataset, and (b) share no
id with the ``train/`` split of the dataset the candidate was trained on (nor with any dataset
it was trained on), otherwise the evaluation is refused.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from napmem.config import models_root
from napmem.datasets import audit as dataset_audit
from napmem.datasets import store as dataset_store
from napmem.locking import device_lock
from napmem.models import gates
from napmem.osutil import O_BINARY, write_all

GENESIS = "0" * 64
PURPOSES = ("memory_navigation", "context_selection", "routing", "evaluator", "style")


class RegistryError(RuntimeError):
    pass


class RegistryCorruptError(RegistryError):
    pass


def _chain_hash(prev: str, entry: dict) -> str:
    return hashlib.sha256((prev + json.dumps(entry, sort_keys=True, separators=(",", ":"))).encode("utf-8")).hexdigest()


@dataclass
class ModelState:
    candidate: dict[str, Any]
    evaluations: list[dict[str, Any]]
    shadows: list[dict[str, Any]]
    rejected: Optional[str] = None


class Registry:
    def __init__(self, home: Path):
        self.home = home
        self.dir = models_root(home)
        self.path = self.dir / "registry.jsonl"
        self.entries: list[dict[str, Any]] = []
        self._tip = GENESIS
        self._load()

    # ── ledger ──────────────────────────────────────────────────────────────

    def _load(self) -> None:
        self.entries, self._tip = [], GENESIS
        if not self.path.exists():
            return
        data = self.path.read_bytes()
        if data and not data.endswith(b"\n"):
            raise RegistryCorruptError(f"{self.path}: truncated last line")
        for lineno, line in enumerate(data.split(b"\n"), start=1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line.decode("utf-8"))
                entry, prev, claimed = rec["entry"], rec["prev"], rec["hash"]
            except (ValueError, KeyError, UnicodeDecodeError):
                raise RegistryCorruptError(f"{self.path}:{lineno}: unreadable entry") from None
            if prev != self._tip or _chain_hash(prev, entry) != claimed:
                raise RegistryCorruptError(f"{self.path}:{lineno}: hash chain broken (registry was modified)")
            self.entries.append(entry)
            self._tip = claimed

    @property
    def tip(self) -> str:
        return self._tip

    def _append_locked(self, type_: str, payload: dict[str, Any]) -> dict[str, Any]:
        entry = {"seq": len(self.entries) + 1, "type": type_, "at": datetime.now(timezone.utc).isoformat(), "payload": payload}
        digest = _chain_hash(self._tip, entry)
        line = json.dumps({"entry": entry, "prev": self._tip, "hash": digest}, sort_keys=True, separators=(",", ":")) + "\n"
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | O_BINARY, 0o600)
        try:
            write_all(fd, line.encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)
        self.entries.append(entry)
        self._tip = digest
        return entry

    def _append(self, type_: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.dir.mkdir(parents=True, exist_ok=True)
        with device_lock(self.dir):
            self._load()
            return self._append_locked(type_, payload)

    # ── views ───────────────────────────────────────────────────────────────

    def models(self) -> dict[str, ModelState]:
        out: dict[str, ModelState] = {}
        active: dict[str, list[str]] = {}
        for e in self.entries:
            p, t = e["payload"], e["type"]
            if t == "candidate_registered":
                out[p["model_id"]] = ModelState(candidate=p, evaluations=[], shadows=[])
            elif t == "evaluation_recorded":
                out[p["model_id"]].evaluations.append(p)
            elif t == "shadow_recorded":
                out[p["model_id"]].shadows.append(p)
            elif t == "rejected":
                out[p["model_id"]].rejected = p["reason"]
        return out

    def active_by_purpose(self) -> dict[str, list[str]]:
        """purpose -> stack of promoted model ids (last = active)."""
        stacks: dict[str, list[str]] = {}
        for e in self.entries:
            p = e["payload"]
            if e["type"] == "promoted":
                stacks.setdefault(p["purpose"], []).append(p["model_id"])
            elif e["type"] == "rolled_back":
                stack = stacks.get(p["purpose"], [])
                if stack:
                    stack.pop()
        return stacks

    def active(self, purpose: str) -> Optional[str]:
        stack = self.active_by_purpose().get(purpose, [])
        return stack[-1] if stack else None

    def get(self, model_id: str) -> ModelState:
        models = self.models()
        matches = [m for m in models if m == model_id or m.startswith(model_id)]
        if len(matches) != 1:
            raise RegistryError(f"{'no' if not matches else 'ambiguous'} model {model_id!r}")
        return models[matches[0]]

    # ── operations ──────────────────────────────────────────────────────────

    def register_candidate(self, *, purpose: str, base_model: str, method: str, job_id: str, job_record_sha256: str,
                           dataset: dict[str, str], artifact: dict[str, Any], note: str = "", allow_fake: bool = False) -> str:
        if artifact.get("fake") and not allow_fake:
            raise RegistryError("this artifact came from the fake test backend: no model was trained, so it cannot be a candidate")
        if purpose not in PURPOSES:
            raise RegistryError(f"purpose must be one of {', '.join(PURPOSES)}")
        for key in ("name", "version", "dataset_id"):
            if key not in dataset:
                raise RegistryError(f"dataset must include {key}")
        model_id = hashlib.sha256(json.dumps(
            {"purpose": purpose, "base": base_model, "job": job_record_sha256, "artifact": artifact.get("sha256")}, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        self.dir.mkdir(parents=True, exist_ok=True)
        with device_lock(self.dir):
            self._load()
            if model_id in self.models():
                raise RegistryError(f"candidate {model_id} is already registered")
            self._append_locked("candidate_registered", {
                "model_id": model_id, "purpose": purpose, "base_model": base_model, "method": method, "job_id": job_id,
                "job_record_sha256": job_record_sha256, "dataset": dataset, "artifact": artifact, "note": note,
            })
        return model_id

    def record_evaluation(self, model_id: str, report: dict[str, Any]) -> dict[str, Any]:
        """Validate and record a held-out evaluation. Refuses contaminated or malformed reports."""
        state = self.get(model_id)
        model_id = state.candidate["model_id"]
        _require(report, ("suite", "kind", "dataset", "example_ids", "metrics", "primary_metric", "higher_is_better", "baselines"))
        if report["kind"] not in gates.EVAL_KINDS:
            raise RegistryError(f"kind must be one of {', '.join(gates.EVAL_KINDS)}")
        ids = report["example_ids"]
        if not isinstance(ids, list) or not ids or len(set(ids)) != len(ids) or not all(isinstance(i, str) for i in ids):
            raise RegistryError("example_ids must be a non-empty list of unique ids")
        if report["kind"] in ("regression", "safety") and not report.get("checks"):
            raise RegistryError(f"a {report['kind']} evaluation must list its checks ([{{name, passed}}])")

        eval_ref = dataset_store.resolve(self.home, report["dataset"])
        live = dataset_audit.verify(self.home, eval_ref)           # the live state, not an optional marker file
        if live.tainted_examples or live.problems:
            raise RegistryError(f"evaluation dataset {report['dataset']} is tainted by a later invalidation or no longer intact")
        eval_ids = {ex["example_id"] for ex in dataset_store.iter_examples(eval_ref, split="eval")}
        outside = sorted(set(ids) - eval_ids)
        if outside:
            raise RegistryError(f"{len(outside)} evaluated example(s) are not in the eval/ split of {report['dataset']} "
                                f"(e.g. {outside[0][:12]}): evaluation must use held-out data only")
        trained_ids: set[str] = set()
        for ds in [state.candidate["dataset"], *state.candidate.get("also_trained_on", [])]:
            ref = dataset_store.resolve(self.home, f"{ds['name']}@{ds['version']}")
            trained_ids |= {ex["example_id"] for ex in dataset_store.iter_examples(ref, split="train")}
        leaked = sorted(set(ids) & trained_ids)
        if leaked:
            raise RegistryError(f"{len(leaked)} evaluated example(s) were in the candidate's training data "
                                f"(e.g. {leaked[0][:12]}): contaminated evaluation refused")

        if not isinstance(report["metrics"], dict) or not isinstance(report["baselines"], dict):
            raise RegistryError("metrics and baselines must be JSON objects")
        for k, v in report["metrics"].items():
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise RegistryError(f"metric {k!r} must be a finite number")
        for bname, bmetrics in report["baselines"].items():
            if not isinstance(bmetrics, dict):
                raise RegistryError(f"baseline {bname!r} must be a JSON object")
            for k, v in bmetrics.items():
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                    raise RegistryError(f"baseline {bname!r} metric {k!r} must be a finite number")
        for opt_key in ("latency_p95_ms", "cost_micro_usd"):
            ov = report.get(opt_key)
            if ov is not None and (isinstance(ov, bool) or not isinstance(ov, (int, float)) or not math.isfinite(ov)):
                raise RegistryError(f"{opt_key} must be a finite number")

        purpose = state.candidate["purpose"]
        current_active = self.active(purpose)
        payload = {
            "model_id": model_id, "suite": report["suite"], "kind": report["kind"],
            "dataset": {"name": eval_ref.name, "version": eval_ref.version},
            "example_ids_sha256": hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest(),
            "n_examples": len(ids), "metrics": report["metrics"], "primary_metric": report["primary_metric"],
            "higher_is_better": bool(report["higher_is_better"]), "baselines": report["baselines"],
            "checks": report.get("checks", []), "latency_p95_ms": report.get("latency_p95_ms"),
            "cost_micro_usd": report.get("cost_micro_usd"),
            "active_model_id": current_active if "active" in report["baselines"] else None,
        }
        return self._append("evaluation_recorded", payload)

    def record_shadow(self, model_id: str, sessions: int, problems: int, mode: str = "shadow", note: str = "") -> dict[str, Any]:
        state = self.get(model_id)
        if mode not in ("shadow", "canary"):
            raise RegistryError("mode must be 'shadow' or 'canary'")
        if sessions < 1 or problems < 0:
            raise RegistryError("sessions must be >= 1 and problems >= 0")
        return self._append("shadow_recorded", {"model_id": state.candidate["model_id"], "sessions": sessions, "problems": problems, "mode": mode, "note": note})

    def reject(self, model_id: str, reason: str) -> dict[str, Any]:
        state = self.get(model_id)
        if self.active(state.candidate["purpose"]) == state.candidate["model_id"]:
            raise RegistryError("an active model cannot be rejected; roll it back first")
        if not reason.strip():
            raise RegistryError("give a reason")
        return self._append("rejected", {"model_id": state.candidate["model_id"], "reason": reason})

    def blockers(self, model_id: str, confirmed: bool = False, policy: Optional[gates.PromotionPolicy] = None) -> list[str]:
        state = self.get(model_id)
        purpose = state.candidate["purpose"]
        policy = policy or gates.load_policy(self.home)
        active_id = self.active(purpose)
        active = self.models()[active_id].candidate if active_id else None
        cand = dict(state.candidate, rejected=state.rejected)
        return gates.check_promotable(cand, state.evaluations, state.shadows, active, policy, confirmed)

    def promote(self, model_id: str, confirmed: bool = False, policy: Optional[gates.PromotionPolicy] = None) -> dict[str, Any]:
        """Promote a candidate to active. Re-checks every gate; raises with the full list if any fail."""
        self.dir.mkdir(parents=True, exist_ok=True)
        with device_lock(self.dir):
            self._load()
            state = self.get(model_id)
            model_id = state.candidate["model_id"]
            purpose = state.candidate["purpose"]
            if self.active(purpose) == model_id:
                raise RegistryError(f"not promotable:\n  - candidate {model_id} is already the active model")
            policy = policy or gates.load_policy(self.home)
            failures = self.blockers(model_id, confirmed, policy)
            # Re-verify live dataset integrity/taint for training & evaluation datasets.
            checked_ds: set[str] = set()
            ds_specs = [state.candidate["dataset"]] + [e["dataset"] for e in state.evaluations if isinstance(e.get("dataset"), dict)]
            for ds in ds_specs:
                ref_str = f"{ds['name']}@{ds['version']}"
                if ref_str in checked_ds:
                    continue
                checked_ds.add(ref_str)
                try:
                    ref = dataset_store.resolve(self.home, ref_str)
                    live = dataset_audit.verify(self.home, ref)
                    if live.tainted_examples or live.problems:
                        failures.append(f"dataset {ref_str} is tainted or no longer intact")
                except Exception as exc:  # noqa: BLE001
                    failures.append(f"dataset {ref_str} could not be verified ({exc})")
            if failures:
                raise RegistryError("not promotable:\n  - " + "\n  - ".join(failures))
            return self._append_locked("promoted", {
                "model_id": model_id, "purpose": purpose, "replaces": self.active(purpose), "confirmed_by": "human",
                "policy_hash": gates.policy_hash(policy),
            })

    def rollback(self, purpose: str, reason: str) -> dict[str, Any]:
        if not reason.strip():
            raise RegistryError("give a reason")
        self.dir.mkdir(parents=True, exist_ok=True)
        with device_lock(self.dir):
            self._load()
            stack = self.active_by_purpose().get(purpose, [])
            if not stack:
                raise RegistryError(f"no promoted model for purpose {purpose!r} to roll back")
            return self._append_locked("rolled_back", {"purpose": purpose, "from_model_id": stack[-1], "to_model_id": stack[-2] if len(stack) > 1 else None, "reason": reason})


def _require(report: dict, keys: tuple[str, ...]) -> None:
    missing = [k for k in keys if k not in report]
    if missing:
        raise RegistryError(f"evaluation report is missing: {', '.join(missing)}")
