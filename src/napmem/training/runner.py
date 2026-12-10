"""A resumable, resource-aware job runner that records everything and promotes nothing.

AGENTS.md "Training jobs must":

* run only when configured resource thresholds are satisfied -> :class:`ResourceGuard.can_start`;
* yield or stop when interactive work needs the GPU           -> :class:`ResourceGuard.should_yield`
  (a ``PAUSE`` file, or other processes holding GPU memory): the job checkpoints and stops, resumably;
* be resumable from checkpoints                              -> :func:`run_job` with ``resume=<job id>``;
* record code, configuration, base model, dataset manifest, seeds, metrics, and hardware -> ``record.json``;
* produce a candidate artifact without automatically replacing the active model -> the runner
  never touches the registry as "active"; registering a candidate is a separate, explicit step.

The training itself is a pluggable :class:`TrainerBackend`. Only a fake one (tests) is provided.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Protocol

from ulid import ULID

from napmem.config import atomic_write_json, training_root
from napmem.osutil import read_text_shared
from napmem.training.hardware import GpuStatus, Probe, describe_hardware, nvidia_smi_probe
from napmem.training.job import JobSpec, Preflight, Resources, preflight


class JobRefused(RuntimeError):
    def __init__(self, job_id: str, problems: list[str]):
        super().__init__("job refused:\n  - " + "\n  - ".join(problems))
        self.job_id, self.problems = job_id, problems


class BackendUnavailable(RuntimeError):
    pass


class TrainerBackend(Protocol):
    name: str

    def prepare(self, spec: JobSpec, train_files: list[Path]) -> None: ...
    def step(self, index: int) -> dict[str, float]: ...
    def save_checkpoint(self, directory: Path, step: int) -> None: ...
    def load_checkpoint(self, directory: Path) -> int: ...
    def finalize(self, directory: Path) -> dict[str, Any]: ...


class UnavailableBackend:
    """The real trainer slot. Not implemented: training needs eligible data and a GPU run."""

    name = "qlora"

    def __getattr__(self, item: str):
        raise BackendUnavailable(
            "no real trainer backend is implemented yet (QLoRA/PEFT needs torch, transformers, peft, trl, "
            "bitsandbytes and a GPU, and eligible labelled data). See docs/training.md."
        )


class ResourceGuard:
    def __init__(
        self,
        resources: Resources,
        probe: Probe = nvidia_smi_probe,
        other_gpu_mb: Optional[Callable[[], int]] = None,
        pause_file: Optional[Path] = None,
    ):
        self.r, self.probe, self.other_gpu_mb, self.pause_file = resources, probe, other_gpu_mb, pause_file

    def can_start(self) -> tuple[bool, str]:
        gpus = self.probe()
        if not gpus:
            return (True, "no GPU (cpu allowed)") if self.r.allow_cpu else (False, "no GPU detected and allow_cpu is false")
        best: GpuStatus = max(gpus, key=lambda g: g.free_mb)
        if best.free_mb < self.r.min_free_vram_mb:
            return False, f"only {best.free_mb} MB VRAM free (need {self.r.min_free_vram_mb})"
        if best.utilization_pct > self.r.max_gpu_util_pct:
            return False, f"GPU is {best.utilization_pct}% busy (limit {self.r.max_gpu_util_pct}%)"
        return True, "ok"

    def should_yield(self) -> Optional[str]:
        if self.pause_file is not None and self.pause_file.exists():
            return "pause file present (interactive work requested the GPU)"
        if self.other_gpu_mb is not None:
            used = self.other_gpu_mb()
            if used > self.r.yield_if_other_gpu_mb:
                return f"other processes hold {used} MB of GPU memory"
        return None


def _git_commit() -> Optional[str]:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent, capture_output=True, text=True, timeout=5)
        return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else None
    except (OSError, subprocess.SubprocessError):
        return None


def code_version() -> dict[str, Optional[str]]:
    try:
        from importlib.metadata import version

        pkg = version("napmem")
    except Exception:
        pkg = None
    return {"napmem": pkg, "git_commit": _git_commit()}


def jobs_dir(home: Path) -> Path:
    return training_root(home) / "jobs"


def pause_file(home: Path) -> Path:
    return training_root(home) / "PAUSE"


def _read_json(path: Path) -> dict:
    return json.loads(read_text_shared(path))


def run_job(
    home: Path,
    spec: JobSpec,
    backend: TrainerBackend,
    guard: Optional[ResourceGuard] = None,
    resume: Optional[str] = None,
    probe: Probe = nvidia_smi_probe,
) -> dict[str, Any]:
    """Run (or resume) a job. Returns its record. Raises :class:`JobRefused` if preflight fails."""
    guard = guard or ResourceGuard(spec.resources, probe=probe, pause_file=pause_file(home))
    if resume:
        from napmem.osutil import resolve_within, validate_safe_id

        try:
            job_id = validate_safe_id(resume, "job_id")
        except ValueError as exc:
            raise JobRefused(str(resume), [str(exc)]) from None
        job_dir = jobs_dir(home) / job_id
        if not job_dir.is_dir():
            raise JobRefused(job_id, [f"no job {job_id!r} to resume"])
        saved = _read_json(job_dir / "spec.json")
        if saved != spec.to_json():
            raise JobRefused(job_id, ["the spec differs from the one this job started with (resume must not change the configuration)"])
        state = _read_json(job_dir / "state.json")
        if state.get("status") == "completed":
            raise JobRefused(job_id, ["job already completed"])
        pinned_dataset = state.get("dataset")
        if isinstance(pinned_dataset, dict) and "name" in pinned_dataset and "version" in pinned_dataset:
            spec = JobSpec(**{**spec.__dict__, "dataset": f"{pinned_dataset['name']}@{pinned_dataset['version']}"})
    else:
        job_id = str(ULID())
        job_dir = jobs_dir(home) / job_id
        job_dir.mkdir(parents=True, exist_ok=False)
        atomic_write_json(job_dir / "spec.json", spec.to_json(), 0o600)
        state = {"status": "starting", "step": 0, "resumes": 0, "dataset": None, "checkpoint": None}

    started = datetime.now(timezone.utc).isoformat()
    pf: Preflight = preflight(home, spec, probe=probe)
    problems = list(pf.problems)
    ok, why = guard.can_start()
    if not ok:
        problems.append(f"resources: {why}")
    if problems:
        state.update(status="refused", problems=problems)
        atomic_write_json(job_dir / "state.json", state, 0o600)
        raise JobRefused(job_id, problems)

    state["dataset"] = {k: pf.dataset[k] for k in ("name", "version")}
    start_step = 0
    ckpt_root = job_dir / "checkpoints"
    ckpt_root.mkdir(exist_ok=True)
    curve: list[dict[str, float]] = state.get("curve", [])
    try:
        backend.prepare(spec, pf.train_files)
        if resume and state.get("checkpoint"):
            from napmem.osutil import resolve_within

            ckpt_path = resolve_within(job_dir, state["checkpoint"])
            start_step = backend.load_checkpoint(ckpt_path)
            state["resumes"] = state.get("resumes", 0) + 1
        state.update(status="running", step=start_step)
        atomic_write_json(job_dir / "state.json", state, 0o600)

        for step in range(start_step, spec.max_steps):
            reason = guard.should_yield()
            if reason:
                rel = f"checkpoints/step-{step}"
                backend.save_checkpoint(job_dir / rel, step)
                state.update(status="paused", step=step, checkpoint=rel, paused_because=reason, curve=curve)
                atomic_write_json(job_dir / "state.json", state, 0o600)
                return {"job_id": job_id, "status": "paused", "step": step, "reason": reason}
            metrics = backend.step(step)
            curve.append({"step": step, **metrics})
            done = step + 1
            if done % spec.checkpoint_every == 0 and done < spec.max_steps:
                rel = f"checkpoints/step-{done}"
                backend.save_checkpoint(job_dir / rel, done)
                state.update(step=done, checkpoint=rel, curve=curve)
                atomic_write_json(job_dir / "state.json", state, 0o600)

        artifact = backend.finalize(job_dir / "artifact")
    except BaseException as exc:
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}", curve=curve)
        try:
            atomic_write_json(job_dir / "state.json", state, 0o600)
        except OSError:
            pass
        raise
    record = {
        "record_version": 1,
        "job_id": job_id,
        "name": spec.name,
        "purpose": spec.purpose,
        "status": "completed",
        "started_at": started,
        "ended_at": datetime.now(timezone.utc).isoformat(),
        "backend": backend.name,
        "code_version": code_version(),
        "config_hash": spec.config_hash(),
        "config": spec.to_json(),
        "base_model": spec.base_model,
        "method": spec.method,
        "dataset": pf.dataset,
        "train_files": sorted(p.name for p in pf.train_files),
        "train_data_sha256": pf.train_data_sha256,
        "train_example_count": pf.train_example_count,
        "seed": spec.seed,
        "steps": spec.max_steps,
        "resumes": state.get("resumes", 0),
        "metrics": {"final": curve[-1] if curve else {}, "points": len(curve)},
        "hardware": pf.hardware,
        "artifact": artifact,
        "note": "a candidate only: nothing here changes the active model",
    }
    atomic_write_json(job_dir / "record.json", record, 0o600)
    blob = (job_dir / "record.json").read_bytes()
    record["record_sha256"] = hashlib.sha256(blob).hexdigest()
    state.update(status="completed", step=spec.max_steps, curve=curve)
    atomic_write_json(job_dir / "state.json", state, 0o600)
    return record


def load_record(home: Path, job_id: str) -> dict:
    from napmem.osutil import validate_safe_id

    validate_safe_id(job_id, "job_id")
    path = jobs_dir(home) / job_id / "record.json"
    data = path.read_bytes()
    rec = json.loads(data.decode("utf-8"))
    rec["record_sha256"] = hashlib.sha256(data).hexdigest()
    return rec


def list_jobs(home: Path) -> list[dict]:
    root = jobs_dir(home)
    out = []
    if root.is_dir():
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            try:
                st = _read_json(d / "state.json")
            except (OSError, ValueError):
                st = {"status": "unknown"}
            out.append({"job_id": d.name, **{k: st.get(k) for k in ("status", "step", "resumes")}})
    return out


def register_candidate(home: Path, job_id: str, note: str = "", allow_fake: bool = False) -> str:
    """Register a COMPLETED job's artifact as a candidate. Never makes it active."""
    from napmem.models.registry import Registry

    try:
        rec = load_record(home, job_id)
    except FileNotFoundError:
        raise RuntimeError(f"job {job_id!r} has no completed record: only a completed job can be registered") from None
    if rec.get("status") != "completed":
        raise RuntimeError("only a completed job can be registered")
    art = rec["artifact"]
    return Registry(home).register_candidate(
        purpose=rec["purpose"], base_model=rec["base_model"], method=rec["method"], job_id=job_id,
        job_record_sha256=rec["record_sha256"], dataset=rec["dataset"], artifact=art, note=note, allow_fake=allow_fake,
    )


# ── a fake backend (tests / dry runs). It does NOT train anything. ──────────


class FakeBackend:
    """Deterministic stand-in for a trainer: pure arithmetic, no ML. Records what it was given."""

    name = "fake"

    def __init__(self) -> None:
        self.files: list[Path] = []
        self.seed = 0
        self.steps_run: list[int] = []
        self.loaded_from: Optional[int] = None

    def prepare(self, spec: JobSpec, train_files: list[Path]) -> None:
        self.files, self.seed = list(train_files), spec.seed

    def step(self, index: int) -> dict[str, float]:
        self.steps_run.append(index)
        return {"loss": round(1.0 / (1 + index) + (self.seed % 7) * 1e-3, 6)}

    def save_checkpoint(self, directory: Path, step: int) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "state.json").write_text(json.dumps({"step": step, "seed": self.seed}), encoding="utf-8", newline="\n")

    def load_checkpoint(self, directory: Path) -> int:
        step = json.loads((directory / "state.json").read_text(encoding="utf-8"))["step"]
        self.loaded_from = step
        return step

    def finalize(self, directory: Path) -> dict[str, Any]:
        directory.mkdir(parents=True, exist_ok=True)
        body = json.dumps({"fake": True, "seed": self.seed, "files": sorted(p.name for p in self.files)}, sort_keys=True).encode("utf-8")
        (directory / "adapter.fake").write_bytes(body)
        return {"path": "artifact/adapter.fake", "sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body), "fake": True}
