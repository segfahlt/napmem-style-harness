"""``napmem train ...`` and ``napmem models ...``: jobs, the registry, and promotion (always manual)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

from napmem.config import napmem_home
from napmem.models import gates
from napmem.models.registry import PURPOSES, Registry, RegistryCorruptError, RegistryError
from napmem.training import runner
from napmem.training.job import JobSpecError, parse_spec, preflight

train_app = typer.Typer(add_completion=False, no_args_is_help=True, help="Training jobs (see docs/training.md). No real trainer exists yet.")
models_app = typer.Typer(add_completion=False, no_args_is_help=True, help="Candidate models, evaluations and promotion. Promotion is never automatic.")
policy_app = typer.Typer(add_completion=False, no_args_is_help=True, help="The promotion policy.")
models_app.add_typer(policy_app, name="policy")


def _fail(msg: str, code: int = 1) -> "typer.Exit":
    typer.echo(msg, err=True)
    return typer.Exit(code=code)


def _load_spec(path: Path):
    try:
        return parse_spec(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, JobSpecError) as exc:
        raise _fail(f"{path}: {exc}", 2)


def _registry() -> Registry:
    try:
        return Registry(napmem_home())
    except RegistryCorruptError as exc:
        raise _fail(str(exc))


# ── train ───────────────────────────────────────────────────────────────────


@train_app.command("preflight")
def train_preflight(spec_file: Path) -> None:
    """Check a job spec without starting it: audited train/ data only, hardware, resources."""
    spec = _load_spec(spec_file)
    pf = preflight(napmem_home(), spec)
    guard = runner.ResourceGuard(spec.resources)
    can, why = guard.can_start()
    typer.echo(f"dataset: {pf.dataset['name']}@{pf.dataset['version']}" if pf.dataset else "dataset: (unresolved)")
    typer.echo(f"train examples: {pf.train_example_count}  ({len(pf.train_files)} file(s), train/ only)")
    typer.echo(f"hardware: {pf.hardware['platform']}; GPUs: {', '.join(g['name'] for g in pf.hardware['gpus']) or 'none detected'}")
    typer.echo(f"resources: {'ok' if can else 'NOT READY: ' + why}")
    for p in pf.problems:
        typer.echo(f"  PROBLEM: {p}", err=True)
    if pf.problems or not can:
        raise typer.Exit(code=1)
    typer.echo("preflight OK")


@train_app.command("run")
def train_run(
    spec_file: Path,
    backend: str = typer.Option("qlora", "--backend", help="qlora (not implemented) | fake (pipeline dry run: trains NOTHING)"),
    resume: Optional[str] = typer.Option(None, "--resume", help="Resume a paused job id"),
) -> None:
    """Run (or resume) a job. Produces a candidate artifact; never changes the active model."""
    spec = _load_spec(spec_file)
    if backend == "fake":
        typer.echo("FAKE backend: nothing is being trained; this only exercises the pipeline (its artifact can never be registered).", err=True)
        be = runner.FakeBackend()
    elif backend == "qlora":
        be = runner.UnavailableBackend()
    else:
        raise _fail("--backend must be 'qlora' or 'fake'", 2)
    try:
        out = runner.run_job(napmem_home(), spec, be, resume=resume)
    except runner.JobRefused as exc:
        raise _fail(str(exc))
    except runner.BackendUnavailable as exc:
        raise _fail(str(exc))
    if out["status"] == "paused":
        typer.echo(f"paused at step {out['step']} ({out['reason']}); resume with: napmem train run {spec_file} --resume {out['job_id']}")
        return
    typer.echo(f"completed job {out['job_id']}  record sha256 {out['record_sha256'][:16]}")
    typer.echo("register it as a candidate with: napmem train register " + out["job_id"])


@train_app.command("jobs")
def train_jobs() -> None:
    jobs = runner.list_jobs(napmem_home())
    if not jobs:
        typer.echo("no jobs")
    for j in jobs:
        typer.echo(f"{j['job_id']}  {j['status']}  step {j['step']}  resumes {j['resumes']}")


@train_app.command("register")
def train_register(job_id: str, note: str = typer.Option("", "--note")) -> None:
    """Register a completed job's artifact as a CANDIDATE (it is not active, and cannot become so without evaluation + confirmation)."""
    try:
        mid = runner.register_candidate(napmem_home(), job_id, note)
    except (RuntimeError, RegistryError) as exc:
        raise _fail(str(exc))
    typer.echo(f"registered candidate {mid} (not active)")


@train_app.command("pause")
def train_pause() -> None:
    """Ask running jobs to checkpoint and stop: interactive work needs the GPU."""
    p = runner.pause_file(napmem_home())
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("interactive work requested the GPU\n", encoding="utf-8", newline="\n")
    typer.echo("pause requested; running jobs will checkpoint and stop at the next step")


@train_app.command("unpause")
def train_unpause() -> None:
    runner.pause_file(napmem_home()).unlink(missing_ok=True)
    typer.echo("pause cleared; resume paused jobs with `napmem train run <spec> --resume <job>`")


# ── models ──────────────────────────────────────────────────────────────────


@models_app.command("list")
def models_list() -> None:
    reg = _registry()
    stacks = reg.active_by_purpose()
    models = reg.models()
    if not models:
        typer.echo("no candidate models")
    for mid, st in models.items():
        c = st.candidate
        active = stacks.get(c["purpose"], [])[-1:] == [mid]
        flag = "ACTIVE" if active else ("rejected" if st.rejected else "candidate")
        typer.echo(f"{mid}  {c['purpose']}  {flag}  base {c['base_model']}  {len(st.evaluations)} eval(s), {sum(s['sessions'] for s in st.shadows)} shadow session(s)")
    for purpose in PURPOSES:
        if purpose in stacks and stacks[purpose]:
            typer.echo(f"active[{purpose}] = {stacks[purpose][-1]}")


@models_app.command("show")
def models_show(model_id: str) -> None:
    try:
        st = _registry().get(model_id)
    except RegistryError as exc:
        raise _fail(str(exc))
    typer.echo(json.dumps({"candidate": st.candidate, "rejected": st.rejected, "evaluations": st.evaluations, "shadows": st.shadows}, indent=2, sort_keys=True))


@models_app.command("eval")
def models_eval(model_id: str, report_file: Path) -> None:
    """Record a held-out evaluation (refused if it uses train data or anything the candidate was trained on)."""
    try:
        report = json.loads(report_file.read_text(encoding="utf-8"))
        entry = _registry().record_evaluation(model_id, report)
    except (OSError, ValueError, RegistryError) as exc:
        raise _fail(str(exc))
    typer.echo(f"recorded {entry['payload']['kind']} evaluation '{entry['payload']['suite']}' on {entry['payload']['n_examples']} held-out example(s)")


@models_app.command("shadow")
def models_shadow(model_id: str, sessions: int = typer.Option(..., "--sessions"), problems: int = typer.Option(0, "--problems"),
                  mode: str = typer.Option("shadow", "--mode"), note: str = typer.Option("", "--note")) -> None:
    try:
        _registry().record_shadow(model_id, sessions, problems, mode, note)
    except RegistryError as exc:
        raise _fail(str(exc))
    typer.echo("recorded")


@models_app.command("check")
def models_check(model_id: str) -> None:
    """List everything still blocking promotion."""
    try:
        failures = _registry().blockers(model_id, confirmed=True)
    except (RegistryError, gates.GatePolicyError) as exc:
        raise _fail(str(exc))
    if failures:
        for f in failures:
            typer.echo(f"  BLOCKED: {f}")
        raise typer.Exit(code=1)
    typer.echo("every gate passes; promote with: napmem models promote <id> --confirm")


@models_app.command("promote")
def models_promote(model_id: str, confirm: bool = typer.Option(False, "--confirm", help="A human has reviewed the evidence")) -> None:
    """Make a candidate the active model for its purpose. Re-checks every gate; requires --confirm."""
    try:
        entry = _registry().promote(model_id, confirmed=confirm)
    except (RegistryError, gates.GatePolicyError) as exc:
        raise _fail(str(exc))
    p = entry["payload"]
    typer.echo(f"promoted {p['model_id']} for {p['purpose']} (replaces {p['replaces'] or 'nothing'}); roll back with: napmem models rollback --purpose {p['purpose']} --reason ...")


@models_app.command("reject")
def models_reject(model_id: str, reason: str = typer.Option(..., "--reason")) -> None:
    try:
        _registry().reject(model_id, reason)
    except RegistryError as exc:
        raise _fail(str(exc))
    typer.echo("rejected")


@models_app.command("rollback")
def models_rollback(purpose: str = typer.Option(..., "--purpose"), reason: str = typer.Option(..., "--reason")) -> None:
    """Revert the active model for a purpose to the previous one (or to none)."""
    try:
        entry = _registry().rollback(purpose, reason)
    except RegistryError as exc:
        raise _fail(str(exc))
    typer.echo(f"rolled back {purpose}: now {entry['payload']['to_model_id'] or 'no active model'}")


@policy_app.command("show")
def policy_show() -> None:
    try:
        p = gates.load_policy(napmem_home())
    except gates.GatePolicyError as exc:
        raise _fail(str(exc))
    typer.echo(f"policy hash: {gates.policy_hash(p)}")
    for k, v in sorted(p.to_json().items()):
        typer.echo(f"  {k}: {v}")


@policy_app.command("init")
def policy_init(force: bool = typer.Option(False, "--force")) -> None:
    path = gates.policy_path(napmem_home())
    if path.exists() and not force:
        raise _fail(f"{path} already exists (use --force)")
    gates.save_policy(gates.PromotionPolicy(), napmem_home())
    typer.echo(f"wrote {path}")
