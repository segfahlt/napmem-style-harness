"""``napmem data ...`` (governance annotations) and ``napmem datasets ...`` (compiler)."""

from __future__ import annotations

import json
from typing import Optional

import typer

from napmem import annotations
from napmem.config import napmem_home
from napmem.datasets import audit as audit_mod
from napmem.datasets import store
from napmem.datasets.compiler import compile_examples
from napmem.datasets.loader import load_corpus
from napmem.datasets.policy import DatasetPolicy, PolicyError, load_policy, save_policy
from napmem.datasets.products import PRODUCTS
from napmem.datasets.splits import LedgerCorruptError, SplitLedger

data_app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Govern captured data: invalidate/delete, set eligibility, revoke, pin to the evaluation set. "
    "Raw events are never edited; each of these writes a new annotation event.",
)
datasets_app = typer.Typer(
    add_completion=False, no_args_is_help=True, help="Compile, inspect and audit training datasets (see docs/dataset-contract.md)."
)
policy_app = typer.Typer(add_completion=False, no_args_is_help=True, help="The dataset policy (fail-closed by default).")
datasets_app.add_typer(policy_app, name="policy")


def _target(event: Optional[str], session: Optional[str], artifact: Optional[str] = None) -> tuple[str, str]:
    given = [(k, v) for k, v in (("event", event), ("session", session), ("artifact", artifact)) if v]
    if len(given) != 1:
        typer.echo("give exactly one of --event, --session" + (" or --artifact" if artifact is not None else ""), err=True)
        raise typer.Exit(code=2)
    return given[0]


def _done(env) -> None:
    typer.echo(f"recorded {env.event_type.value} (event_id={env.event_id})")


@data_app.command("invalidate")
def data_invalidate(
    event: Optional[str] = typer.Option(None, "--event", help="An event id"),
    session: Optional[str] = typer.Option(None, "--session", help="A whole session id"),
    artifact: Optional[str] = typer.Option(None, "--artifact", help="An artifact sha256"),
    reason: str = typer.Option("deleted", "--reason", help="deleted|secret|license|incorrect|private|other"),
    note: Optional[str] = typer.Option(None, "--note"),
) -> None:
    """Mark data deleted/invalid. Nothing is erased; datasets treat it as gone from now on."""
    kind, target = _target(event, session, artifact)
    try:
        _done(annotations.invalidate(napmem_home(), kind, target, reason=reason, note=note))
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2)


@data_app.command("eligibility")
def data_eligibility(
    event: Optional[str] = typer.Option(None, "--event"),
    session: Optional[str] = typer.Option(None, "--session"),
    eligible: bool = typer.Option(False, "--eligible", help="Allow training use (never overrides a restriction)"),
    ineligible: bool = typer.Option(False, "--ineligible", help="Forbid training use"),
    classify: Optional[str] = typer.Option(None, "--classify", help="sensitive|excluded|unclassified"),
    note: Optional[str] = typer.Option(None, "--note"),
) -> None:
    """Mark an event or session eligible/ineligible for training and/or classify it."""
    kind, target = _target(event, session)
    if eligible and ineligible:
        typer.echo("choose --eligible or --ineligible, not both", err=True)
        raise typer.Exit(code=2)
    value = "eligible" if eligible else "ineligible" if ineligible else None
    try:
        _done(annotations.set_eligibility(napmem_home(), kind, target, value, classify, note))
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2)


@data_app.command("revoke")
def data_revoke(
    annotation_ids: list[str] = typer.Argument(..., help="Event ids of governance annotations to cancel"),
    note: Optional[str] = typer.Option(None, "--note"),
) -> None:
    """Cancel earlier governance annotations (not raw events)."""
    try:
        _done(annotations.revoke(napmem_home(), annotation_ids, note))
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2)


@data_app.command("pin-eval")
def data_pin_eval(
    session: str = typer.Option(..., "--session"),
    note: Optional[str] = typer.Option(None, "--note"),
) -> None:
    """Reserve a session for the permanent evaluation set. Do this BEFORE it is ever trained on."""
    try:
        _done(annotations.pin_eval(napmem_home(), session, note))
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2)


@policy_app.command("show")
def policy_show(as_json: bool = typer.Option(False, "--json")) -> None:
    """Show the effective policy (restrictive defaults if no file exists)."""
    try:
        policy = load_policy(napmem_home())
    except PolicyError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1)
    if as_json:
        typer.echo(json.dumps(policy.to_json(), indent=2, sort_keys=True))
        return
    typer.echo(f"policy hash: {policy.canonical_hash()}")
    for key, value in sorted(policy.to_json().items()):
        typer.echo(f"  {key}: {value}")


@policy_app.command("init")
def policy_init(force: bool = typer.Option(False, "--force", help="Overwrite an existing policy file")) -> None:
    """Write the restrictive default policy to edit by hand."""
    from napmem.config import dataset_policy_file

    path = dataset_policy_file(napmem_home())
    if path.exists() and not force:
        typer.echo(f"{path} already exists (use --force to overwrite)", err=True)
        raise typer.Exit(code=1)
    save_policy(DatasetPolicy(), napmem_home())
    typer.echo(f"wrote {path}")


# ── compiler commands ───────────────────────────────────────────────────────


def _policy_or_exit() -> DatasetPolicy:
    try:
        return load_policy(napmem_home())
    except PolicyError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1)


def _ref_or_exit(spec: str):
    try:
        return store.resolve(napmem_home(), spec)
    except store.DatasetError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1)


@datasets_app.command("build")
def datasets_build(
    name: str = typer.Option("personal", "--name", help="Dataset name"),
    product: Optional[list[str]] = typer.Option(None, "--product", help=f"Limit to products ({', '.join(PRODUCTS)}); repeatable"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Compile and report, write nothing (the split ledger is not touched either)"),
) -> None:
    """Compile a validated, redacted, versioned dataset from everything captured (all devices)."""
    home = napmem_home()
    policy = _policy_or_exit()
    products = tuple(product) if product else PRODUCTS
    try:
        result = compile_examples(home, policy, products=products, record_splits=not dry_run)
    except (ValueError, LedgerCorruptError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1)

    c = result.corpus
    typer.echo(f"corpus: {c['events']} event(s) from {c['files_scanned']} file(s); {c['duplicates']} duplicate(s), "
               f"{c['conflicts']} conflict(s), {c['quarantined']} quarantined")
    counts = result.counts()
    typer.echo(f"examples: {counts['examples']}  ({', '.join(f'{k}: {v}' for k, v in counts['by_product_split'].items()) or 'none'})")
    typer.echo(f"excluded candidates: {counts['excluded']}")
    for reason, n in counts["excluded_reasons"].items():
        typer.echo(f"  {n:>5}  {reason}")
    for line in result.split_conflicts:
        typer.echo(f"  split conflict: {line}", err=True)
    for line in result.warnings:
        typer.echo(f"  warning: {line}", err=True)
    unknown = counts["excluded_reasons"].get("eligibility:unknown", 0)
    if counts["examples"] == 0 and unknown:
        typer.echo(
            "hint: nothing is eligible yet. Eligibility is opt-in. Mark data eligible with\n"
            "  napmem data eligibility --session <id> --eligible      (or --event <id>)\n"
            "or opt in globally by setting \"default_eligibility\": \"eligible\" in the dataset policy\n"
            "(napmem datasets policy init, then edit). Model output also needs its provider in "
            "\"allowed_providers\" (the provider-terms review)."
        )
    if dry_run:
        typer.echo("(dry run: nothing written)")
        return
    ref, manifest, created = store.write_dataset(home, name, result, policy, products)
    typer.echo(f"{'wrote' if created else 'already exists (identical content):'} {ref.name}@{ref.version}")
    typer.echo("train on files under train/ ONLY; eval/ is permanent evaluation data.")


@datasets_app.command("list")
def datasets_list() -> None:
    """List compiled datasets and their versions."""
    home = napmem_home()
    found = store.list_datasets(home)
    if not found:
        typer.echo("no datasets yet (napmem datasets build)")
    for name, refs in found.items():
        for ref in refs:
            m = store.load_manifest(ref)
            taint = "  TAINTED" if audit_mod.is_tainted(home, ref) else ""
            n = m["counts"]["examples"]
            typer.echo(f"{ref.name}@{ref.version}  {m['created_at'][:19]}  {n} example(s), {m['counts']['excluded']} excluded{taint}")


@datasets_app.command("inspect")
def datasets_inspect(
    spec: str = typer.Argument(..., help="name or name@version"),
    examples: int = typer.Option(3, "--examples", help="Show this many sample examples"),
    product: Optional[str] = typer.Option(None, "--product"),
    split: Optional[str] = typer.Option(None, "--split", help="train or eval"),
) -> None:
    """Show exactly what a dataset contains: manifest, files, policy, and sample examples."""
    ref = _ref_or_exit(spec)
    m = store.load_manifest(ref)
    typer.echo(f"{ref.name}@{ref.version}  (id {m['dataset_id'][:16]}, compiler {m['compiler_version']})")
    typer.echo(f"policy hash: {m['policy']['hash'][:16]}   split: {m['split']['rule']['holdout_bp']} bp of {m['split']['rule']['group_by']}s held out")
    typer.echo(f"inputs: {m['inputs']['events']} event(s), snapshot {m['inputs']['snapshot_hash'][:16]}")
    for f in m["files"]:
        typer.echo(f"  {f['path']:<28} {f['lines']:>6} example(s)  {f['sha256'][:12]}")
    typer.echo(f"excluded: {m['excluded']['count']} (see excluded.jsonl: reasons and provenance, no content)")
    for r, n in m["counts"]["excluded_reasons"].items():
        typer.echo(f"  {n:>5}  {r}")
    for line in m["usage"].values():
        typer.echo(line)
    shown = 0
    for ex in store.iter_examples(ref, m, split=split, product=product):
        if shown >= examples:
            break
        body = json.dumps(ex["content"], ensure_ascii=False)
        typer.echo(f"- {ex['product']}/{ex['split']} {ex['example_id'][:12]}  labels={[l['strength'] for l in ex['labels']]}  {body[:300]}{'…' if len(body) > 300 else ''}")
        shown += 1


@datasets_app.command("explain")
def datasets_explain(spec: str = typer.Argument(...), example_id: str = typer.Argument(..., help="An example id (a unique prefix is enough)")) -> None:
    """Why is this example in the dataset? Full content, labels, and every source event."""
    home = napmem_home()
    ref = _ref_or_exit(spec)
    hits = [ex for ex in store.iter_examples(ref) if ex["example_id"].startswith(example_id)]
    if len(hits) != 1:
        typer.echo(f"{'no' if not hits else 'ambiguous'} example matching {example_id!r}", err=True)
        raise typer.Exit(code=1)
    ex = hits[0]
    typer.echo(json.dumps({k: v for k, v in ex.items() if k != "source_event_ids"}, indent=2, ensure_ascii=False, sort_keys=True))
    corpus = load_corpus(home)
    typer.echo("source events:")
    for sid in ex["source_event_ids"]:
        e = corpus.events.get(sid)
        typer.echo(f"  {sid}  " + (f"{e.event_type.value}  session {e.session_id}  device {e.device_id[:8]}  seq {e.seq}" if e else "(not present locally)"))


@datasets_app.command("verify")
def datasets_verify(
    spec: str = typer.Argument(...),
    record_taint: bool = typer.Option(False, "--record-taint", help="Write a taint marker if later invalidations reach this dataset"),
) -> None:
    """Is the dataset intact, and is everything in it still allowed (deletions since the build)?"""
    ref = _ref_or_exit(spec)
    rep = audit_mod.verify(napmem_home(), ref, record_taint=record_taint)
    typer.echo(f"{rep.dataset}: checked {rep.checked} example(s)")
    for p in rep.problems:
        typer.echo(f"  PROBLEM: {p}", err=True)
    for eid, why in rep.tainted_examples.items():
        typer.echo(f"  TAINTED: {eid[:12]}  {', '.join(why)}", err=True)
    for n in rep.notes[:10]:
        typer.echo(f"  note: {n}")
    if rep.ok:
        typer.echo("OK: intact and still allowed")
    else:
        if rep.tainted_examples:
            typer.echo("a deletion/invalidation recorded after the build reaches this dataset: withdraw or rebuild it", err=True)
        raise typer.Exit(code=1)


@datasets_app.command("audit")
def datasets_audit(spec: str = typer.Argument(...)) -> None:
    """Independently prove no ineligible, excluded, secret-bearing, invalidated or evaluation data is in the training set."""
    ref = _ref_or_exit(spec)
    rep = audit_mod.audit(napmem_home(), ref)
    typer.echo(f"{rep.dataset}: audited {rep.checked} example(s) against the raw events")
    for p in rep.problems:
        typer.echo(f"  VIOLATION: {p}", err=True)
    if rep.problems:
        raise typer.Exit(code=1)
    typer.echo("PASS: every example is eligible, secret-free, provider-allowed and on the right side of the split; no train/eval overlap")


@datasets_app.command("ledger")
def datasets_ledger() -> None:
    """The permanent split ledger: how many groups are held out, and its hash-chain tip."""
    try:
        ledger = SplitLedger(napmem_home())
    except LedgerCorruptError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1)
    typer.echo(f"groups: {len(ledger)}  (train {len(ledger.groups('train'))}, holdout {len(ledger.groups('holdout'))})")
    typer.echo(f"chain tip: {ledger.tip}")
