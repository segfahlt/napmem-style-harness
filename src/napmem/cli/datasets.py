"""``napmem data ...`` (governance annotations) and ``napmem datasets ...`` (compiler)."""

from __future__ import annotations

import json
from typing import Optional

import typer

from napmem import annotations
from napmem.config import napmem_home
from napmem.datasets.policy import DatasetPolicy, PolicyError, load_policy, save_policy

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
