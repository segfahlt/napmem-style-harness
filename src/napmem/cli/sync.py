"""``napmem sync ...``: remotes, the upload policy, push, pull, status."""

from __future__ import annotations

import json
from typing import Optional

import typer

from napmem.config import events_root, napmem_home, sync_state_file
from napmem.events.envelope import DataClassification
from napmem.imports import _local_device_id
from napmem.store.segment_store import recover_orphaned_segments
from napmem.sync import engine
from napmem.sync.policy import PolicyError, PolicyGate, SyncPolicy, load_policy, save_policy
from napmem.sync.remotes import RemoteConfigError, load_remotes, open_store, save_remotes, validate_remote
from napmem.osutil import read_text_shared

sync_app = typer.Typer(add_completion=False, no_args_is_help=True, help="Sync captured memory through an object store.")
remote_app = typer.Typer(add_completion=False, no_args_is_help=True, help="Configure named remotes (no credentials are stored).")
policy_app = typer.Typer(add_completion=False, no_args_is_help=True, help="What is allowed to leave this machine (blocks everything by default).")
sync_app.add_typer(remote_app, name="remote")
sync_app.add_typer(policy_app, name="policy")


def _fail(message: str) -> "typer.Exit":
    typer.echo(message, err=True)
    return typer.Exit(code=1)


def _pick_remote(name: Optional[str]) -> tuple[str, dict]:
    try:
        remotes = load_remotes(napmem_home())
    except RemoteConfigError as exc:
        raise _fail(str(exc))
    if name is None:
        if len(remotes) == 1:
            name = next(iter(remotes))
        else:
            raise _fail("pass --remote NAME (configured: " + (", ".join(sorted(remotes)) or "none -- run `napmem sync remote add`") + ")")
    if name not in remotes:
        raise _fail(f"unknown remote {name!r}")
    return name, remotes[name]


# ── remote ──────────────────────────────────────────────────────────────────


@remote_app.command("add")
def remote_add(
    name: str,
    local_path: Optional[str] = typer.Option(None, "--local-path", help="Use a directory as the remote"),
    bucket: Optional[str] = typer.Option(None, "--bucket", help="S3/R2 bucket"),
    prefix: Optional[str] = typer.Option(None, "--prefix", help="Key prefix inside the bucket"),
    endpoint_url: Optional[str] = typer.Option(None, "--endpoint-url", help="S3-compatible endpoint (R2: https://<account>.r2.cloudflarestorage.com)"),
    region: Optional[str] = typer.Option(None, "--region", help='R2 uses "auto"'),
) -> None:
    """Add or replace a remote. Credentials come from the AWS environment/credential chain."""
    if (local_path is None) == (bucket is None):
        raise _fail("give exactly one of --local-path or --bucket")
    cfg = {"type": "local", "path": local_path} if local_path else {
        "type": "s3", "bucket": bucket, "prefix": prefix, "endpoint_url": endpoint_url, "region": region,
    }
    try:
        remotes = load_remotes(napmem_home())
        remotes[name] = validate_remote(name, cfg)
        save_remotes(remotes, napmem_home())
    except RemoteConfigError as exc:
        raise _fail(str(exc))
    typer.echo(f"remote {name!r} saved")


@remote_app.command("list")
def remote_list() -> None:
    try:
        remotes = load_remotes(napmem_home())
    except RemoteConfigError as exc:
        raise _fail(str(exc))
    if not remotes:
        typer.echo("no remotes configured")
    for name, cfg in sorted(remotes.items()):
        detail = cfg["path"] if cfg["type"] == "local" else f"s3://{cfg['bucket']}/{cfg.get('prefix', '')}" + (f" @ {cfg['endpoint_url']}" if cfg.get("endpoint_url") else "")
        typer.echo(f"{name}  [{cfg['type']}]  {detail}")


@remote_app.command("remove")
def remote_remove(name: str) -> None:
    try:
        remotes = load_remotes(napmem_home())
    except RemoteConfigError as exc:
        raise _fail(str(exc))
    if name not in remotes:
        raise _fail(f"unknown remote {name!r}")
    del remotes[name]
    save_remotes(remotes, napmem_home())
    typer.echo(f"remote {name!r} removed (already-uploaded objects are not deleted)")


# ── policy ──────────────────────────────────────────────────────────────────


def _policy() -> SyncPolicy:
    try:
        return load_policy(napmem_home())
    except PolicyError as exc:
        raise _fail(str(exc))


def _describe(policy: SyncPolicy) -> str:
    allowed = ", ".join(sorted(c.value for c in policy.allow_classifications)) or "nothing"
    return f"allowed to sync: {allowed}; binary artifacts: {'allowed' if policy.allow_binary_artifacts else 'blocked'}"


@policy_app.command("show")
def policy_show() -> None:
    typer.echo(_describe(_policy()))
    typer.echo("never allowed: sensitive, excluded. Segments with content matching the secret scrubber are always blocked.")


@policy_app.command("allow-unclassified")
def policy_allow_unclassified() -> None:
    """Let events with the default 'unclassified' label sync (after the secret re-scan)."""
    current = _policy()
    save_policy(SyncPolicy(current.allow_classifications | {DataClassification.UNCLASSIFIED}, current.allow_binary_artifacts), napmem_home())
    typer.echo("unclassified events may now sync (sensitive/excluded never do)")


@policy_app.command("deny-unclassified")
def policy_deny_unclassified() -> None:
    current = _policy()
    save_policy(SyncPolicy(current.allow_classifications - {DataClassification.UNCLASSIFIED}, current.allow_binary_artifacts), napmem_home())
    typer.echo("unclassified events are blocked from syncing again")


@policy_app.command("allow-binary")
def policy_allow_binary() -> None:
    """Allow binary artifacts, which cannot be scanned for secrets."""
    current = _policy()
    save_policy(SyncPolicy(current.allow_classifications, True), napmem_home())
    typer.echo("binary artifacts may now sync unscanned")


@policy_app.command("deny-binary")
def policy_deny_binary() -> None:
    current = _policy()
    save_policy(SyncPolicy(current.allow_classifications, False), napmem_home())
    typer.echo("binary artifacts are blocked from syncing")


# ── push / pull / status ────────────────────────────────────────────────────


@sync_app.command("push")
def push_cmd(
    remote: Optional[str] = typer.Option(None, "--remote"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Run every check and the policy gate; upload nothing"),
) -> None:
    """Upload this device's closed segments (and artifacts) the policy allows."""
    home = napmem_home()
    name, cfg = _pick_remote(remote)
    policy = _policy()
    device_id = _local_device_id(home)
    if device_id is not None:
        # A quiet device's last segment stays .part until something finalizes it;
        # this skips any segment a live recorder still owns.
        from napmem.locking import device_lock

        with device_lock(events_root(home) / device_id):
            recover_orphaned_segments(events_root(home), device_id)
    try:
        store = open_store(cfg)
        report = engine.push(home, store, PolicyGate(policy, home=home), remote=name, dry_run=dry_run)
    except (RuntimeError, ValueError) as exc:
        raise _fail(str(exc))

    verb = "would upload" if dry_run else "uploaded"
    typer.echo(f"{verb} {len(report.segments_would_upload if dry_run else report.segments_uploaded)} segment(s); "
               f"{report.segments_already_remote.__len__()} already remote; {len(report.segments_blocked)} blocked; "
               f"{report.artifacts_uploaded} artifact(s) uploaded")
    for key, reason in report.segments_blocked:
        typer.echo(f"  blocked {key}: {reason}")
    if report.segments_active_skipped:
        typer.echo(f"  {report.segments_active_skipped} active segment(s) in use by a live recorder were left alone")
    for err in report.errors:
        typer.echo(f"  error: {err}", err=True)
    if report.errors:
        raise typer.Exit(code=1)


@sync_app.command("pull")
def pull_cmd(remote: Optional[str] = typer.Option(None, "--remote")) -> None:
    """Fetch other devices' segments and artifacts into this home (verified, deduplicated)."""
    home = napmem_home()
    name, cfg = _pick_remote(remote)
    try:
        report = engine.pull(home, open_store(cfg), remote=name)
    except (RuntimeError, ValueError) as exc:
        raise _fail(str(exc))
    typer.echo(f"pulled {len(report.segments_pulled)} segment(s): {report.events_imported} new event(s), "
               f"{report.events_duplicate} duplicate(s), {report.artifacts_downloaded} artifact(s); "
               f"{report.segments_already_ingested} already ingested")
    if report.artifacts_unavailable:
        typer.echo(f"  {report.artifacts_unavailable} artifact(s) were not on the remote (withheld at the source)")
    for key in report.keys_ignored:
        typer.echo(f"  ignored unrecognised key: {key}")
    for key, reason in report.segments_rejected:
        typer.echo(f"  rejected {key}: {reason}", err=True)
    for err in report.errors:
        typer.echo(f"  error: {err}", err=True)
    if not report.ok:
        raise typer.Exit(code=1)


@sync_app.command("status")
def status_cmd(remote: Optional[str] = typer.Option(None, "--remote")) -> None:
    """Local view only (no network): policy and how many segments are pushed."""
    home = napmem_home()
    name, _cfg = _pick_remote(remote)
    typer.echo(_describe(_policy()))
    device_id = _local_device_id(home)
    if device_id is None:
        typer.echo("no local capture yet")
        return
    device_dir = events_root(home) / device_id
    closed = sorted(device_dir.glob("*/*/*/*.jsonl.zst")) if device_dir.is_dir() else []
    active = list(device_dir.glob("*/*/*/*.jsonl.part")) if device_dir.is_dir() else []
    try:
        state = json.loads(read_text_shared(sync_state_file(name, home)))
    except (OSError, ValueError):
        state = {}
    pushed = state.get("pushed", {})
    done = sum(1 for p in closed if engine.EVENTS_PREFIX + p.relative_to(events_root(home)).as_posix() in pushed)
    typer.echo(f"remote {name!r}: {done}/{len(closed)} closed segment(s) pushed; {len(active)} active; "
               f"{len(state.get('pulled', {}))} remote segment(s) ingested")
