"""``napmem`` CLI (Typer-based).

Decided scope for Phase 1 (see the plan): ``sessions list/show`` and
``export`` do a direct scan of ``.part``/``.zst`` segment files -- no local
index database -- since personal-scale capture volume doesn't need one yet;
revisit only if that proves slow. ``demo-openhands`` stays a thin
verification-only demo of the capture plumbing, not the daily-driver
wrapper (that is deliberately later, separate work).
"""

from __future__ import annotations

import base64
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

# Never referenced directly -- importing readline is itself what makes the
# stdlib input() (used by `chat`'s interactive loop) get real line editing:
# backspace-erase, arrow keys, history. Without it, input() falls back to a
# much more primitive mode where backspace can visibly fail to erase the
# character under the cursor. Not available on Windows without pyreadline3,
# hence the guard.
try:
    import readline  # noqa: F401
except ImportError:
    pass

import typer

from napmem.annotations import AnnotationKind, annotate
from napmem.artifacts.store import ArtifactStore
from napmem.cli import profiles as profiles_mod
from napmem.cli.profiles import ProfileNotFoundError, ProfileResolutionError
from napmem.config import artifacts_root, events_root, napmem_home, seq_root
from napmem.derived.assembler import assemble_episode_from_session, assemble_new_events
from napmem import mcp as mcp_mod
from napmem.derived.extract import (
    ExtractionParseError,
    SensitiveEpisodeError,
    run_extraction,
)
from napmem.derived.query import derived_by_id, latest_episode, members_of_episode
from napmem.derived.record import DerivedKind
from napmem.derived.recorder import record_node, record_relationship
from napmem.derived.store import recover_orphaned_derived_segments
from napmem.device import get_or_create_device_identity
from napmem.query import (
    iter_all_events as _iter_all_events,
    iter_segment_files as _iter_segment_files,
)
from napmem.sequence import sequence_for_device
from napmem.session_registry import (
    get_session as get_resumable_session,
    latest_active_session,
    list_sessions as list_resumable_sessions,
    list_workspaces as list_known_workspaces,
    mark_archived as mark_session_archived,
    record_session as record_resumable_session,
)
from napmem.store.segment_store import recover_orphaned_segments

from napmem.cli import chat_input, chat_signals_cmd, onboarding  # noqa: E402
from napmem.cli.datasets import data_app, datasets_app  # noqa: E402
from napmem.cli.memory import memory_app  # noqa: E402
from napmem.cli.models import models_app, train_app  # noqa: E402
from napmem.cli.sync import sync_app  # noqa: E402

app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.callback()
def _startup() -> None:
    """napmem: local-first capture and shared memory for coding agents."""
    from napmem.osutil import configure_stdio

    configure_stdio()

sessions_app = typer.Typer(add_completion=False, no_args_is_help=True)
workspaces_app = typer.Typer(add_completion=False, no_args_is_help=True)
episodes_app = typer.Typer(add_completion=False, no_args_is_help=True)
nodes_app = typer.Typer(add_completion=False, no_args_is_help=True)
profile_app = typer.Typer(add_completion=False, no_args_is_help=True)
mcp_app = typer.Typer(add_completion=False, no_args_is_help=True)
eval_app = typer.Typer(add_completion=False, no_args_is_help=True)
label_app = typer.Typer(add_completion=False, no_args_is_help=True)
app.add_typer(sessions_app, name="sessions")
app.add_typer(workspaces_app, name="workspaces")
app.add_typer(episodes_app, name="episodes")
app.add_typer(nodes_app, name="nodes")
app.add_typer(profile_app, name="profile")
app.add_typer(mcp_app, name="mcp")
app.add_typer(eval_app, name="eval")
app.add_typer(label_app, name="labels")
app.add_typer(sync_app, name="sync")
app.add_typer(memory_app, name="memory")
app.add_typer(data_app, name="data")
app.add_typer(datasets_app, name="datasets")
app.add_typer(train_app, name="train")
app.add_typer(models_app, name="models")


# --------------------------------------------------------------------------
# live "Thinking... (Ns)" indicator for blocking calls (agent turns,
# extraction) -- chat and episodes-extract only; nothing here is on the
# fail-open raw-capture path.
# --------------------------------------------------------------------------


@contextmanager
def _thinking_indicator(label: str) -> Iterator[None]:
    """Show a live spinner + elapsed-second counter for the duration of the
    ``with`` block. Silently does nothing if ``rich`` isn't importable
    (should always be present -- it's a transitive dependency of
    ``openhands-sdk`` -- but this must never be what breaks a chat session).
    """
    try:
        from rich.console import Console
    except ImportError:
        yield
        return

    console = Console()
    stop = threading.Event()
    start = time.monotonic()

    def _tick(status: Any) -> None:
        while not stop.wait(0.25):
            status.update(f"{label}... ({time.monotonic() - start:.0f}s)")

    with console.status(f"{label}...") as status:
        ticker = threading.Thread(target=_tick, args=(status,), daemon=True)
        ticker.start()
        try:
            yield
        finally:
            stop.set()
            ticker.join(timeout=1)


@contextmanager
def _startup_notice(label: str) -> Iterator[None]:
    """Show an immediate, self-erasing "loading" line while slow startup runs.

    ``napmem chat`` spent several silent seconds importing the OpenHands SDK and
    resolving the profile before printing anything, which read as a hang. This
    prints a spinner + label to *stderr* the instant the command starts (only in
    an interactive terminal, so scripts/pipes stay clean) and erases the line when
    the block ends -- the resume prompt / banner then appears exactly as before,
    with no leftover clutter. Silently does nothing if rich isn't importable.
    """
    from napmem.cli.onboarding import interactive

    if not interactive():
        yield
        return
    try:
        from rich.console import Console
    except ImportError:
        yield
        return

    console = Console(stderr=True)
    stop = threading.Event()

    def _tick(status: Any) -> None:
        frames = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
        i = 0
        while not stop.wait(0.1):
            status.update(f"[dim]{frames[i % len(frames)]} {label}…[/dim]")
            i += 1

    with console.status(f"[dim]{label}…[/dim]", spinner="dots") as status:
        ticker = threading.Thread(target=_tick, args=(status,), daemon=True)
        ticker.start()
        try:
            yield
        finally:
            stop.set()
            ticker.join(timeout=1)


# --------------------------------------------------------------------------
# Direct-scan helpers: thin re-exports of napmem.query (kept here too since
# existing tests import them from this module -- see module docstring).
# --------------------------------------------------------------------------


def _parse_since(value: str) -> datetime:
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


# --------------------------------------------------------------------------
# sessions list / show
# --------------------------------------------------------------------------


@sessions_app.command("list")
def sessions_list(
    device: Optional[str] = typer.Option(None, "--device", help="Only this device_id"),
    since: Optional[str] = typer.Option(None, "--since", help="ISO 8601 timestamp"),
    limit: Optional[int] = typer.Option(None, "--limit", help="Show at most N most-recent sessions"),
) -> None:
    home = napmem_home()
    since_dt = _parse_since(since) if since else None

    sessions: dict[str, dict] = {}
    for env in _iter_all_events(home, device=device, since=since_dt):
        info = sessions.setdefault(
            env.session_id,
            {
                "first_seen": env.observed_at,
                "source_harness": env.source_harness,
                "device_id": env.device_id,
                "count": 0,
            },
        )
        info["count"] += 1
        if env.observed_at < info["first_seen"]:
            info["first_seen"] = env.observed_at

    rows = sorted(sessions.items(), key=lambda kv: kv[1]["first_seen"])
    if limit is not None:
        rows = rows[-limit:]

    if not rows:
        typer.echo("no sessions found")
        return

    registry = {r["session_id"]: r for r in list_resumable_sessions(home)}

    for session_id, info in rows:
        entry = registry.get(session_id)
        if entry is None:
            marker = ""
        elif entry["archived"]:
            marker = "  [archived]"
        else:
            marker = "  [resume]"
        typer.echo(
            f"{session_id}  {info['first_seen'].isoformat()}  "
            f"source_harness={info['source_harness']}  device={info['device_id']}  "
            f"events={info['count']}{marker}"
        )
    active = registry and any(not e["archived"] for e in registry.values())
    if active:
        typer.echo(
            "note: `napmem chat` auto-offers the [resume] session for your workspace; "
            "`napmem chat --resume <session_id>` reopens any session by id; "
            "`napmem sessions archive <session_id>` parks one so it's skipped"
        )


@sessions_app.command("show")
def sessions_show(session_id: str) -> None:
    home = napmem_home()
    events = [e for e in _iter_all_events(home) if e.session_id == session_id]
    events.sort(key=lambda e: e.seq)

    if not events:
        typer.echo(f"no events found for session {session_id}", err=True)
        raise typer.Exit(code=1)

    for e in events:
        typer.echo(
            f"[seq={e.seq:>6}] {e.observed_at.isoformat()}  "
            f"{e.event_type.value:<26} id={e.event_id}  parent={e.parent_event_id}"
        )
        if e.payload:
            typer.echo(f"              payload={e.payload}")
        if e.artifact_ref:
            typer.echo(
                f"              artifact={e.artifact_ref.sha256[:12]}... "
                f"({e.artifact_ref.size}B, {e.artifact_ref.content_type})"
            )


@sessions_app.command("archive")
def sessions_archive(
    session_id: str,
    unarchive: bool = typer.Option(False, "--unarchive", help="Undo; make the session resumable again"),
) -> None:
    """Park a session so auto-resume stops offering it.

    Pure metadata -- the raw events, OpenHands persistence, and any assembled
    episode all stay on disk. An archived session no longer shows up as the
    auto-resume candidate for its workspace (``napmem chat`` starts fresh there
    instead), but it can still be reopened explicitly with
    ``napmem chat --resume <session_id>``. Re-run with ``--unarchive`` to
    restore it as a resume candidate.
    """
    if unarchive:
        # Unarchive is just re-recording the current metadata without the flag.
        entry = get_resumable_session(session_id, home=napmem_home())
        if entry is None:
            typer.echo(f"no resumable session '{session_id}'", err=True)
            raise typer.Exit(code=1)
        record_resumable_session(
            session_id,
            openhands_conversation_id=entry.openhands_conversation_id,
            workspace=entry.workspace,
            persistence_dir=entry.persistence_dir,
            home=napmem_home(),
        )
        typer.echo(f"session {session_id} marked resumable")
        return

    if not mark_session_archived(session_id, home=napmem_home()):
        typer.echo(f"no resumable session '{session_id}' to archive", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"session {session_id} archived (auto-resume will skip it)")


# --------------------------------------------------------------------------
# workspaces list
# --------------------------------------------------------------------------


@workspaces_app.command("list")
def workspaces_list() -> None:
    """List every workspace a ``napmem chat`` session has run in.

    Derived from the resume registry: each chat session records the workspace
    it opened (``napmem chat --workspace <dir>``, or the default ``~/napmem``),
    so this aggregates them into one line per unique directory with how many
    sessions used it and when it was last used.
    """
    rows = list_known_workspaces()
    if not rows:
        typer.echo("no workspaces yet -- start a chat (`napmem chat`) to create one")
        return
    for row in rows:
        typer.echo(
            f"{row['workspace']}  sessions={row['session_count']}  "
            f"last={row['last_used'] or 'n/a'}"
        )


# --------------------------------------------------------------------------
# episodes assemble / show
# --------------------------------------------------------------------------


@episodes_app.command("assemble")
def episodes_assemble(session_id: str) -> None:
    """Assemble every raw event in ``session_id`` into one episode (the
    default heuristic -- see ``napmem.derived.assembler``)."""
    home = napmem_home()
    try:
        record = assemble_episode_from_session(home, session_id)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1)
    typer.echo(
        f"assembled episode {record.derived_id} from {len(record.source_event_ids)} event(s)"
    )


@episodes_app.command("show")
def episodes_show(
    episode_id: Optional[str] = typer.Argument(
        None, help="Defaults to the most recently assembled episode on this device"
    ),
) -> None:
    home = napmem_home()
    if episode_id is None:
        episode = latest_episode(home)
        if episode is None:
            typer.echo("no episodes found -- run `napmem episodes assemble <session_id>` first", err=True)
            raise typer.Exit(code=1)
    else:
        episode = derived_by_id(home, episode_id)
        if episode is None or episode.derived_type != DerivedKind.EPISODE:
            typer.echo(f"no episode found for {episode_id}", err=True)
            raise typer.Exit(code=1)

    typer.echo(
        f"episode {episode.derived_id}  produced_at={episode.produced_at.isoformat()}  "
        f"sessions={episode.content.get('session_ids')}  "
        f"members={len(episode.source_event_ids)} raw event(s)"
    )

    members = sorted(members_of_episode(home, episode.derived_id), key=lambda r: r.produced_at)
    for rec in members:
        if rec.derived_type == DerivedKind.NODE:
            detail = {k: v for k, v in rec.content.items() if k != "node_type"}
            typer.echo(f"  [node] {rec.derived_id}  type={rec.content.get('node_type')}  {detail}")
        elif rec.derived_type == DerivedKind.RELATIONSHIP:
            c = rec.content
            reason = f"  reason={c.get('reason')}" if c.get("reason") else ""
            typer.echo(
                f"  [rel]  {rec.derived_id}  {c.get('from_id')} "
                f"--{c.get('relationship_type')}--> {c.get('to_id')}{reason}"
            )


@episodes_app.command("extract")
def episodes_extract(
    episode_id: Optional[str] = typer.Argument(
        None, help="Defaults to the most recently assembled episode on this device"
    ),
    profile_name: Optional[str] = typer.Option(None, "--profile-name"),
    model: Optional[str] = typer.Option(None, "--model", help='e.g. "deepseek/deepseek-chat"'),
    provider: Optional[str] = typer.Option(None, "--provider"),
    api_key: Optional[str] = typer.Option(
        None, "--api-key", help="Defaults to ${PROVIDER}_API_KEY from the environment"
    ),
    ollama_base_url: Optional[str] = typer.Option(None, "--ollama-base-url"),
    allow_sensitive: bool = typer.Option(
        False, "--allow-sensitive", help="Send a sensitive/excluded episode's content anyway"
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Print the proposed nodes/relationships without writing them"
    ),
) -> None:
    """Propose nodes/relationships for an assembled episode via one LLM call.

    Written records carry derivation_method="model" -- review, correct, or
    supersede them exactly like any other derived data (``napmem relate ...
    --type corrects``, etc.). Model/provider resolve via --profile-name ->
    --model -> the persisted default profile (``napmem profile use``).
    Requires ``napmem[openhands]``.
    """
    home = napmem_home()
    if episode_id is None:
        episode = latest_episode(home)
        if episode is None:
            typer.echo("no episodes found -- run `napmem episodes assemble <session_id>` first", err=True)
            raise typer.Exit(code=1)
        episode_id = episode.derived_id

    try:
        resolved = profiles_mod.resolve_llm(
            home,
            profile_name=profile_name,
            model=model,
            provider=provider,
            api_key=api_key,
            ollama_base_url=ollama_base_url,
        )
        with _thinking_indicator("Extracting"):
            proposal, result = run_extraction(
                home,
                episode_id,
                model=resolved.model,
                provider=resolved.provider,
                api_key=resolved.api_key,
                ollama_base_url=resolved.ollama_base_url,
                allow_sensitive=allow_sensitive,
                dry_run=dry_run,
            )
    except (
        ValueError,
        SensitiveEpisodeError,
        ExtractionParseError,
        RuntimeError,
        ProfileResolutionError,
        ProfileNotFoundError,
    ) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1)

    if dry_run:
        typer.echo(f"proposed {len(proposal.nodes)} node(s), {len(proposal.relationships)} relationship(s):")
        for node in proposal.nodes:
            typer.echo(f"  [node] {node.local_id}  type={node.node_type}  text={node.text!r}")
        for rel in proposal.relationships:
            reason = f"  reason={rel.reason}" if rel.reason else ""
            typer.echo(f"  [rel]  {rel.from_ref} --{rel.relationship_type}--> {rel.to_ref}{reason}")
        typer.echo("(dry run -- nothing was written)")
    else:
        message = f"wrote {len(result.written)} derived record(s) for episode {episode_id}"
        skipped = len(result.skipped_relationships)
        if skipped:
            message += f" (skipped {skipped} relationship(s) with unresolvable endpoints)"
        typer.echo(message)
        if result.skipped_nodes:
            typer.echo(
                f"skipped {len(result.skipped_nodes)} node(s): cited no valid source event "
                "from this episode, or reused a local_id",
                err=True,
            )
        if result.invalid_source_event_ids:
            typer.echo(
                f"dropped {len(result.invalid_source_event_ids)} source event id(s) the model cited "
                "that are not in this episode",
                err=True,
            )

# --------------------------------------------------------------------------
# label: post-hoc labelling of episodes / records, incl. JSONL interchange
# --------------------------------------------------------------------------


@label_app.command("export")
def label_export(
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Write JSONL here (default: stdout)"),
    kind: Optional[str] = typer.Option(None, "--type", help="episode | node | relationship"),
    pending: bool = typer.Option(False, "--pending", help="Only targets not yet labelled"),
) -> None:
    """Export captured episodes/nodes/relationships as JSONL for external labelling."""
    from napmem.derived import labels as labels_mod

    rows = labels_mod.export_targets(napmem_home(), kind=kind, pending_only=pending)
    payload = "".join(json.dumps(r, default=str) + "\n" for r in rows)
    if out is None:
        typer.echo(payload, nl=False)
    else:
        out.write_text(payload, encoding="utf-8")
        typer.echo(f"exported {len(rows)} target(s) to {out}")


@label_app.command("import")
def label_import(
    files: list[Path] = typer.Argument(..., help="JSONL label file(s)"),
) -> None:
    """Import labels from JSONL (applies through the same path as the TUI)."""
    from napmem.derived import labels as labels_mod

    try:
        result = labels_mod.import_labels(files, napmem_home())
    except OSError as exc:
        typer.echo(f"could not read label file: {exc}", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"applied {result['applied']}, skipped {result['skipped']} (already applied), "
               f"{result['errors']} line(s) could not be applied")
    if result["errors"]:
        raise typer.Exit(code=1)


@label_app.command("episode")
def label_episode_cmd(
    episode_id: str = typer.Argument(...),
    good: bool = typer.Option(False, "--good"),
    bad: bool = typer.Option(False, "--bad"),
    rate: Optional[int] = typer.Option(None, "--rate", help="1-5"),
    note: Optional[str] = typer.Option(None, "--note"),
) -> None:
    """Verdict for one episode (good/bad/rate + note)."""
    from napmem.derived import labels as labels_mod

    verdict = "good" if good else "bad" if bad else "confirm"
    try:
        labels_mod.label_episode(napmem_home(), episode_id, verdict, note=note, rating=rate)
    except labels_mod.LabelError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1)
    typer.echo(f"labelled episode {episode_id} ({verdict}" + (f", {rate}/5" if rate else "") + ")")


@label_app.command("serve")
def label_serve(
    port: int = typer.Option(8765, "--port", "-p", help="Port to serve on (localhost only)"),
    no_browser: bool = typer.Option(False, "--no-browser", help="Don't open a browser"),
) -> None:
    """Serve a local web page for labelling episodes/records in bulk."""
    from napmem.web.label_server import serve

    serve(napmem_home(), port=port, open_browser=not no_browser)


@label_app.command("record")
def label_record_cmd(
    derived_id: str = typer.Argument(...),
    confirm: bool = typer.Option(False, "--confirm"),
    reject: bool = typer.Option(False, "--reject", help="wrong"),
    retire: bool = typer.Option(False, "--retire", help="outdated"),
    correct: Optional[str] = typer.Option(None, "--correct", help="replacement text"),
    note: Optional[str] = typer.Option(None, "--note"),
) -> None:
    """Verdict for one node/relationship (confirm/reject/retire/correct)."""
    from napmem.derived import labels as labels_mod

    verdict = "correct" if correct else "reject" if reject else "retire" if retire else "confirm"
    try:
        new_id = labels_mod.label_record(napmem_home(), derived_id, verdict,
                                         corrected_text=correct, reason=note)
    except labels_mod.LabelError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1)
    if new_id:
        typer.echo(f"corrected {derived_id} -> {new_id}")
    else:
        typer.echo(f"labelled {derived_id} ({verdict})")



# --------------------------------------------------------------------------
# nodes add / relate
# --------------------------------------------------------------------------


@nodes_app.command("add")
def nodes_add(
    episode_id: str = typer.Option(..., "--episode"),
    node_type: str = typer.Option(
        ..., "--type", help='Open vocabulary, e.g. "objective"/"constraint"/"decision"/"outcome"'
    ),
    content: str = typer.Option(..., "--content", help="Free-text content for this node"),
    source_event: list[str] = typer.Option(
        [], "--source-event", help="Raw event_id this node is grounded in (repeatable)"
    ),
) -> None:
    home = napmem_home()
    record = record_node(
        home,
        episode_id=episode_id,
        node_type=node_type,
        content={"text": content},
        source_event_ids=source_event,
    )
    typer.echo(f"recorded node {record.derived_id} (type={node_type}) under episode {episode_id}")


@app.command("relate")
def relate(
    from_id: str = typer.Argument(...),
    to_id: str = typer.Argument(...),
    relationship_type: str = typer.Option(
        ..., "--type", help='Open vocabulary, e.g. "constrained_by"/"corrects"/"preferred_over"'
    ),
    from_kind: str = typer.Option("derived", "--from-kind", help="'derived' or 'event'"),
    to_kind: str = typer.Option("derived", "--to-kind", help="'derived' or 'event'"),
    episode_id: Optional[str] = typer.Option(None, "--episode"),
    reason: Optional[str] = typer.Option(None, "--reason"),
) -> None:
    home = napmem_home()
    if from_kind not in ("derived", "event") or to_kind not in ("derived", "event"):
        typer.echo("--from-kind/--to-kind must be 'derived' or 'event'", err=True)
        raise typer.Exit(code=1)
    record = record_relationship(
        home,
        from_id=from_id,
        from_kind=from_kind,  # type: ignore[arg-type]
        to_id=to_id,
        to_kind=to_kind,  # type: ignore[arg-type]
        relationship_type=relationship_type,
        episode_id=episode_id,
        reason=reason,
    )
    typer.echo(
        f"recorded relationship {record.derived_id}: {from_id} --{relationship_type}--> {to_id}"
    )


# --------------------------------------------------------------------------
# export
# --------------------------------------------------------------------------


@app.command()
def export(
    session_id: str,
    out: Path = typer.Option(..., "--out", help="Output JSONL file path"),
    include_artifacts: bool = typer.Option(
        False, "--include-artifacts", help="Inline referenced artifact content"
    ),
) -> None:
    home = napmem_home()
    events = [e for e in _iter_all_events(home) if e.session_id == session_id]
    events.sort(key=lambda e: e.seq)

    if not events:
        typer.echo(f"no events found for session {session_id}", err=True)
        raise typer.Exit(code=1)

    store = ArtifactStore(artifacts_root(home))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for e in events:
            record = e.model_dump(mode="json")
            if include_artifacts and e.artifact_ref is not None:
                try:
                    data = store.get(e.artifact_ref.sha256)
                    try:
                        record["artifact_content"] = data.decode("utf-8")
                    except UnicodeDecodeError:
                        record["artifact_content_base64"] = base64.b64encode(data).decode("ascii")
                except Exception:
                    record["artifact_content_error"] = "artifact unavailable locally"
            f.write(json.dumps(record, sort_keys=True) + "\n")

    typer.echo(f"exported {len(events)} events to {out}")


# --------------------------------------------------------------------------
# annotations: accept / reject / edit / correct / rate
# --------------------------------------------------------------------------


def _make_annotate_command(kind: AnnotationKind):
    def _cmd(
        event_id: str,
        note: Optional[str] = typer.Option(None, "--note"),
        content: Optional[Path] = typer.Option(None, "--content", help="File with edited/correction content"),
        score: Optional[int] = typer.Option(None, "--score"),
    ) -> None:
        edited_content = content.read_text(encoding="utf-8") if content is not None else None
        env = annotate(
            napmem_home(),
            event_id,
            kind,
            note=note,
            rating=score,
            edited_content=edited_content,
        )
        typer.echo(f"recorded {env.event_type.value} (event_id={env.event_id}) referencing {event_id}")

    _cmd.__name__ = f"annotate_{kind}"
    return _cmd


app.command("accept")(_make_annotate_command("accept"))
app.command("reject")(_make_annotate_command("reject"))
app.command("edit")(_make_annotate_command("edit"))
app.command("correct")(_make_annotate_command("correct"))
app.command("rate")(_make_annotate_command("rate"))


@app.command("label")
def label(
    event_id: str,
    expected: str = typer.Option(
        ...,
        "--expected",
        help="JSON object: the decision you would have made, e.g. "
        "'{\"needs_memory\": true, \"scope\": \"repository\"}'",
    ),
    note: Optional[str] = typer.Option(None, "--note"),
) -> None:
    """Record the ground-truth label for a decision.made event (evaluation signal)."""
    try:
        parsed = json.loads(expected)
    except json.JSONDecodeError as exc:
        typer.echo(f"--expected is not valid JSON: {exc.msg}", err=True)
        raise typer.Exit(code=2)
    if not isinstance(parsed, dict):
        typer.echo("--expected must be a JSON object", err=True)
        raise typer.Exit(code=2)
    env = annotate(napmem_home(), event_id, "label", note=note, expected_decision=parsed)
    typer.echo(f"recorded {env.event_type.value} (event_id={env.event_id}) referencing {event_id}")


# --------------------------------------------------------------------------
# eval: score recorded decisions against human labels
# --------------------------------------------------------------------------


@eval_app.command("decisions")
def eval_decisions(
    as_json: bool = typer.Option(False, "--json", help="Machine-readable output"),
    min_labeled: int = typer.Option(50, "--min-labeled", help="Labelled turns required before a verdict"),
    max_p95_ms: int = typer.Option(1000, "--max-p95-ms", help="p95 latency budget for promotion"),
) -> None:
    """Per-provider accuracy, false-negative rate, latency and a promotion verdict."""
    from napmem.evaluation import dump_json, evaluate_home, render_text

    report = evaluate_home(napmem_home(), min_labeled=min_labeled, max_p95_ms=max_p95_ms)
    if report.decision_turns == 0:
        typer.echo("no decision.made events found (import a capture bundle first)", err=True)
        raise typer.Exit(code=1)
    typer.echo(dump_json(report) if as_json else render_text(report))


# --------------------------------------------------------------------------
# import: events captured by another runtime (e.g. a Cloudflare Worker)
# --------------------------------------------------------------------------


@eval_app.command("memory")
def eval_memory(
    cases_file: Path = typer.Argument(..., help="JSONL of {query, expected_ids, kind?, note?} (see napmem.memory.eval)"),
    k: int = typer.Option(5, "--k", help="Rank cutoff"),
    min_recall: Optional[float] = typer.Option(None, "--min-recall", help="Exit 1 if recall@k is below this (0..1)"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Score memory search against labelled queries (hit@k, recall@k, MRR, misses). Read-only."""
    from napmem.memory.eval import CaseFileError, evaluate_search, lexical_search, load_cases

    home = napmem_home()
    try:
        cases = load_cases(cases_file)
    except (OSError, CaseFileError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1)
    report = evaluate_search(cases, lexical_search(home), k=k)
    if as_json:
        typer.echo(json.dumps(report.to_dict(), indent=2))
    else:
        typer.echo(f"{report.total} case(s), k={k}: hit@k {report.hit_rate:.0%}  recall@k {report.recall:.0%}  "
                   f"MRR {report.mrr:.3f}  p95 {report.p95_ms:.0f}ms")
        for miss in report.misses:
            typer.echo(f"  MISS {miss.case.query!r} ({miss.case.kind}) expected {', '.join(miss.case.expected_ids)}")
    if min_recall is not None and report.recall < min_recall:
        typer.echo(f"recall@{k} {report.recall:.2f} is below the required {min_recall:.2f}", err=True)
        raise typer.Exit(code=1)


@app.command("import")
def import_cmd(
    bundle: Path = typer.Argument(
        ..., exists=True, dir_okay=False, readable=True, help="JSONL bundle (same shape as `napmem export`)"
    ),
    allow_own_device: bool = typer.Option(
        False,
        "--allow-own-device",
        help="Accept events carrying THIS installation's device_id that are missing locally "
        "(e.g. restoring from a backup). Refused by default.",
    ),
) -> None:
    """Verify and import events captured elsewhere. All-or-nothing; idempotent."""
    from napmem.imports import ImportRejected, import_file

    try:
        result = import_file(napmem_home(), bundle, allow_own_device=allow_own_device)
    except ImportRejected as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1)
    typer.echo(
        f"imported {result.events_imported} event(s) "
        f"({result.events_duplicate} already present), "
        f"{result.artifacts_written} artifact(s) written, "
        f"{len(result.segments)} segment(s), devices: {', '.join(result.devices) or '-'}"
    )
    for warning in result.warnings:
        typer.echo(f"warning: {warning}", err=True)


# --------------------------------------------------------------------------
# profile save / list / use / delete
# --------------------------------------------------------------------------


@profile_app.command("save")
def profile_save(
    name: str,
    model: str = typer.Option(..., "--model", help='e.g. "deepseek/deepseek-chat"'),
    provider: Optional[str] = typer.Option(None, "--provider", help="Derived from --model if omitted"),
    api_key: Optional[str] = typer.Option(
        None, "--api-key", help="Defaults to ${PROVIDER}_API_KEY from the environment"
    ),
    ollama_base_url: Optional[str] = typer.Option(None, "--ollama-base-url"),
    system_prompt: Optional[str] = typer.Option(
        None, "--system-prompt", help="Inline full system-prompt override, remembered by this profile"
    ),
    system_prompt_file: Optional[Path] = typer.Option(
        None,
        "--system-prompt-file",
        help="Path to a system-prompt override, re-read fresh every time this profile is used",
    ),
) -> None:
    """Persist a named model/provider (and optionally system-prompt) profile
    (via openhands.sdk's LLMProfileStore) for --profile-name/--no-flags-needed
    use later."""
    home = napmem_home()
    try:
        resolved_provider = profiles_mod.save_profile(
            name,
            model=model,
            provider=provider,
            api_key=api_key,
            ollama_base_url=ollama_base_url,
            system_prompt=system_prompt,
            system_prompt_file=system_prompt_file,
            home=home,
        )
    except (RuntimeError, ValueError, OSError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1)
    typer.echo(f"saved profile '{name}': {model} (provider={resolved_provider})")


@profile_app.command("list")
def profile_list() -> None:
    home = napmem_home()
    try:
        rows = profiles_mod.list_profiles(home)
    except RuntimeError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1)
    if not rows:
        typer.echo("no saved profiles -- `napmem profile save <name> --model ...`")
        return
    for row in rows:
        marker = " (default)" if row["is_default"] else ""
        prompt_note = ""
        if row["system_prompt_source"] == "inline":
            prompt_note = "  [custom system prompt]"
        elif row["system_prompt_source"]:
            prompt_note = f"  [system prompt: {row['system_prompt_source']}]"
        typer.echo(f"{row['name']}  {row['model']}  provider={row['provider']}{marker}{prompt_note}")


@profile_app.command("use")
def profile_use(name: str) -> None:
    """Set the persisted default profile -- omit --model/--profile-name everywhere else."""
    home = napmem_home()
    try:
        profiles_mod.use_profile(name, home=home)
    except (ProfileNotFoundError, RuntimeError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1)
    typer.echo(f"default profile set to '{name}'")


@profile_app.command("delete")
def profile_delete(name: str) -> None:
    home = napmem_home()
    try:
        profiles_mod.delete_profile(name, home=home)
    except RuntimeError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1)
    typer.echo(f"deleted profile '{name}'")


# --------------------------------------------------------------------------
# mcp: register/remove MCP servers that every chat/demo-openhands agent loads
# --------------------------------------------------------------------------


def _env_dict(values: Optional[list[str]]) -> Optional[dict[str, str]]:
    """Parse ``--env KEY=VALUE`` repeats into a dict (later wins on dup key)."""
    if not values:
        return None
    env: dict[str, str] = {}
    for item in values:
        key, _, value = item.partition("=")
        if not key:
            raise ValueError(f"malformed --env value {item!r}: expected KEY=VALUE")
        env[key] = value
    return env


@mcp_app.command("add")
def mcp_add(
    name: str,
    command: Optional[str] = typer.Option(None, "--command", help="stdio server command"),
    url: Optional[str] = typer.Option(None, "--url", help="remote server URL (http/streamable-http/sse)"),
    transport: Optional[str] = typer.Option(
        None, "--transport", help='explicit transport: "stdio", "http", "streamable-http", "sse"'
    ),
    args: Optional[list[str]] = typer.Option(None, "--arg", help='repeatable --arg "..."' ),
    env: Optional[list[str]] = typer.Option(None, "--env", help="repeatable --env KEY=VALUE"),
    cwd: Optional[str] = typer.Option(None, "--cwd"),
    description: Optional[str] = typer.Option(None, "--description"),
    header: Optional[list[str]] = typer.Option(
        None, "--header", help="repeatable --header 'Name: value' (or 'Name=value')"
    ),
    disabled: bool = typer.Option(False, "--disabled", help="Register but don't connect this server"),
) -> None:
    """Register a named MCP server that every agent will load (overwrites on re-add).

    Either a stdio server (``--command`` + optional ``--arg``/``--env``/
    ``--cwd``) or a remote server (``--url`` + optional ``--transport``).
    Header/env values may carry credentials -- the config is stored at
    ``0600`` under ``NAPMEM_HOME/mcp.json``, like the profiles sidecar.
    """
    home = napmem_home()
    parsed_env = _env_dict(env)
    parsed_headers: Optional[dict[str, str]] = None
    if header:
        parsed_headers = {}
        for item in header:
            if ":" in item:
                k, _, v = item.partition(":")
                key, value = k.strip(), v.strip()
            else:
                key, _, value = item.partition("=")
            if not key:
                raise ValueError(f"malformed --header value {item!r}: expected 'Name: value'")
            parsed_headers[key] = value
    try:
        mcp_mod.add_server(
            name,
            command=command,
            args=args,
            env=parsed_env,
            cwd=cwd,
            url=url,
            transport=transport,
            description=description,
            headers=parsed_headers,
            enabled=not disabled,
            home=home,
        )
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1)
    typer.echo(f"registered MCP server '{name}' ({mcp_mod.get_server(name, home=home)['transport']})")


@mcp_app.command("list")
def mcp_list() -> None:
    home = napmem_home()
    rows = mcp_mod.list_servers(home)
    if not rows:
        typer.echo("no MCP servers registered -- `napmem mcp add <name> --command ...`")
        return
    for row in rows:
        tag = "(disabled)" if not row["enabled"] else ""
        typer.echo(f"{row['name']}  {row['label']}  {tag}".rstrip())


@mcp_app.command("remove")
def mcp_remove(name: str) -> None:
    home = napmem_home()
    if not mcp_mod.remove_server(name, home=home):
        typer.echo(f"no such MCP server: {name!r}", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"removed MCP server '{name}'")


# --------------------------------------------------------------------------
# shared OpenHands agent construction + model/profile resolution
# (demo-openhands + chat + episodes extract)
# --------------------------------------------------------------------------


def _resolve_or_exit(
    home: Path,
    profile_name: Optional[str],
    model: Optional[str],
    provider: Optional[str],
    api_key: Optional[str],
    ollama_base_url: Optional[str],
    system_prompt: Optional[str] = None,
    system_prompt_file: Optional[Path] = None,
) -> profiles_mod.ResolvedModel:
    """``profiles_mod.resolve_llm`` with a clean CLI exit instead of a raised
    exception -- shared by every command that needs a model (and optionally a
    system-prompt override) before it can do anything else. An explicit
    ``system_prompt``/``system_prompt_file`` here always wins over whatever
    the resolved profile has stored, same "explicit beats implicit"
    precedence as model/provider."""
    try:
        return profiles_mod.resolve_llm(
            home,
            profile_name=profile_name,
            model=model,
            provider=provider,
            api_key=api_key,
            ollama_base_url=ollama_base_url,
            system_prompt=system_prompt,
            system_prompt_file=system_prompt_file,
        )
    except (ProfileResolutionError, ProfileNotFoundError, ValueError, RuntimeError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1)


def _resolve_for_chat(
    home: Path,
    profile_name: Optional[str],
    model: Optional[str],
    provider: Optional[str],
    api_key: Optional[str],
    ollama_base_url: Optional[str],
    system_prompt: Optional[str],
    system_prompt_file: Optional[Path],
) -> profiles_mod.ResolvedModel:
    """Resolve the model for ``chat``; in a terminal, ASK for whatever is missing instead of failing.

    No model configured -> first-run setup (pick a provider, key, model from the provider's own list).
    A configured model without any API key -> ask for the key. Non-interactive runs keep the plain error.
    """
    args = (profile_name, model, provider, api_key, ollama_base_url, system_prompt, system_prompt_file)
    try:
        resolved = profiles_mod.resolve_llm(
            home, profile_name=profile_name, model=model, provider=provider, api_key=api_key,
            ollama_base_url=ollama_base_url, system_prompt=system_prompt, system_prompt_file=system_prompt_file,
        )
    except ProfileResolutionError as exc:
        if not onboarding.interactive():
            typer.echo(f"{exc} (run `napmem chat` in a terminal to be walked through setup)", err=True)
            raise typer.Exit(code=1)
        try:
            onboarding.run(home, onboarding.default_io())
        except onboarding.SetupCancelled:
            typer.echo("\nsetup cancelled; nothing was saved.", err=True)
            raise typer.Exit(code=1)
        except (ProfileNotFoundError, ValueError, RuntimeError) as exc2:
            typer.echo(f"setup failed: {exc2}", err=True)
            raise typer.Exit(code=1)
        resolved = _resolve_or_exit(home, *args)
    except (ProfileNotFoundError, ValueError, RuntimeError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1)
    if onboarding.interactive():
        try:
            resolved = onboarding.ensure_key(resolved, home, onboarding.default_io())
        except onboarding.SetupCancelled:
            typer.echo("\ncancelled.", err=True)
            raise typer.Exit(code=1)
    return resolved


def _server_side_web_search_base(resolved: profiles_mod.ResolvedModel) -> Optional[str]:
    """The base URL for the endpoint's own server-side web search, or None.

    Only Anthropic-native endpoints serve the ``web_search_20250305`` tool: the
    ``anthropic`` provider's default API (``https://api.anthropic.com``), or a
    *custom gateway* base URL on an anthropic profile (e.g. abliteration.ai).
    A non-anthropic provider's ``base_url`` is deliberately ignored -- SubQ and
    other OpenAI-compatible endpoints 404 an Anthropic-shaped side query, so
    firing one on every search would just be noise (and would send the key in
    an ``x-api-key`` header to an endpoint that doesn't speak that API).
    """
    if resolved.provider != "anthropic":
        return None
    return resolved.base_url or "https://api.anthropic.com"


def _maybe_web_search_tool(resolved: profiles_mod.ResolvedModel) -> Optional[str]:
    """Register the WebSearch tool for this model and return its tool name, or None.

    Gated by the ``web_search`` setting:

    - ``off``: never add the tool.
    - ``auto`` (default): add it best-effort -- if the SDK extra is missing or
      registration fails, skip the tool silently (the session still runs).
    - ``on``: add it, and say so on stderr if it couldn't be registered (so
      "on" never silently becomes "no web search").

    The executor prefers the endpoint's own server-side search when the
    provider speaks Anthropic's Messages API (see
    :func:`_server_side_web_search_base`), and otherwise runs a keyless
    DuckDuckGo lookup, so the tool works with any model napmem can talk to.
    """
    try:
        from napmem import settings as settings_mod

        mode = str(settings_mod.load().get("web_search", "auto")).lower()
    except Exception:  # noqa: BLE001 - a broken settings file must not break a launch
        mode = "auto"
    if mode == "off":
        return None
    try:
        from napmem import websearch as websearch_mod

        server_side = websearch_mod.server_side_search_fn(
            base_url=_server_side_web_search_base(resolved),
            api_key=resolved.api_key,
            model=resolved.model,
        )
        tool_cls = websearch_mod.build_websearch_tool(server_side=server_side)
        return tool_cls.name
    except Exception as exc:  # noqa: BLE001 - no SDK / registration trouble: just skip search
        if mode == "on":
            typer.echo(
                f"web_search is on, but the WebSearch tool could not be registered "
                f"({type(exc).__name__}: {exc}); continuing without it",
                err=True,
            )
        return None


def _build_openhands_agent(resolved: profiles_mod.ResolvedModel) -> Any:
    """Build a real OpenHands ``Agent`` (LLM + terminal/file-editor tools)
    from an already-resolved model/profile. Raises ``typer.Exit`` with a
    clear message if the ``napmem[openhands]`` extra isn't installed.

    ``resolved.system_prompt``, when set, replaces OpenHands' entire
    built-in system prompt verbatim (its own tool-use/safety instructions
    included -- the SDK's own docs call this "not recommended unless you
    know what you are doing"). ``None`` (the default) leaves OpenHands' own
    template in place, unchanged.

    Registered MCP servers (see :mod:`napmem.mcp`) are attached to the agent
    as ``mcp_config`` so they become agent tools at run time -- and, on a
    resumed conversation, are reconnected from the same config during
    ``run()`` (OpenHands re-creates MCP tools from ``agent.mcp_config``).
    A ``ValueError`` from an invalid stored server is surfaced as a clean CLI
    exit (correct the entry with ``napmem mcp add``) rather than a raw
    traceback mid-session.
    """
    try:
        from openhands.sdk import Agent
        from openhands.sdk.tool import Tool
        from openhands.tools.file_editor import FileEditorTool
        from openhands.tools.terminal import TerminalTool
    except ImportError as exc:
        typer.echo(f"napmem[openhands] extra is required: {exc}", err=True)
        raise typer.Exit(code=1)

    mcp_config = {}
    try:
        mcp_config = mcp_mod.load_mcp_config()
    except (ValueError, RuntimeError) as exc:
        typer.echo(f"invalid MCP configuration: {exc}", err=True)
        raise typer.Exit(code=1)

    try:
        llm = profiles_mod.build_llm(resolved)
    except RuntimeError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1)
    tools = [Tool(name=TerminalTool.name), Tool(name=FileEditorTool.name)]
    # WebSearch (client-side tool; the endpoint's own server-side search when
    # available) -- works with any model, gated by the `web_search` setting.
    web_search_tool = _maybe_web_search_tool(resolved)
    if web_search_tool is not None:
        tools.append(Tool(name=web_search_tool))
    if resolved.system_prompt is not None:
        typer.echo("using a custom system prompt -- OpenHands' built-in instructions are fully replaced")
    return Agent(
        llm=llm,
        tools=tools,
        system_prompt=resolved.system_prompt,
        mcp_config=mcp_config,
    )


# --------------------------------------------------------------------------
# demo-openhands
# --------------------------------------------------------------------------


@app.command("demo-openhands")
def demo_openhands(
    prompt: str = typer.Argument(..., help="Single message to send the agent"),
    profile_name: Optional[str] = typer.Option(None, "--profile-name"),
    model: Optional[str] = typer.Option(None, "--model", help='e.g. "deepseek/deepseek-chat"'),
    provider: Optional[str] = typer.Option(None, "--provider"),
    api_key: Optional[str] = typer.Option(
        None, "--api-key", help="Defaults to ${PROVIDER}_API_KEY from the environment"
    ),
    ollama_base_url: Optional[str] = typer.Option(None, "--ollama-base-url"),
    workspace: Optional[Path] = typer.Option(None, "--workspace"),
    system_prompt: Optional[str] = typer.Option(
        None, "--system-prompt", help="Inline full system-prompt override (replaces OpenHands' built-in one)"
    ),
    system_prompt_file: Optional[Path] = typer.Option(
        None, "--system-prompt-file", help="Read the full system-prompt override from this file"
    ),
    incognito: bool = typer.Option(False, "--incognito"),
) -> None:
    """Thin verification-only demo of the capture plumbing against a real
    OpenHands conversation. NOT the daily-driver wrapper -- see ``chat``.
    Model/provider resolve via --profile-name -> --model -> the persisted
    default profile (``napmem profile use``)."""
    home = napmem_home()
    resolved = _resolve_or_exit(
        home, profile_name, model, provider, api_key, ollama_base_url, system_prompt, system_prompt_file
    )
    agent = _build_openhands_agent(resolved)

    from napmem.adapters.openhands import captured_conversation

    workdir = workspace or Path(tempfile.mkdtemp(prefix="napmem-demo-"))
    workdir.mkdir(parents=True, exist_ok=True)

    with captured_conversation(
        agent=agent,
        workspace=str(workdir),
        home=home,
        model=resolved.model,
        provider=resolved.provider,
        profile_name=resolved.profile_name,
        incognito=incognito,
    ) as session:
        session.conversation.send_message(prompt)
        session.conversation.run()

    typer.echo(f"done. workspace={workdir}")


# --------------------------------------------------------------------------
# chat: the interactive daily-driver
# --------------------------------------------------------------------------


_CHAT_HELP_TEXT = chat_input.help_text()


def _summary_window_seconds(saved: dict) -> float:
    """The TUI's periodic-summary interval in seconds; 0 disables the blurb.

    Comes from the ``summary_minutes`` setting (default 5); a bad/negative/
    non-finite value falls back to the default rather than killing the session.
    """
    try:
        minutes = float(saved.get("summary_minutes", 5))
    except (TypeError, ValueError):
        minutes = 5
    if not math.isfinite(minutes):
        minutes = 5
    return max(0.0, minutes) * 60.0


def _run_host_command(command: str, cwd: Path) -> None:
    """Run ``!command`` from a chat session in the session's workspace.

    This is a host-side convenience for the user (peeking at files, git
    status, grep, watching a log), deliberately *not* routed through the agent
    or the napmem capture stream -- it's the operator inspecting their own
    machine, not an agent action. Output streams straight to the terminal.
    """
    if not command.strip():
        print("(empty command)")
        return
    # POSIX: the user's $SHELL (or /bin/sh). Windows has neither -- with shell=True
    # and no executable, subprocess uses %COMSPEC% (cmd.exe), so `!dir`, `!type`,
    # `!git status` work; POSIX-isms like `!ls | grep x` are the user's to adapt.
    shell_kwargs = {} if os.name == "nt" else {"executable": os.environ.get("SHELL") or "/bin/sh"}
    proc = subprocess.Popen(
        command,
        shell=True,
        cwd=cwd,
        **shell_kwargs,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    # Drain the child's stdout/stderr on separate threads and echo each line
    # through to this session's own stdout/stderr as it arrives. Streaming --
    # rather than capture_output + replay-on-exit -- keeps long-running
    # commands (`!tail -f log`, `!watch`, `!top`) live instead of withholding
    # output until the process exits (in the worst case "forever", which made
    # non-terminating commands look broken). Two threads, not a sequential
    # read, so a child writing a lot to one pipe can't deadlock us while we're
    # blocked reading the other.
    emitted = 0  # lines of output echoed back to the session (success on empty)

    def _echo(stream, out) -> None:
        nonlocal emitted
        for line in iter(stream.readline, ""):
            emitted += 1
            out.write(line)
            out.flush()
        stream.close()

    readers = [
        threading.Thread(target=_echo, args=(proc.stdout, sys.stdout), daemon=True),
        threading.Thread(target=_echo, args=(proc.stderr, sys.stderr), daemon=True),
    ]
    for reader in readers:
        reader.start()
    returncode = proc.wait()
    for reader in readers:
        reader.join()
    if returncode != 0:
        print(f"(!) exit status {returncode}")
    elif emitted == 0:
        # A fresh `napmem chat` starts in an empty workspace, so a bare but
        # *successful* command like `!ls` produces no output at all -- silence
        # that reads as "didn't run". Confirm the exit instead of leaving the
        # operator staring at nothing.
        print("(ok, no output)")


@app.command("chat")
def chat(
    profile_name: Optional[str] = typer.Option(None, "--profile-name"),
    model: Optional[str] = typer.Option(None, "--model", help='e.g. "deepseek/deepseek-chat"'),
    provider: Optional[str] = typer.Option(None, "--provider"),
    api_key: Optional[str] = typer.Option(
        None, "--api-key", help="Defaults to ${PROVIDER}_API_KEY from the environment"
    ),
    ollama_base_url: Optional[str] = typer.Option(None, "--ollama-base-url"),
    workspace: Optional[Path] = typer.Option(
        None, "--workspace", help="Working directory (also used by `!` commands); default: ~/napmem"
    ),
    persistence_dir: Optional[Path] = typer.Option(
        None,
        "--persistence-dir",
        help="Base dir for OpenHands' own conversation-state persistence (default: NAPMEM_HOME/openhands_state)",
    ),
    system_prompt: Optional[str] = typer.Option(
        None, "--system-prompt", help="Inline full system-prompt override (replaces OpenHands' built-in one)"
    ),
    system_prompt_file: Optional[Path] = typer.Option(
        None, "--system-prompt-file", help="Read the full system-prompt override from this file"
    ),
    incognito: bool = typer.Option(False, "--incognito"),
    tui: Optional[bool] = typer.Option(
        None, "--tui/--no-tui",
        help="Full-screen Textual interface. Defaults to your saved /settings (tui).",
    ),
    activity_path: Optional[str] = typer.Option(
        None, "--activity",
        help="File to write the agent's working traffic (tool calls, output, reasoning) "
             "to instead of the chat window. Default: NAPMEM_HOME/activity/<session>.log; "
             "pass 'off' to disable.",
    ),
    no_extract: bool = typer.Option(
        False, "--no-extract", help="Still auto-assemble the episode when the session ends, but skip extraction"
    ),
    resume: Optional[str] = typer.Option(
        None,
        "--resume",
        help="Resume a previous session by its napmem session_id (use `napmem sessions list` to find one)",
    ),
    new: bool = typer.Option(
        False,
        "--new",
        help="Start a fresh session, skipping the auto-resume prompt for this workspace",
    ),
) -> None:
    """Interactive, multi-turn OpenHands session with full capture.

    Unlike ``demo-openhands`` (one message, one run, exit), this loops: type
    a message, watch the agent work (echoed live to the terminal), get
    prompted again. Type ``exit``/``quit``, or press Ctrl-D/Ctrl-C, to end.
    ``/profile <name>`` switches the active model mid-conversation (``/help``
    for the full list of in-session commands).

    When the session ends (unless --incognito), it is automatically
    assembled into an episode, and -- unless --no-extract -- extraction runs
    against it immediately: nothing further to run by hand. Model/provider
    resolve via --profile-name -> --model -> the persisted default profile
    (``napmem profile use``).

    This is *OpenHands'* own conversation-state persistence (recoverable if
    the process crashes mid-turn) -- separate from, and in addition to,
    napmem's own raw-event capture, which happens unconditionally either
    way. Every chat session records its OpenHands conversation identity
    (``napmem sessions list``), so if you get dropped mid-session you can
    pick the thread back up with ``napmem chat --resume <session_id>`` -- the
    OpenHands event tree (including the working directory) is reloaded and
    capture appends to the *same* napmem session, so assembly produces one
    episode across both runs.

    By default, running ``napmem chat`` in a ``--workspace`` that already has a
    most-recent, non-archived session *offers* to resume it (``Resume session
    ...? [Y/n]``), so "just walk back in and keep going" works without looking
    up the id -- press Enter to continue the last thread, or answer ``n`` /
    pass ``--new`` to start a fresh session instead. Resume is never silent:
    you always see the prompt (or opt out with ``--new``), and workspace is
    only a *hint* for which session to offer, never the session's identity.
    ``/archive`` parks the current session so auto-resume stops offering it
    (reversible via ``napmem sessions archive <id> --unarchive``).
    """
    # A daily driver needs to be quiet. OpenHands' own default console
    # output -- startup banner, INFO-level logging (profile loads,
    # conversation/tool init, ...), and a rich "Message from Agent"/tool
    # panel renderer -- is all opt-out, not opt-in, and was drowning out
    # (and duplicating) our own TerminalEchoCallback output. Both env vars
    # are read by openhands.sdk at import time, so this must happen before
    # _build_openhands_agent (or anything else) imports it; `setdefault`
    # so an operator who explicitly wants verbose logs (LOG_LEVEL=DEBUG)
    # isn't silently overridden. The rich panel renderer itself is disabled
    # per-conversation below via `visualizer=None` -- deliberately only for
    # `chat`; `demo-openhands` keeps full verbosity, since showing
    # everything is that command's actual job.
    os.environ.setdefault("OPENHANDS_SUPPRESS_BANNER", "1")
    os.environ.setdefault("LOG_LEVEL", "WARNING")

    home = napmem_home()

    # Apply persisted defaults (from /settings) for anything not explicitly
    # passed on the command line. --tui/--no-tui wins over the saved value;
    # --new skips the resume prompt; a saved workspace is used only when
    # --workspace wasn't given.
    from napmem import settings as settings_mod

    saved = settings_mod.load(home)
    if tui is None:
        tui = bool(saved.get("tui", False))
    if workspace is None and saved.get("workspace"):
        workspace = Path(saved["workspace"]).expanduser()
    resume_mode = saved.get("resume", "ask")
    # --activity on the command line wins; otherwise the saved setting
    # ("auto" -> per-session default, "off" -> disabled, or an explicit path).
    if activity_path is None:
        activity_path = saved.get("activity", "auto")
    color_enabled = bool(saved.get("color", True))

    with _startup_notice("starting napmem"):
        resolved = _resolve_for_chat(
            home, profile_name, model, provider, api_key, ollama_base_url, system_prompt, system_prompt_file
        )
        # Non-interactive runs skip the onboarding prompt; if there is still no
        # key, fail with platform-aware guidance rather than an opaque API error
        # deep in the first model call.
        if (
            not onboarding.interactive()
            and not (resolved.api_key or resolved.ollama_base_url)
            and resolved.provider not in ("ollama", "unknown")
            and not os.environ.get(onboarding.api_key_env_var(resolved.provider))
        ):
            typer.echo(onboarding.missing_key_help(resolved.provider), err=True)
            raise typer.Exit(code=1)
        agent = _build_openhands_agent(resolved)
    active = resolved  # tracks the last-active model/provider/system_prompt across /profile switches

    # MCP servers (stdio ones spawn via `uvx`) are connected lazily by the SDK on
    # the *first* turn, so without help you'd watch `uvx` resolve packages and the
    # server print its startup banner *after* typing your first prompt. Warm them
    # now, during startup and before the prompt appears, so that first-turn
    # connect is fast. Best-effort, and its own stderr (the banner) is discarded
    # here -- the real first-turn connect diverts to the activity log below, so it
    # never lands in the chat window.
    try:
        chat_mcp_config = mcp_mod.load_mcp_config(home)
    except Exception:
        chat_mcp_config = {}
    if chat_mcp_config:
        # Its own startup notice: prewarm swaps sys.stderr to discard the
        # servers' banner, but this notice's Console was bound to the real
        # stderr on entry, so the spinner keeps animating (no silent 5s pause).
        with _startup_notice("starting MCP servers"):
            try:
                mcp_mod.prewarm(chat_mcp_config, stderr_path=None, timeout=60.0)
            except Exception:
                pass

    from napmem.adapters.openhands import TerminalEchoCallback, captured_conversation
    from napmem.events.envelope import EventType

    if resume is not None and new:
        typer.echo("--resume and --new are mutually exclusive", err=True)
        raise typer.Exit(code=1)

    # --resume reopens a prior chat's OpenHands conversation in-place: reuse
    # the recorded OpenHands conversation UUID + persistence dir + workspace so
    # OpenHands reloads its persisted event tree (and we land back in the same
    # working directory, file state intact), and reuse the napmem session_id so
    # capture keeps appending to the same session.
    resume_session = None
    if resume is not None:
        resume_session = get_resumable_session(resume, home=home)
        if resume_session is None:
            typer.echo(
                f"no resumable session '{resume}' -- see `napmem sessions list` "
                "for sessions recorded by a prior `napmem chat` run",
                err=True,
            )
            raise typer.Exit(code=1)
        workspace = Path(resume_session.workspace)

    workdir = workspace or (Path.home() / "napmem")
    workdir.mkdir(parents=True, exist_ok=True)

    # Auto-resume: with no explicit --resume and no --new, if this workspace
    # has a most-recent, non-archived session, offer to continue it. Workspace
    # is a *hint* for which thread to offer, never the session's identity --
    # the operator always sees the prompt (or opted out with --new), so resume
    # is never silent. Answering "n" (or a bad interactive read) starts fresh.
    if not incognito and resume_session is None and not new and resume_mode != "never":
        candidate = latest_active_session(str(workdir), home=home)
        if candidate is not None:
            if resume_mode == "auto":
                resume_session = candidate
                workspace = Path(candidate.workspace) if candidate.workspace else workdir
            else:  # "ask"
                try:
                    answer = input(
                        f"Resume session {candidate.session_id} "
                        f"(workspace {candidate.workspace!r}, last {candidate.updated_at})? [Y/n] "
                    )
                except (EOFError, KeyboardInterrupt):
                    answer = ""
                typer.echo("")
                if not answer.strip() or answer.strip().lower() in {"y", "yes"}:
                    resume_session = candidate
                    workspace = Path(candidate.workspace) if candidate.workspace else workdir

    persistence_base: Optional[Path] = None
    if not incognito:
        if resume_session is not None:
            # The persisted OpenHands state lives under the recorded base dir, not
            # under any --persistence-dir the user might pass on the resume line.
            persistence_base = Path(resume_session.persistence_dir)
        else:
            persistence_base = persistence_dir or (home / "openhands_state")
        persistence_base.mkdir(parents=True, exist_ok=True)
    if not tui:
        typer.echo(
            f"workspace={workdir}  model={active.model}"
            f"  {'[resumed session]' if resume_session else ''}"
            "  (type 'exit'/Ctrl-D to end, '/help' for in-session commands)"
        )

    # TUI mode (opt-in via --tui): render through a Textual visualizer instead of
    # the line-based TerminalEchoCallback. Capture is unchanged either way -- the
    # visualizer is the SDK's `visualizer=` hook; capture is `callbacks=`.
    # The agent's "working" traffic (tool calls, observations, reasoning) is
    # routed to a file instead of the chat window. `off` disables it entirely;
    # `incognito` also disables it (a session that leaves no capture must not
    # leave a stray log). The default path is per-session so it is easy to find
    # again (`/activity` prints it); the session id is only known once capture
    # starts, so we resolve the default path after `captured_conversation` (see
    # below) and use an explicit override immediately when given.
    from napmem.activity import ActivityLog, default_path
    from napmem.adapters.openhands import TerminalEchoCallback, captured_conversation
    from napmem.events.envelope import EventType

    # Restore the model the resumed session was using. Without this, resume
    # rebuilds the agent from the default profile (e.g. DeepSeek), silently
    # dropping whatever model you had chosen. An explicit --model/--profile-name
    # still wins; we only restore when you didn't ask for something specific.
    if (
        resume_session is not None
        and getattr(resume_session, "model", "")
        and profile_name is None
        and model is None
    ):
        try:
            restored = profiles_mod.resolve_llm(
                home, model=resume_session.model, provider=resume_session.provider or None
            )
            if restored.model != active.model:
                active = restored
                agent = _build_openhands_agent(restored)
        except Exception:  # noqa: BLE001 - a stale recorded model must not block resume
            pass

    # A resumed session gets a short recap of the last few turns so you have
    # visual context that you're continuing, not starting fresh. Built from the
    # session's captured events (best-effort; None if nothing to show).
    resume_recap_text: Optional[str] = None
    resume_recap_rich: Optional[Any] = None
    if resume_session is not None:
        try:
            from napmem.recap import render_recap, render_recap_text

            if tui:
                # Rich, colored, wrapped -- mounted as its own widget.
                resume_recap_rich = render_recap_text(resume_session.session_id, home=home,
                                                       model=active.model)
            else:
                resume_recap_text = render_recap(resume_session.session_id, home=home,
                                                 model=active.model)
        except Exception:  # noqa: BLE001 - a recap is a nicety, never fatal
            resume_recap_text = resume_recap_rich = None
        if resume_recap_text and not tui:
            typer.echo(resume_recap_text)
            typer.echo("")

    activity_enabled = not incognito and (activity_path or "auto") != "off"
    explicit_activity = (
        Path(activity_path).expanduser()
        if activity_path and activity_path not in {"off", "auto"}
        else None
    )
    activity_log = ActivityLog(explicit_activity, enabled=activity_enabled and explicit_activity is not None) \
        if explicit_activity is not None else None
    echo_callback = None if tui else TerminalEchoCallback(activity_log)

    tui_visualizer = None
    if tui:
        try:
            from napmem.cli.tui.visualizer import NapmemVisualizer
            from napmem.cli.tui.summary import SessionSummary
        except ImportError:
            typer.echo(
                "--tui needs the 'napmem[tui]' extra: `uv sync --extra openhands --extra tui`",
                err=True,
            )
            raise typer.Exit(code=1)
        tui_visualizer = NapmemVisualizer(
            activity=activity_log, color=color_enabled, summary=SessionSummary()
        )

    with captured_conversation(
        agent=agent,
        workspace=str(workdir),
        home=home,
        model=active.model,
        provider=active.provider,
        profile_name=active.profile_name,
        persistence_dir=str(persistence_base) if persistence_base is not None else None,
        incognito=incognito,
        extra_callbacks=[] if tui else [echo_callback],
        visualizer=tui_visualizer,  # None in line mode (the quiet daily driver)
        session_id=resume_session.session_id if resume_session else None,
        conversation_id=resume_session.openhands_conversation_id if resume_session else None,
    ) as session:
        # Resolve the default activity path now that the session id is known, and
        # attach the log to whatever sink exists (TUI visualizer and/or the line
        # echo callback), so both front-ends route work to the same file.
        if activity_enabled and activity_log is None:
            activity_log = ActivityLog(default_path(session.session_id, home), enabled=True)
        if activity_log is not None:
            if echo_callback is not None:
                echo_callback.activity = activity_log
            if tui_visualizer is not None:
                tui_visualizer.set_activity(activity_log)
            if not tui and activity_log.path is not None:
                # Tell line-mode users where the tool traffic went, once, up front.
                typer.echo(f"agent activity -> {activity_log.path}  (tail -f it in another terminal)")

        # The SDK connects the MCP servers (spawning `uvx`, which prints its own
        # progress and the server's banner to stderr) on the *first* turn. Divert
        # that stderr to the activity log for that one connect so the chat window
        # stays clean; later turns are untouched. With no activity log (incognito
        # / --activity off) it goes to the null device instead.
        mcp_stderr_path = activity_log.path if (activity_log is not None and activity_log.enabled) else None
        _first_turn = {"pending": bool(chat_mcp_config)}

        def _run_conversation() -> None:
            if _first_turn["pending"]:
                _first_turn["pending"] = False
                with mcp_mod.prepare_mcp_stderr(chat_mcp_config, mcp_stderr_path):
                    session.conversation.run()
            else:
                session.conversation.run()

        # The prompt info bar: provider + model (+ profile) from the *active*
        # model, and live context fill from the conversation's SDK metrics. The
        # context-window ceiling comes from litellm's table (looked up lazily and
        # cached per model) because most SDK metrics only report a window after
        # the first turn. Rebuilt after each turn and after a /profile switch.
        from napmem.cli.tui import infobar as _infobar

        _window_cache: dict[str, Optional[int]] = {}

        # The currently-active resolved model, readable by the info bar and
        # mutable from both the line-mode /model switch and the TUI's in-session
        # /profile switch (which the session performs, so it updates this holder).
        _active_holder: dict[str, Any] = {"resolved": active}

        from napmem import modes as _modes

        # Current mode + the model's own prompt *without* any mode delta, so
        # switching modes re-layers cleanly instead of stacking deltas.
        _mode_holder: dict[str, Any] = {
            "name": "default",
            "base_prompt": active.system_prompt,
        }

        # /train on|off: when on, grade the answer after each turn (blocking), so
        # feedback isn't lost in the flow. Off by default; per-session.
        _train_holder: dict[str, bool] = {"on": False}

        def _apply_mode(name: str, *, announce: bool = True) -> None:
            """Switch mode: rebuild the agent's system prompt from base + delta,
            record the switch, and (in a live session) inject a transition line
            so the model's re-read of the history is visible, not silent."""
            mode = _modes.get_mode(name)
            new_agent, _ = _modes.apply_mode_to_agent(conversation.agent, _mode_holder["base_prompt"], mode.name)
            conversation.agent = new_agent
            prev = _mode_holder["name"]
            _mode_holder["name"] = mode.name
            try:
                session.recorder.record(
                    EventType.MODE_SWITCH,
                    payload={"mode": mode.name, "previous": prev},
                )
            except Exception:  # noqa: BLE001 - recording must not block the switch
                pass
            if announce and mode.name != prev:
                # A visible bridge: the whole history is re-read under the new
                # prompt, so tell the model (and you) the switch happened.
                conversation.send_message(f"[mode switch: now in {mode.label} mode]")
                typer.echo(f"mode: {mode.label}")


        def _context_window(model: str) -> Optional[int]:
            if model not in _window_cache:
                _window_cache[model] = _infobar.model_context_window(model)
            return _window_cache[model]

        def _info() -> "_infobar.InfoFields":
            cur = _active_holder["resolved"]
            window = _context_window(cur.model)
            # Read fill/window for the *current* model, not whichever model took
            # the last turn -- otherwise a switch keeps showing the old model.
            usage = _infobar.context_usage(
                conversation.state,
                usage_id=profiles_mod.usage_id_for(cur.provider, cur.model),
                window=window,
            )
            return _infobar.build_fields(
                provider=cur.provider,
                model=cur.model,
                profile=cur.profile_name,
                usage=usage,
                fallback_window=window,
            )

        if not incognito and persistence_base is not None:
            if resume_session is not None:
                # Refresh metadata (workspace/persistence now canonicalized) on
                # resume so a later resume stays consistent. Keep the recorded
                # model so the next resume restores it too.
                record_resumable_session(
                    resume_session.session_id,
                    openhands_conversation_id=resume_session.openhands_conversation_id,
                    workspace=str(workdir),
                    persistence_dir=str(persistence_base),
                    model=active.model,
                    provider=active.provider,
                    profile_name=active.profile_name,
                    home=home,
                )
            else:
                record_resumable_session(
                    session.session_id,
                    openhands_conversation_id=str(session.conversation.state.id),
                    workspace=str(workdir),
                    persistence_dir=str(persistence_base),
                    model=active.model,
                    provider=active.provider,
                    profile_name=active.profile_name,
                    home=home,
                )
        conversation = session.conversation
        def _swap_model(new_resolved: "profiles_mod.ResolvedModel", reason: str) -> None:
            """Switch the live conversation to another resolved model (shared by /profile and /model).

            Agent is frozen (pydantic), but Conversation.agent is a plain reassignable attribute -- the
            same swap pattern the SDK's own internal ACP model-switching code uses (see
            docs/episode-architecture.md for the verified-against-installed-SDK caveat). A switch replaces
            everything about the model, including system_prompt: a profile with none stored reverts to
            OpenHands' default rather than keeping the previous one (nothing is merged).
            """
            nonlocal active
            new_llm = profiles_mod.build_llm(new_resolved)
            # The new model's own prompt becomes the base; re-layer the current
            # mode on top so a switch doesn't silently drop the mode delta.
            _mode_holder["base_prompt"] = new_resolved.system_prompt
            layered_prompt = _modes.effective_system_prompt(
                new_resolved.system_prompt, _modes.get_mode(_mode_holder["name"])
            )
            conversation.agent = conversation.agent.model_copy(
                update={"llm": new_llm, "system_prompt": layered_prompt}
            )
            session.recorder.record(
                EventType.MODEL_REQUEST_METADATA,
                payload={
                    "model": new_resolved.model,
                    "provider": new_resolved.provider,
                    "profile_name": new_resolved.profile_name,
                    "reason": reason,
                },
            )
            if session.callback is not None:
                session.callback.set_model(new_resolved.model, new_resolved.provider, new_resolved.profile_name)
            active = new_resolved
            _active_holder["resolved"] = new_resolved
            prompt_note = "  [custom system prompt]" if new_resolved.system_prompt else ""
            typer.echo(f"switched to '{new_resolved.profile_name}' ({new_resolved.model}){prompt_note}")

        def _on_tui_model_change(new_resolved: Any) -> None:
            """The TUI's /profile switch happens in session; reflect it here so
            the info bar (and post-session assembly) use the new model."""
            nonlocal active
            active = new_resolved
            _active_holder["resolved"] = new_resolved

        if tui:
            from napmem.cli.tui.session import run_tui_session
            from napmem.cli.tui.summary import make_summarizer
            banner = (f"workspace={workdir}  model={active.model}"
                      "  (TUI: 'exit' ends, Ctrl-C cancels a running turn / Ctrl-C again quits,"
                      " /help for commands, Ctrl-A for agent activity)")
            # A real (LLM-written) session summary for the pinned bar: reuses the
            # active model (looked up per call, since /profile can switch it).
            summarize = make_summarizer(lambda: _active_holder["resolved"])
            run_tui_session(
                conversation=conversation,
                visualizer=tui_visualizer,
                session_id=session.session_id,
                home=home,
                workdir=workdir,
                banner=banner,
                recap=resume_recap_rich,
                profiles_mod=profiles_mod,
                mcp_mod=mcp_mod,
                list_known_workspaces=list_known_workspaces,
                mark_session_archived=mark_session_archived,
                activity=activity_log,
                run_conversation=_run_conversation,
                info=_info,
                on_model_change=_on_tui_model_change,
                apply_mode=_apply_mode,
                current_mode=lambda: _mode_holder["name"],
                summary_window=_summary_window_seconds(saved),
                summarize=summarize,
            )
        else:
            prompt = chat_input.stamped_prompt(color=color_enabled)
            read_line = chat_input.make_reader(
                lambda: [row["name"] for row in profiles_mod.list_profiles(home)],
                lambda: onboarding.provider_hints(home),
            )
            while True:
                try:
                    line = read_line(prompt)
                except (EOFError, KeyboardInterrupt):
                    typer.echo("\nending session.")
                    break
                stripped = line.strip()
    
                if stripped in {"exit", "quit"}:
                    break
                if not stripped:
                    continue
                if stripped == "/help":
                    typer.echo(_CHAT_HELP_TEXT)
                    continue
                if stripped == "/cancel":
                    # A turn blocks this loop, so there is never a turn to cancel
                    # *from here* -- Ctrl-C is the way to stop one (it cancels the
                    # run and drops you back at the prompt).
                    typer.echo("nothing is running right now (Ctrl-C during a turn cancels it)")
                    continue
                if stripped == "/system-prompt" or stripped.startswith("/system-prompt "):
                    from napmem.adapters.openhands import system_prompt_report
                    _tools = getattr(conversation.agent, "tools", None)
                    typer.echo(system_prompt_report(conversation.agent,
                                                    mode=_mode_holder["name"],
                                                    tool_count=len(_tools) if _tools else None))
                    continue
                if stripped == "/mode" or stripped.startswith("/mode "):
                    arg = stripped[len("/mode"):].strip()
                    if not arg:
                        cur = _mode_holder["name"]
                        for m in _modes.list_modes():
                            mark = " (current)" if m.name == cur else ""
                            typer.echo(f"  {m.name:<10} {m.label}{mark}")
                    else:
                        _apply_mode(arg)
                    continue
                if stripped == "/train" or stripped.startswith("/train "):
                    arg = stripped[len("/train"):].strip().lower()
                    if arg in ("on", "off"):
                        _train_holder["on"] = arg == "on"
                        typer.echo(f"training-capture {'on -- I will ask you to grade each answer' if arg == 'on' else 'off'}")
                    else:
                        typer.echo(f"training-capture is {'on' if _train_holder['on'] else 'off'} (use /train on|off)")
                    continue
                if stripped == "/label-web":
                    from napmem.web.label_server import open_label_web
                    open_label_web(home, say=typer.echo)
                    continue
                if stripped == "/settings" or stripped.startswith("/settings "):
                    settings_mod.handle_command(stripped[len("/settings"):].strip(), home, typer.echo)
                    continue
                if stripped == "/activity":
                    if activity_log is not None and activity_log.path is not None and activity_log.enabled:
                        typer.echo(f"activity log: {activity_log.path}\n  tail -f {activity_log.path}")
                    else:
                        typer.echo("activity logging is off for this session (incognito or --activity off)")
                    continue
                if stripped == "/profiles":
                    rows = profiles_mod.list_profiles(home)
                    if not rows:
                        typer.echo("no saved profiles -- `napmem profile save <name> --model ...`")
                    for row in rows:
                        marker = " (default)" if row["is_default"] else ""
                        prompt_note = "  [custom system prompt]" if row["system_prompt_source"] else ""
                        typer.echo(f"  {row['name']}  {row['model']}  provider={row['provider']}{marker}{prompt_note}")
                    continue
                if stripped == "/mcp":
                    rows = mcp_mod.list_servers(home)
                    if not rows:
                        typer.echo("no MCP servers registered -- `napmem mcp add <name> --command ...`")
                    else:
                        for row in rows:
                            tag = "(disabled)" if not row["enabled"] else ""
                            typer.echo(f"  {row['name']}  {row['label']}  {tag}".rstrip())
                    continue
                if stripped == "/workspaces":
                    rows = list_known_workspaces()
                    if not rows:
                        typer.echo("no workspaces yet -- this session records its own on the next chat run")
                    else:
                        for row in rows:
                            typer.echo(
                                f"  {row['workspace']}  sessions={row['session_count']}  "
                                f"last={row['last_used'] or 'n/a'}"
                            )
                    continue
                if stripped == "/archive":
                    mark_session_archived(session.session_id, home=home)
                    typer.echo(
                        f"session {session.session_id} archived -- "
                        "auto-resume will start fresh here next time "
                        "(undo: `napmem sessions archive <id> --unarchive`)"
                    )
                    continue
                if stripped == "/rename" or stripped.startswith("/rename "):
                    title = stripped[len("/rename"):].strip()
                    if not title:
                        typer.echo("usage: /rename <title>")
                    else:
                        from napmem.cli.termtitle import set_terminal_title
                        if set_terminal_title(title):
                            typer.echo(f"terminal title set to: {title}")
                        else:
                            typer.echo("terminal title not supported here (not a TTY or TERM=dumb)")
                    continue
                if stripped.split(" ", 1)[0] in chat_input.SIGNAL_COMMANDS:
                    chat_signals_cmd.handle(stripped, home, session.session_id, incognito, read_line)
                    continue
                if stripped.startswith("!"):
                    _run_host_command(stripped[1:].lstrip(), cwd=workdir)
                    continue
                if stripped == "/model" or stripped.startswith("/model "):
                    arg = stripped[len("/model"):].strip()
                    io = onboarding.default_io()
                    try:
                        chosen = onboarding.select_model(home, io, preselect=arg or None, current=active.model,
                                                         header=onboarding.SWITCH_HEADER)
                        new_resolved = profiles_mod.resolve_llm(home, profile_name=chosen)
                        _swap_model(new_resolved, "model_switch")
                        if not any(r["is_default"] and r["name"] == chosen for r in profiles_mod.list_profiles(home)):
                            if input("Make it your default for new chats too? [y/N] ").strip().lower() in ("y", "yes"):
                                profiles_mod.use_profile(chosen, home=home)
                                typer.echo(f"'{chosen}' is now your default.")
                    except onboarding.SetupCancelled:
                        typer.echo("cancelled; still using " + active.model)
                    except (EOFError, KeyboardInterrupt):
                        typer.echo("\ncancelled; still using " + active.model)
                    except (ProfileNotFoundError, ProfileResolutionError, ValueError, RuntimeError) as exc:
                        typer.echo(f"could not switch: {exc}", err=True)
                    continue
                if stripped.startswith("/profile "):
                    name = stripped[len("/profile ") :].strip()
                    if name == "new":
                        # In the TUI this opens the profile wizard; line mode already
                        # has /model (which saves a profile for the picked model), so
                        # point there instead of failing on a profile literally named "new".
                        typer.echo("to add a profile here, use /model (it saves the model you pick)")
                        continue
                    try:
                        new_resolved = profiles_mod.resolve_llm(home, profile_name=name)
                    except (ProfileNotFoundError, ProfileResolutionError) as exc:
                        typer.echo(str(exc), err=True)
                        continue
                    _swap_model(new_resolved, "profile_switch")
                    continue
    
                conversation.send_message(line)
                try:
                    with _thinking_indicator("Thinking"):
                        _run_conversation()
                except KeyboardInterrupt:
                    # Ctrl-C mid-turn: stop the run instead of killing the session
                    # (the #1 reason to reach for Ctrl-C is a mistyped message).
                    # The interrupt settles the conversation to PAUSED so the next
                    # message you type resumes it.
                    from napmem.cli.cancel import request_cancel
                    request_cancel(conversation)
                    typer.echo("\nturn cancelled — conversation paused; your next message continues from here")
                except Exception as exc:  # noqa: BLE001 - one failed turn must not end the session
                    typer.echo(f"turn failed: {type(exc).__name__}: {exc}", err=True)
                else:
                    if _train_holder["on"]:
                        # Blocking grade prompt (the /train-on capture): one
                        # keystroke, can't be blown past by accident.
                        chat_signals_cmd.prompt_grade(home, session.session_id, read_line)
    
        session_id = session.session_id

    # Capture the model you ended on, so a later resume restores it even if you
    # switched mid-session (/profile, the model menu). Best-effort.
    if not incognito and persistence_base is not None:
        try:
            existing = get_resumable_session(session_id, home=home)
            record_resumable_session(
                session_id,
                openhands_conversation_id=str(conversation.state.id),
                workspace=str(workdir),
                persistence_dir=str(persistence_base),
                archived=existing.archived if existing is not None else False,
                model=active.model,
                provider=active.provider,
                profile_name=active.profile_name,
                home=home,
            )
        except Exception:  # noqa: BLE001 - bookkeeping must not break exit
            pass

    typer.echo(f"done. workspace={workdir}")

    if incognito:
        return

    try:
        episode, n_new = assemble_new_events(home, session_id)
    except ValueError as exc:
        typer.echo(f"could not assemble episode: {exc}", err=True)
        return
    if episode is None or n_new == 0:
        # A resumed session that exited without adding turns: nothing new to
        # assemble or extract, so skip the rework entirely.
        typer.echo("no new events since the last assembly -- nothing to extract")
        return
    typer.echo(f"assembled episode {episode.derived_id} from {n_new} new event(s)")

    if no_extract:
        return
    try:
        with _thinking_indicator("Extracting"):
            proposal, result = run_extraction(
                home,
                episode.derived_id,
                model=active.model,
                provider=active.provider,
                api_key=active.api_key,
                ollama_base_url=active.ollama_base_url,
            )
    except SensitiveEpisodeError as exc:
        typer.echo(f"skipped extraction: {exc}", err=True)
        return
    except Exception as exc:  # noqa: BLE001 - post-session housekeeping must end in one line, never a traceback
        # e.g. a provider's authentication/rate-limit/network error (its class is not ours to enumerate).
        first = (str(exc).strip().splitlines() or [""])[0][:200]
        typer.echo(f"extraction failed ({type(exc).__name__}: {first}); the session itself is saved. "
                   f"Retry later with `napmem episodes extract`.", err=True)
        return
    skipped = len(result.skipped_relationships)
    from napmem.derived.record import DerivedKind

    n_nodes = sum(1 for r in result.written if r.derived_type == DerivedKind.NODE)
    n_rels = sum(1 for r in result.written if r.derived_type == DerivedKind.RELATIONSHIP)
    summary = f"extracted {n_nodes} node(s), {n_rels} relationship(s)"
    if skipped:
        summary += f" (skipped {skipped} relationship(s) with unresolvable endpoints)"
    typer.echo(summary)


# --------------------------------------------------------------------------
# doctor
# --------------------------------------------------------------------------


@app.command()
def status(as_json: bool = typer.Option(False, "--json", help="Machine-readable output")) -> None:
    """Progress report: what is captured, the feedback you have given, what a dataset build would produce, and the next step."""
    from napmem import status as status_mod

    report = status_mod.collect(napmem_home())
    if as_json:
        typer.echo(json.dumps(report, indent=2, default=str, ensure_ascii=False))
    else:
        typer.echo(status_mod.render(report))


@app.command()
def doctor(offline: bool = typer.Option(False, "--offline", help="Skip the SDK update check (no network)")) -> None:
    from napmem import osutil

    home = napmem_home()
    identity = get_or_create_device_identity(home)
    typer.echo(f"platform: {osutil.describe_platform()}")
    typer.echo(f"napmem_home: {home}")
    boundary = osutil.home_boundary_warning(home)
    if boundary:
        typer.echo(f"WARNING: {boundary}", err=True)
    lock_ok, lock_msg = osutil.check_locking(home)
    typer.echo(f"locking: {lock_msg}")
    fts_ok, fts_msg = osutil.check_fts5()
    typer.echo(f"search index (SQLite FTS5): {fts_msg}")
    typer.echo(f"device_id: {identity.device_id} (created_at={identity.created_at})")

    seq = sequence_for_device(seq_root(home), identity.device_id)
    typer.echo(f"sequence: {seq.peek()}")

    from napmem.locking import device_lock

    with device_lock(events_root(home) / identity.device_id):
        recovered = recover_orphaned_segments(events_root(home), identity.device_id)
    if recovered:
        typer.echo(f"recovered {len(recovered)} orphaned segment(s): {', '.join(recovered)}")
    else:
        typer.echo("no orphaned segments found")

    total_segments = len(_iter_segment_files(home, identity.device_id))
    typer.echo(f"segment files for this device: {total_segments}")

    derived_recovered = recover_orphaned_derived_segments(home, identity.device_id)
    if derived_recovered:
        typer.echo(
            f"recovered {len(derived_recovered)} orphaned derived segment(s): "
            f"{', '.join(derived_recovered)}"
        )
    else:
        typer.echo("no orphaned derived segments found")

    # OpenHands SDK versions + update check. Alerts only -- this project does not
    # auto-upgrade (a past mcp 2.x bump broke memory serve), so we report and
    # point at the upgrade command.
    from napmem import versions

    updates = versions.check_for_updates(online=not offline)
    any_update = False
    for u in updates:
        typer.echo(f"{u.package}: {u.status}")
        any_update = any_update or u.has_update
    if any_update:
        typer.echo(f"  {versions.upgrade_hint()}", err=True)


if __name__ == "__main__":
    app()
