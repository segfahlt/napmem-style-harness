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
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import typer

from napmem.annotations import AnnotationKind, annotate
from napmem.artifacts.store import ArtifactStore
from napmem.config import artifacts_root, events_root, napmem_home, seq_root
from napmem.derived.assembler import assemble_episode_from_session
from napmem.derived.query import derived_by_id, members_of_episode
from napmem.derived.record import DerivedKind
from napmem.derived.recorder import record_node, record_relationship
from napmem.derived.store import recover_orphaned_derived_segments
from napmem.device import get_or_create_device_identity
from napmem.query import (
    iter_all_events as _iter_all_events,
    iter_segment_files as _iter_segment_files,
)
from napmem.sequence import sequence_for_device
from napmem.store.segment_store import recover_orphaned_segments

app = typer.Typer(add_completion=False, no_args_is_help=True)
sessions_app = typer.Typer(add_completion=False, no_args_is_help=True)
episodes_app = typer.Typer(add_completion=False, no_args_is_help=True)
nodes_app = typer.Typer(add_completion=False, no_args_is_help=True)
app.add_typer(sessions_app, name="sessions")
app.add_typer(episodes_app, name="episodes")
app.add_typer(nodes_app, name="nodes")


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

    for session_id, info in rows:
        typer.echo(
            f"{session_id}  {info['first_seen'].isoformat()}  "
            f"source_harness={info['source_harness']}  device={info['device_id']}  "
            f"events={info['count']}"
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
def episodes_show(episode_id: str) -> None:
    home = napmem_home()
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
    with open(out, "w", encoding="utf-8") as f:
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


# --------------------------------------------------------------------------
# demo-openhands
# --------------------------------------------------------------------------


@app.command("demo-openhands")
def demo_openhands(
    prompt: str = typer.Argument(..., help="Single message to send the agent"),
    model: str = typer.Option(..., "--model", help='e.g. "deepseek/deepseek-chat"'),
    provider: str = typer.Option("unknown", "--provider"),
    profile_name: Optional[str] = typer.Option(None, "--profile-name"),
    api_key: Optional[str] = typer.Option(
        None, "--api-key", help="Defaults to ${PROVIDER}_API_KEY from the environment"
    ),
    ollama_base_url: Optional[str] = typer.Option(None, "--ollama-base-url"),
    workspace: Optional[Path] = typer.Option(None, "--workspace"),
    incognito: bool = typer.Option(False, "--incognito"),
) -> None:
    """Thin verification-only demo of the capture plumbing against a real
    OpenHands conversation. NOT the daily-driver wrapper (deliberate,
    per the plan)."""
    try:
        from pydantic import SecretStr

        from openhands.sdk import LLM, Agent
        from openhands.sdk.tool import Tool
        from openhands.tools.file_editor import FileEditorTool
        from openhands.tools.terminal import TerminalTool
    except ImportError as exc:
        typer.echo(f"napmem[openhands] extra is required for demo-openhands: {exc}", err=True)
        raise typer.Exit(code=1)

    from napmem.adapters.openhands import captured_conversation

    resolved_api_key = api_key or os.environ.get(f"{provider.upper()}_API_KEY", "")
    llm_kwargs: dict = dict(
        usage_id="agent",
        model=model,
        api_key=SecretStr(resolved_api_key),
        reasoning_effort="none",
    )
    if ollama_base_url:
        llm_kwargs["ollama_base_url"] = ollama_base_url
    llm = LLM(**llm_kwargs)
    tools = [Tool(name=TerminalTool.name), Tool(name=FileEditorTool.name)]
    agent = Agent(llm=llm, tools=tools)

    workdir = workspace or Path(tempfile.mkdtemp(prefix="napmem-demo-"))
    workdir.mkdir(parents=True, exist_ok=True)

    with captured_conversation(
        agent=agent,
        workspace=str(workdir),
        model=model,
        provider=provider,
        profile_name=profile_name,
        incognito=incognito,
    ) as conversation:
        conversation.send_message(prompt)
        conversation.run()

    typer.echo(f"done. workspace={workdir}")


# --------------------------------------------------------------------------
# doctor
# --------------------------------------------------------------------------


@app.command()
def doctor() -> None:
    home = napmem_home()
    identity = get_or_create_device_identity(home)
    typer.echo(f"napmem_home: {home}")
    typer.echo(f"device_id: {identity.device_id} (created_at={identity.created_at})")

    seq = sequence_for_device(seq_root(home), identity.device_id)
    typer.echo(f"sequence: {seq.peek()}")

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


if __name__ == "__main__":
    app()
