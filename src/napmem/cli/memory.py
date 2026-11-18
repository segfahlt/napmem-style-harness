"""``napmem memory ...``: search and open captured history (read-only)."""

from __future__ import annotations

import json
from typing import Optional

import typer

from napmem.config import napmem_home
from napmem.memory import records as mem
from napmem.memory import tools
from napmem.memory.index import MemoryIndex

memory_app = typer.Typer(add_completion=False, no_args_is_help=True, help="Search captured history and manage memory records.")
problems_app = typer.Typer(add_completion=False, no_args_is_help=True, help="A reviewable queue of reported memory problems (never auto-applied).")
memory_app.add_typer(problems_app, name="problems")


def _emit(result: dict, as_json: bool, render) -> None:
    if as_json:
        typer.echo(json.dumps(result, indent=2, ensure_ascii=False))
        return
    if "error" in result:
        typer.echo(result["error"], err=True)
        raise typer.Exit(code=1)
    render(result)


@memory_app.command("index")
def index_cmd(rebuild: bool = typer.Option(False, "--rebuild", help="Delete and rebuild the index from raw events")) -> None:
    """Refresh (or rebuild) the search index. The index is derived and safe to delete."""
    home = napmem_home()
    stats = MemoryIndex.rebuild(home) if rebuild else _refresh(home)
    typer.echo(f"scanned {stats.segments_scanned} segment(s): +{stats.events_added} event(s), +{stats.records_added} record(s)"
               + (f", {stats.events_skipped_corrupt} corrupt event(s) skipped" if stats.events_skipped_corrupt else ""))


def _refresh(home):
    with MemoryIndex(home) as index:
        return index.refresh()


@memory_app.command("search")
def search_cmd(
    query: str,
    kind: str = typer.Option("evidence", "--kind", help="evidence (raw events) or records (derived)"),
    limit: int = typer.Option(10, "--limit"),
    session: Optional[str] = typer.Option(None, "--session"),
    event_type: Optional[str] = typer.Option(None, "--event-type"),
    include_sensitive: bool = typer.Option(False, "--include-sensitive", help="Also show sensitive/excluded items (local use only)"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Keyword search (BM25, stemmed). Open a result with `napmem memory get <id>`."""
    if kind not in ("evidence", "records"):
        typer.echo("--kind must be 'evidence' or 'records'", err=True)
        raise typer.Exit(code=1)
    if kind == "evidence":
        result = tools.search_evidence(query, limit, session, event_type, include_sensitive=include_sensitive)
    else:
        result = tools.search_records(query, limit, include_sensitive=include_sensitive)

    def render(r: dict) -> None:
        if not r["hits"]:
            typer.echo("no matches")
        for h in r["hits"]:
            ident = h.get("event_id") or h.get("derived_id")
            label = h.get("event_type") or (h.get("node_type") or h.get("type"))
            typer.echo(f"{ident}  {label}  {h['snippet'].replace(chr(10), ' ')}")

    _emit(result, as_json, render)


@memory_app.command("get")
def get_cmd(
    identifier: str,
    include_sensitive: bool = typer.Option(False, "--include-sensitive"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Open an event, or a derived record/episode, by id."""
    with MemoryIndex(napmem_home()) as index:
        index.refresh()
        is_event = index.db.execute("SELECT 1 FROM evidence WHERE event_id = ?", (identifier,)).fetchone() is not None
    if is_event:
        result = tools.get_evidence(identifier, include_sensitive=include_sensitive)
        _emit(result, as_json, lambda r: typer.echo(json.dumps(r, indent=2, ensure_ascii=False)))
    else:
        result = tools.get_records([identifier], include_sensitive=include_sensitive)
        record = result["records"][0]
        if "error" in record and not as_json:
            typer.echo(record["error"], err=True)
            raise typer.Exit(code=1)
        _emit(result, True, lambda r: None)


@memory_app.command("episodes")
def episodes_cmd(limit: int = typer.Option(10, "--limit"), as_json: bool = typer.Option(False, "--json")) -> None:
    """Recent episodes with their node/relationship/event counts."""
    result = tools.list_episodes(limit)

    def render(r: dict) -> None:
        if not r["episodes"]:
            typer.echo("no episodes")
        for e in r["episodes"]:
            typer.echo(f"{e['derived_id']}  {e['produced_at']}  {e['nodes']} node(s), {e['relationships']} relationship(s), {e['events']} event(s)")

    _emit(result, as_json, render)


@memory_app.command("serve")
def serve_cmd() -> None:
    """Run a read-only MCP server (stdio) so other harnesses/plugins can read this memory."""
    from napmem.memory.mcp_server import serve

    try:
        serve()
    except RuntimeError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1)


# ── atomic memory records, profiles, topics ─────────────────────────────────


def _fail(exc: Exception) -> "typer.Exit":
    typer.echo(str(exc), err=True)
    return typer.Exit(code=1)


@memory_app.command("remember")
def remember_cmd(
    text: str = typer.Argument(..., help="The statement to remember"),
    record_type: str = typer.Option("fact", "--type", help="|".join(mem.RECORD_TYPES)),
    scope: str = typer.Option("user", "--scope", help="user | repo:<owner>/<repo> | project:<name>"),
    evidence: list[str] = typer.Option(..., "--evidence", help="Source event id(s): provenance is required (repeatable)"),
    inferred: bool = typer.Option(False, "--inferred", help="This is an inference, not something the user said"),
    key: Optional[str] = typer.Option(None, "--key", help="Slot name: a newer explicit statement for the same key supersedes"),
    topic: Optional[str] = typer.Option(None, "--topic"),
    valid_from: Optional[str] = typer.Option(None, "--valid-from", help="ISO-8601; default now"),
    valid_until: Optional[str] = typer.Option(None, "--valid-until", help="ISO-8601"),
) -> None:
    """Add a memory record and reconcile it with what exists (store/skip/update/merge/supersede/contradict)."""
    try:
        res = mem.propose_record(
            napmem_home(), text, record_type, scope, evidence, statement="inferred" if inferred else "explicit",
            key=key, topic=topic, valid_from=valid_from, valid_until=valid_until,
            derivation_method="manual",
        )
    except mem.MemoryRecordError as exc:
        raise _fail(exc)
    rid = res.record.derived_id if res.record else "-"
    typer.echo(f"{res.action}  {rid}  {res.note}".rstrip())
    if res.action == "contradict":
        typer.echo("both records remain current: resolve with `napmem memory retire <id> --reason ...`", err=True)


@memory_app.command("records")
def records_cmd(
    scope: Optional[str] = typer.Option(None, "--scope"),
    record_type: Optional[str] = typer.Option(None, "--type"),
    include_expired: bool = typer.Option(False, "--include-expired"),
) -> None:
    """List the current memory records."""
    try:
        recs = mem.current_records(napmem_home(), scope=scope, record_type=record_type, include_expired=include_expired)
    except mem.MemoryRecordError as exc:
        raise _fail(exc)
    if not recs:
        typer.echo("no current memory records")
    for r in recs:
        typer.echo(f"{r.derived_id}  {r.scope}  {r.record_type}/{r.statement}  {r.text}")


@memory_app.command("retire")
def retire_cmd(record_id: str, reason: str = typer.Option(..., "--reason")) -> None:
    """Retire a current record (e.g. to resolve a contradiction). History is kept."""
    try:
        r = mem.retire_record(napmem_home(), record_id, reason)
    except mem.MemoryRecordError as exc:
        raise _fail(exc)
    typer.echo(f"retired {record_id} (new marker record {r.derived_id})")


@memory_app.command("contradictions")
def contradictions_cmd(scope: Optional[str] = typer.Option(None, "--scope")) -> None:
    """Unresolved contradictions: both records are still current."""
    pairs = mem.unresolved_contradictions(napmem_home(), scope)
    if not pairs:
        typer.echo("no unresolved contradictions")
    for a, b in pairs:
        typer.echo(f"{a.derived_id} ({a.statement}) \"{a.text}\"  <->  {b.derived_id} ({b.statement}) \"{b.text}\"")


@memory_app.command("profile")
def profile_cmd(scope: str = typer.Argument("user"), save: bool = typer.Option(False, "--save", help="Persist a new profile version"), as_json: bool = typer.Option(False, "--json")) -> None:
    """Show a scope's profile (computed from current records). --save stores it as a versioned record."""
    result = tools.get_profile(scope)
    if "error" in result:
        typer.echo(result["error"], err=True)
        raise typer.Exit(code=1)
    if save:
        rec, changed = mem.build_profile(napmem_home(), scope)
        typer.echo(f"{'saved new version' if changed else 'unchanged'}: {rec.derived_id}")
    if as_json:
        typer.echo(json.dumps(result, indent=2, ensure_ascii=False))
        return
    p = result["profile"]
    typer.echo(f"profile for {p['scope']}: {len(p['entries'])} entr(y/ies){' (truncated)' if p['truncated'] else ''}")
    for e in p["entries"]:
        typer.echo(f"  [{e['type']}/{e['statement']}] {e['text']}")
    for a, b in p["contradictions"]:
        typer.echo(f"  CONTRADICTION: {a} <-> {b}")


@memory_app.command("topics")
def topics_cmd() -> None:
    """Topics (long-running subjects spanning sessions)."""
    result = tools.list_topics()
    if not result["topics"]:
        typer.echo("no topics (tag records with --topic)")
    for t in result["topics"]:
        typer.echo(f"{t['topic']}  ({t['current_records']} current record(s))")


@memory_app.command("topic")
def topic_cmd(name: str, save: bool = typer.Option(False, "--save", help="Persist a new topic-track version")) -> None:
    """A topic's timeline, history included."""
    result = tools.read_topic(name)
    if "error" in result:
        typer.echo(result["error"], err=True)
        raise typer.Exit(code=1)
    if save:
        rec, changed = mem.update_topic_track(napmem_home(), name)
        typer.echo(f"{'saved new version' if changed else 'unchanged'}: {rec.derived_id if rec else '-'}")
    for step in result["track"]["timeline"]:
        mark = "current " if step["current"] else "history "
        typer.echo(f"  {step['valid_from'][:10]}  {mark} [{step['type']}/{step['statement']}] {step['text']}")


@problems_app.command("report")
def problems_report(record_id: str, kind: str = typer.Option(..., "--kind", help="|".join(mem.PROBLEM_KINDS)), note: str = typer.Option("", "--note")) -> None:
    """Flag a memory record as wrong/outdated/etc. Only queues it for review; changes nothing."""
    try:
        p = mem.report_problem(napmem_home(), record_id, kind, note)
    except mem.MemoryRecordError as exc:
        raise _fail(exc)
    typer.echo(f"queued problem {p.derived_id}")


@problems_app.command("list")
def problems_list(all_: bool = typer.Option(False, "--all", help="Include resolved")) -> None:
    problems = mem.list_problems(napmem_home(), open_only=not all_)
    if not problems:
        typer.echo("no problems")
    for p in problems:
        c = p.content
        typer.echo(f"{p.derived_id}  {c['status']}  {c['kind']}  record {c['record_id']}  {c.get('note', '')}")


@problems_app.command("resolve")
def problems_resolve(problem_id: str, resolution: str = typer.Option(..., "--resolution")) -> None:
    try:
        p = mem.resolve_problem(napmem_home(), problem_id, resolution)
    except mem.MemoryRecordError as exc:
        raise _fail(exc)
    typer.echo(f"resolved {problem_id} ({p.derived_id})")
