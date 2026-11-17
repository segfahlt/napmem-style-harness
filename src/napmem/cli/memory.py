"""``napmem memory ...``: search and open captured history (read-only)."""

from __future__ import annotations

import json
from typing import Optional

import typer

from napmem.config import napmem_home
from napmem.memory import tools
from napmem.memory.index import MemoryIndex

memory_app = typer.Typer(add_completion=False, no_args_is_help=True, help="Search and open captured history (read-only).")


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
