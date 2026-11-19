"""An MCP (stdio) server exposing the read-only memory tools to any harness.

``napmem memory serve`` lets OpenHands, OpenClaw, DSH or any plugin that speaks
MCP read the local memory. Requires the optional extra: ``pip install 'napmem[mcp]'``.

What this server deliberately does not do:

* It never writes: no tool changes raw events, derived records or artifacts.
* It never exposes ``include_sensitive``: a plugin cannot widen its own access.
  Sensitive/excluded events and records stay invisible to MCP clients.
* It reads the *local* store only. Sync (``napmem sync pull``) is what brings
  other devices' evidence local; the bucket is never reachable from here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from napmem.config import napmem_home
from napmem.memory import tools as T

INSTRUCTIONS = (
    "Read-only access to the user's captured agent history. Start with search_evidence or search_records, "
    "then open results with get_evidence / get_records / read_episode. Records with derivation_method "
    "'model' are proposals: verify them against the raw events they cite before relying on them."
)


def _import_fastmcp():
    """FastMCP across mcp versions.

    mcp 1.x: ``mcp.server.fastmcp.FastMCP``. mcp 2.x: it moved out to the
    standalone ``fastmcp`` package (``fastmcp.FastMCP``). Try the new home
    first, then the old, so napmem works on either.
    """
    try:
        from fastmcp import FastMCP
        return FastMCP
    except ImportError:
        pass
    try:
        from mcp.server.fastmcp import FastMCP
        return FastMCP
    except ImportError as exc:  # pragma: no cover - only without the extra
        raise RuntimeError("the MCP server needs the mcp/fastmcp package: pip install 'napmem[mcp]'") from exc


def build_server(home: Optional[Path] = None):
    FastMCP = _import_fastmcp()

    root = home or napmem_home()
    server = FastMCP("napmem-memory", instructions=INSTRUCTIONS)

    @server.tool()
    def search_evidence(
        query: str,
        limit: int = T.DEFAULT_LIMIT,
        session_id: Optional[str] = None,
        event_type: Optional[str] = None,
    ) -> dict[str, Any]:
        """Keyword search over raw captured events (messages, tool results, corrections). Returns ranked hits with snippets and event ids."""
        return T.search_evidence(query, limit, session_id, event_type, home=root)

    @server.tool()
    def get_evidence(event_id: str, max_artifact_chars: int = T.MAX_ARTIFACT_CHARS) -> dict[str, Any]:
        """Open one raw event in full, with its text artifact (bounded) and the derived records that cite it."""
        return T.get_evidence(event_id, max_artifact_chars, home=root)

    @server.tool()
    def search_records(query: str, limit: int = T.DEFAULT_LIMIT, record_type: Optional[str] = None) -> dict[str, Any]:
        """Keyword search over derived records (episode, node, relationship). record_type filters to one of those."""
        return T.search_records(query, limit, record_type, home=root)

    @server.tool()
    def get_records(ids: list[str]) -> dict[str, Any]:
        """Derived records by id, with provenance (cited event ids), supersession and edges."""
        return T.get_records(ids, home=root)

    @server.tool()
    def list_episodes(limit: int = T.DEFAULT_LIMIT) -> dict[str, Any]:
        """Most recent episodes (a unit of work) with node/relationship/event counts."""
        return T.list_episodes(limit, home=root)

    @server.tool()
    def read_episode(episode_id: str) -> dict[str, Any]:
        """An episode with its nodes (objectives, constraints, decisions, outcomes) and typed relationships."""
        return T.read_episode(episode_id, home=root)

    @server.tool()
    def follow_relations(record_id: str, depth: int = 1, direction: str = "both") -> dict[str, Any]:
        """Walk typed edges (corrects, supersedes, contradicts, ...) from a record or event id. direction: out, in or both."""
        return T.follow_relations(record_id, depth, direction, home=root)

    @server.tool()
    def list_memory_records(scope: Optional[str] = None, record_type: Optional[str] = None, limit: int = T.DEFAULT_LIMIT) -> dict[str, Any]:
        """Current atomic memory records (facts, preferences, instructions, constraints, ...). scope: 'user', 'repo:<owner>/<repo>' or 'project:<name>'."""
        return T.list_memory_records(scope, record_type, limit, home=root)

    @server.tool()
    def get_profile(scope: str) -> dict[str, Any]:
        """A scope's compact profile (current facts, preferences, instructions, constraints) with evidence ids and unresolved contradictions."""
        return T.get_profile(scope, home=root)

    @server.tool()
    def list_topics() -> dict[str, Any]:
        """Topics: long-running subjects that span sessions, with how many current records each has."""
        return T.list_topics(home=root)

    @server.tool()
    def read_topic(topic: str) -> dict[str, Any]:
        """A topic's timeline including superseded history, so you can see how the subject changed."""
        return T.read_topic(topic, home=root)

    return server


def serve(home: Optional[Path] = None) -> None:
    build_server(home).run(transport="stdio")
