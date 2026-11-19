from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from napmem.cli.main import app
from napmem.derived.assembler import assemble_episode_from_session
from napmem.derived.recorder import record_node
from napmem.events.envelope import DataClassification, EventType
from napmem.recorder import EventRecorder

runner = CliRunner()


def run(home: Path, *args: str):
    return runner.invoke(app, list(args), env={"NAPMEM_HOME": str(home)})


def seed(home: Path):
    r = EventRecorder(source_harness="openhands", session_id="s1", home=home)
    e1 = r.record(EventType.MESSAGE_USER, payload={"text": "make the converter idempotent"})
    other = EventRecorder(source_harness="openhands", session_id="s2", home=home)
    other.record(EventType.MESSAGE_USER, payload={"text": "classified diary"}, classification=DataClassification.SENSITIVE)
    ep = assemble_episode_from_session(home, "s1")
    n = record_node(home, ep.derived_id, "constraint", {"text": "no marker files"}, source_event_ids=[e1.event_id])
    return e1, ep, n


def test_cli_search_get_episodes_and_index(napmem_home):
    e1, ep, n = seed(napmem_home)
    assert "+2 event(s)" in run(napmem_home, "memory", "index", "--rebuild").output
    found = run(napmem_home, "memory", "search", "idempotent")
    assert found.exit_code == 0 and e1.event_id in found.output
    assert "no matches" in run(napmem_home, "memory", "search", "diary").output  # sensitive hidden
    assert "diary" in run(napmem_home, "memory", "search", "diary", "--include-sensitive").output
    recs = run(napmem_home, "memory", "search", "marker", "--kind", "records", "--json")
    assert json.loads(recs.output)["hits"][0]["derived_id"] == n.derived_id
    got = run(napmem_home, "memory", "get", e1.event_id)
    assert got.exit_code == 0 and "idempotent" in got.output
    rec = run(napmem_home, "memory", "get", n.derived_id)
    assert rec.exit_code == 0 and json.loads(rec.output)["records"][0]["source_event_ids"] == [e1.event_id]
    assert run(napmem_home, "memory", "get", "missing").exit_code == 1
    assert ep.derived_id in run(napmem_home, "memory", "episodes").output
    assert run(napmem_home, "memory", "search", "x", "--kind", "bogus").exit_code == 1


mcp = pytest.importorskip("mcp")


def test_mcp_server_lists_exactly_the_read_only_tools_without_sensitive_switch(napmem_home):
    from napmem.memory.mcp_server import build_server

    seed(napmem_home)
    server = build_server(napmem_home)
    tools = asyncio.run(server.list_tools())
    names = {t.name for t in tools}
    assert names == {
        "search_evidence", "get_evidence", "search_records", "get_records", "list_episodes", "read_episode", "follow_relations",
        "list_memory_records", "get_profile", "list_topics", "read_topic",
    }
    assert "report_memory_problem" not in names and "remember" not in names     # the server never writes
    for t in tools:
        # fastmcp 4.x exposes the schema as input_schema (snake_case).
        schema = getattr(t, "input_schema", None) or getattr(t, "inputSchema", {})
        assert "include_sensitive" not in json.dumps(schema) and "home" not in schema.get("properties", {})


def test_mcp_tool_calls_return_results_and_hide_sensitive(napmem_home):
    from napmem.memory.mcp_server import build_server

    e1, ep, n = seed(napmem_home)
    server = build_server(napmem_home)

    def call(name, args):
        result = asyncio.run(server.call_tool(name, args))
        # fastmcp 4.x: call_tool returns a ToolResult (content + structured_content),
        # not a (content, structured) tuple.
        structured = getattr(result, "structured_content", None)
        if structured is not None:
            return structured
        return json.loads(result.content[0].text)

    hit = call("search_evidence", {"query": "idempotent"})
    assert hit["hits"][0]["event_id"] == e1.event_id
    assert call("search_evidence", {"query": "diary"})["count"] == 0
    assert call("get_records", {"ids": [n.derived_id]})["records"][0]["content"]["text"] == "no marker files"
    assert call("read_episode", {"episode_id": ep.derived_id})["nodes"][0]["node_type"] == "constraint"


def test_mcp_server_speaks_stdio_end_to_end(napmem_home):
    """Real subprocess + real MCP client session over stdio."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    e1, _, _ = seed(napmem_home)
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "napmem.cli.main_entry"] if False else ["-c", "from napmem.cli.main import app; app(['memory','serve'])"],
        env={"NAPMEM_HOME": str(napmem_home), "PATH": "/usr/bin:/bin"},
    )

    async def go():
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                listed = await session.list_tools()
                result = await session.call_tool("search_evidence", {"query": "idempotent"})
                return {t.name for t in listed.tools}, result

    names, result = asyncio.run(asyncio.wait_for(go(), timeout=60))
    assert "search_evidence" in names
    payload = result.structured_content or json.loads(result.content[0].text)
    assert payload["hits"][0]["event_id"] == e1.event_id
