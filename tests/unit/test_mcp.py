"""Unit tests for napmem.mcp (MCP server config persistence)."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from napmem.cli import main as cli_main
from napmem import mcp as mcp_mod
from napmem.config import napmem_home
from typer.testing import CliRunner

runner = CliRunner()


def test_no_servers_defaults_to_empty(napmem_home: Path) -> None:
    assert mcp_mod.list_servers(napmem_home) == []
    assert mcp_mod.load_mcp_config(napmem_home) == {}


def test_add_stdio_server_roundtrip(napmem_home: Path) -> None:
    mcp_mod.add_server(
        "time",
        command="npx",
        args=["@modelcontextprotocol/server-time"],
        env={"SOME_VAR": "secret"},
        home=napmem_home,
    )
    rows = mcp_mod.list_servers(napmem_home)
    assert len(rows) == 1
    assert rows[0]["name"] == "time"
    assert rows[0]["enabled"] is True
    assert "stdio" in rows[0]["label"]

    stored = mcp_mod.get_server("time", home=napmem_home)
    assert stored["command"] == "npx"
    assert stored["args"] == ["@modelcontextprotocol/server-time"]
    assert stored["env"] == {"SOME_VAR": "secret"}

    # The file is sealed against casual reads (credentials may live here).
    mode = stat.S_IMODE(mcp_mod.mcp_config_file(napmem_home).stat().st_mode)
    if os.name != "nt":  # POSIX mode bits; Windows uses ACLs
        assert mode == 0o600


def test_add_remote_server_roundtrip(napmem_home: Path) -> None:
    mcp_mod.add_server(
        "weather",
        url="https://mcp.example.com/mcp",
        transport="http",
        headers={"Authorization": "Bearer tok"},
        home=napmem_home,
    )
    stored = mcp_mod.get_server("weather", home=napmem_home)
    assert stored["transport"] == "http"
    assert stored["url"] == "https://mcp.example.com/mcp"
    assert stored["headers"] == {"Authorization": "Bearer tok"}


def test_add_overwrites_existing(napmem_home: Path) -> None:
    mcp_mod.add_server("s", command="a", home=napmem_home)
    mcp_mod.add_server("s", command="b", home=napmem_home)
    assert mcp_mod.get_server("s", home=napmem_home)["command"] == "b"
    assert len(mcp_mod.list_servers(napmem_home)) == 1


def test_add_validates_stdio_requires_command(napmem_home: Path) -> None:
    with pytest.raises(ValueError):
        mcp_mod.add_server("bad", transport="stdio", home=napmem_home)


def test_add_validates_remote_requires_url(napmem_home: Path) -> None:
    with pytest.raises(ValueError):
        mcp_mod.add_server("bad", transport="sse", home=napmem_home)


def test_remove(napmem_home: Path) -> None:
    mcp_mod.add_server("s", command="a", home=napmem_home)
    assert mcp_mod.remove_server("s", home=napmem_home) is True
    assert mcp_mod.remove_server("s", home=napmem_home) is False
    assert mcp_mod.list_servers(napmem_home) == []


def test_disabled_server_stays_configured_but_not_loaded(napmem_home: Path) -> None:
    mcp_mod.add_server("on", command="a", home=napmem_home)
    mcp_mod.add_server("off", command="b", enabled=False, home=napmem_home)
    rows = {r["name"]: r for r in mcp_mod.list_servers(napmem_home)}
    assert rows["off"]["enabled"] is False


def test_load_mcp_config_returns_mcpserver_objects(napmem_home: Path) -> None:
    pytest.importorskip("openhands.sdk")
    mcp_mod.add_server("s", command="npx", args=["server"], home=napmem_home)
    cfg = mcp_mod.load_mcp_config(napmem_home)
    from openhands.sdk.mcp.config import MCPServer

    assert isinstance(cfg["s"], MCPServer)
    assert cfg["s"].command == "npx"
    assert cfg["s"].transport == "stdio"


def test_load_mcp_config_defaults_transport_for_bare_command(napmem_home: Path) -> None:
    pytest.importorskip("openhands.sdk")
    mcp_mod.add_server("s", command="echo", home=napmem_home)
    cfg = mcp_mod.load_mcp_config(napmem_home)
    assert cfg["s"].transport == "stdio"


def test_env_dict_parses_repeats() -> None:
    assert cli_main._env_dict(["A=1", "B=x=y"]) == {"A": "1", "B": "x=y"}
    assert cli_main._env_dict([]) is None


def test_env_dict_rejects_malformed() -> None:
    with pytest.raises(ValueError):
        cli_main._env_dict(["=novalue"])


def test_cli_add_list_remove(napmem_home: Path) -> None:
    res = runner.invoke(cli_main.app, ["mcp", "add", "time", "--command", "npx", "--arg", "srv"])
    assert res.exit_code == 0, res.output
    res = runner.invoke(cli_main.app, ["mcp", "list"])
    assert res.exit_code == 0
    assert "time" in res.output
    assert "stdio" in res.output
    res = runner.invoke(cli_main.app, ["mcp", "remove", "time"])
    assert res.exit_code == 0
    assert "removed MCP server 'time'" in res.output
    res = runner.invoke(cli_main.app, ["mcp", "list"])
    assert "no MCP servers registered" in res.output


def test_cli_add_rejects_incomplete(napmem_home: Path) -> None:
    res = runner.invoke(cli_main.app, ["mcp", "add", "bad", "--transport", "stdio"])
    assert res.exit_code == 1
    assert "require --command" in res.output


# -- MCP stderr diversion + prewarm ------------------------------------------
# These keep a stdio server's startup banner out of the chat window and let the
# (slow, first-time) uvx resolve happen during startup instead of on turn one.


def test_prepare_mcp_stderr_noop_without_servers(tmp_path: Path) -> None:
    import sys
    before = sys.stderr
    with mcp_mod.prepare_mcp_stderr({}, tmp_path / "x.log"):
        assert sys.stderr is before        # untouched when nothing to connect to
    assert sys.stderr is before


def test_prepare_mcp_stderr_diverts_to_file_while_inside(tmp_path: Path) -> None:
    import sys
    log = tmp_path / "activity.log"
    real = sys.stderr
    with mcp_mod.prepare_mcp_stderr({"s": object()}, log):
        assert sys.stderr is not real              # redirected to a real file
        sys.stderr.write("DuckDuckGo MCP Server initialized:\n")
    assert sys.stderr is real                      # restored on exit
    assert "DuckDuckGo MCP Server initialized" in log.read_text(encoding="utf-8")


def test_prepare_mcp_stderr_devnull_without_path(tmp_path: Path) -> None:
    import sys
    real = sys.stderr
    with mcp_mod.prepare_mcp_stderr({"s": object()}, None):
        assert sys.stderr is not real
        sys.stderr.write("this goes nowhere\n")   # must not raise
    assert sys.stderr is real


def test_prewarm_empty_config_is_false() -> None:
    assert mcp_mod.prewarm({}) is False


def test_prewarm_swallows_connect_errors(monkeypatch) -> None:
    import openhands.sdk.mcp.utils as utils

    def boom(*a, **k):
        raise RuntimeError("server down")

    monkeypatch.setattr(utils, "create_mcp_tools", boom)
    # A dead server must not raise; prewarm is best-effort.
    assert mcp_mod.prewarm({"s": object()}) is False


def test_prewarm_closes_client_on_success(monkeypatch) -> None:
    import openhands.sdk.mcp.utils as utils

    closed = {"n": 0}

    class _Client:
        tools = []

        def sync_close(self):
            closed["n"] += 1

    monkeypatch.setattr(utils, "create_mcp_tools", lambda cfg, timeout=60.0: _Client())
    assert mcp_mod.prewarm({"s": object()}) is True
    assert closed["n"] == 1
