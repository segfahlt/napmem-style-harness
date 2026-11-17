"""MCP (Model Context Protocol) server configuration for the OpenHands agent.

OpenHands turns configured MCP servers into agent tools at run time (see
``AgentBase.mcp_config``/``local_conversation._runtime_mcp_tools``), so
"wiring up MCP" in napmem means: let the user register MCP servers once,
persist them under ``NAPMEM_HOME``, and have every ``chat`` / ``demo-openhands``
agent load them. MCP servers are an *agent-level* property in OpenHands, so a
resumed conversation reconnects the same servers (they are re-created from
``agent.mcp_config`` during ``run()``).

Persistence follows the existing ``profiles.json`` sidecar convention (see
``napmem.cli.profiles``): a small ``mcp.json`` under ``NAPMEM_HOME``, written
atomically at ``0600``. Header/env values can carry credentials, so the file
is permissioned like a secrets file; the stored shape is deliberately OpenHands-
agnostic (serializable without importing the SDK) and is turned into real
``openhands.sdk.mcp.config.MCPServer`` objects only by :func:`load_mcp_config`,
which is therefore lazy-imported (so ``napmem mcp list`` works without the
``napmem[openhands]`` extra).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Optional

from napmem.config import atomic_write_json, napmem_home
from napmem.osutil import read_text_shared

_MCP_FILE_MODE = 0o600

#: On-disk keys we hand to OpenHands ``MCPServer`` (via ``model_validate``).
_SERVER_INPUT_FIELDS = (
    "url",
    "transport",
    "command",
    "args",
    "env",
    "cwd",
    "description",
    "timeout",
    "sse_read_timeout",
    "keep_alive",
    "headers",
    "auth",
    "enabled",
)


def mcp_config_file(home: Optional[Path] = None) -> Path:
    return (home or napmem_home()) / "mcp.json"


def _default_sidecar() -> dict:
    return {"servers": {}}


def _read_sidecar(home: Optional[Path]) -> dict:
    path = mcp_config_file(home)
    if not path.exists():
        return _default_sidecar()
    try:
        data = json.loads(read_text_shared(path))
    except (OSError, json.JSONDecodeError):
        return _default_sidecar()
    data.setdefault("servers", {})
    return data


def _write_sidecar(home: Optional[Path], data: dict) -> None:
    atomic_write_json(mcp_config_file(home), data, _MCP_FILE_MODE)


def _raw_server(server: Mapping[str, object]) -> dict:
    """Keep only the fields OpenHands' MCPServer understands."""
    return {k: server[k] for k in _SERVER_INPUT_FIELDS if k in server}


def _server_label(server: Mapping[str, object]) -> str:
    if server.get("command"):
        args = " ".join(server.get("args") or [])
        return f"stdio: {server.get('command')} {args}".rstrip()
    if server.get("url"):
        return f"{server.get('transport', 'http')}: {server.get('url')}"
    return "(unset)"


def list_servers(home: Optional[Path] = None) -> list[dict]:
    """Return ``[{"name", "label", "enabled", "transport"}, ...]`` in name order."""
    home = home or napmem_home()
    sidecar = _read_sidecar(home)
    rows = []
    for name in sorted(sidecar["servers"]):
        server = sidecar["servers"][name]
        rows.append(
            {
                "name": name,
                "label": _server_label(server),
                "enabled": bool(server.get("enabled", True)),
                "transport": server.get("transport") or (
                    "stdio" if server.get("command") else "http"
                ),
            }
        )
    return rows


def get_server(name: str, home: Optional[Path] = None) -> Optional[dict]:
    """Return the raw stored server config for ``name`` (or ``None``)."""
    home = home or napmem_home()
    return _read_sidecar(home)["servers"].get(name)


def add_server(
    name: str,
    *,
    command: Optional[str] = None,
    args: Optional[list[str]] = None,
    env: Optional[dict[str, str]] = None,
    cwd: Optional[str] = None,
    url: Optional[str] = None,
    transport: Optional[str] = None,
    description: Optional[str] = None,
    headers: Optional[dict[str, str]] = None,
    enabled: bool = True,
    home: Optional[Path] = None,
) -> None:
    """Register (or overwrite) a named MCP server.

    Raises ``ValueError`` if the server is incomplete: a stdio server needs
    ``command``, a remote (http/streamable-http/sse) server needs ``url``.
    """
    if not name.strip():
        raise ValueError("MCP server name must not be empty")

    # A bare command with no transport is unambiguous: stdio.
    effective_transport = transport or ("stdio" if command else "http")
    normalized_url = url

    if effective_transport == "stdio" and not command:
        raise ValueError("stdio MCP servers require --command")
    if effective_transport in {"http", "streamable-http", "sse"} and not normalized_url:
        raise ValueError(f"foreground transport {effective_transport!r} requires --url")

    server: dict[str, object] = {
        "transport": effective_transport,
        "enabled": enabled,
    }
    if command is not None:
        server["command"] = command
    if args is not None:
        server["args"] = args
    if env is not None:
        server["env"] = env
    if cwd is not None:
        server["cwd"] = cwd
    if normalized_url is not None:
        server["url"] = normalized_url
    if description is not None:
        server["description"] = description
    if headers is not None:
        server["headers"] = headers

    home = home or napmem_home()
    sidecar = _read_sidecar(home)
    sidecar["servers"][name] = _raw_server(server)
    _write_sidecar(home, sidecar)


def remove_server(name: str, home: Optional[Path] = None) -> bool:
    """Remove a named MCP server. Returns ``True`` if it existed."""
    home = home or napmem_home()
    sidecar = _read_sidecar(home)
    existed = sidecar["servers"].pop(name, None) is not None
    if existed:
        _write_sidecar(home, sidecar)
    return existed


def load_mcp_config(home: Optional[Path] = None) -> dict[str, Any]:
    """Return ``{name: openhands.sdk.mcp.config.MCPServer}`` for every server.

    Impractical to type precisely here (a ``dict[str, MCPServer]``), so the
    return is annotated loosely and consumed by ``_build_openhands_agent``
    which passes it straight to ``Agent(mcp_config=...)``. Lazily imports the
    SDK so this module stays importable, and ``mcp list`` usable, without the
    ``napmem[openhands]`` extra.
    """
    home = home or napmem_home()
    sidecar = _read_sidecar(home)
    if not sidecar["servers"]:
        return {}

    from openhands.sdk.mcp.config import MCPServer

    return {
        name: MCPServer.model_validate(_raw_server(server))
        for name, server in sidecar["servers"].items()
    }
