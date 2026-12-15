"""Web search for the napmem agent: a ``WebSearch`` tool the model can call.

Claude Code gets web search two ways, and this module does both -- just at the
napmem layer rather than inside the model SDK:

1. **Client-side tool** (:class:`WebSearchTool`) -- an OpenHands ``ToolDefinition``
   named ``WebSearch`` exposed to *any* model ("query", plus optional
   ``allowed_domains`` / ``blocked_domains``). The model calls it like any other
   tool; the executor (:class:`WebSearchExecutor`) runs the search and returns
   normalised results. This is the portable path: it works with Anthropic,
   DeepSeek, local models, anything napmem can talk to.

2. **Server-side ``web_search``** (:func:`server_side_search`) -- an
   Anthropic-native ``web_search_20250305`` tool that a *compatible endpoint*
   executes for us (Anthropic itself, and third-party gateways like
   abliteration.ai). This is what Claude Code actually does: on a tool call it
   fires a small "side query" -- a plain ``/v1/messages`` POST whose only tool
   is ``{"type": "web_search_20250305", ...}`` -- and reads the
   ``web_search_tool_result`` blocks back. The executor prefers this when the
   resolved endpoint serves it and falls back to the local backend otherwise.

The executor's backend order is therefore:

    server-side (endpoint serves it)  ->  DuckDuckGo (keyless HTTP)  ->  none

DuckDuckGo's lite HTML endpoint needs no API key and no TLS impersonation (the
``result-link`` rows already come back to a plain HTTP client), so search works
out of the box. A caller may inject its own ``search`` callable instead, which
is also the seam the tests drive (no network in tests).

Everything here is best-effort and never raises out of the executor: a search
that fails becomes an ``is_error`` observation with a readable message, so the
agent (and the session) keep going.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional, Sequence

#: How many results to return to the model (keeps the tool result lean).
DEFAULT_MAX_RESULTS = 8
#: Per-request HTTP timeout for the keyless DuckDuckGo backend, in seconds.
_HTTP_TIMEOUT = 20

#: A search backend: ``(query, allowed_domains, blocked_domains, max_results)``
#: -> list of :class:`SearchResult`. Injecting one is how tests stay offline.
SearchFn = Callable[[str, Sequence[str], Sequence[str], int], list["SearchResult"]]


@dataclass(frozen=True)
class SearchResult:
    """One normalised web result (title / url / optional snippet)."""

    title: str
    url: str
    snippet: str = ""

    def as_line(self) -> str:
        line = f"- [{self.title or self.url}]({self.url})"
        if self.snippet:
            line += f"\n  {self.snippet}"
        return line


_DIRECTIVE_HEADER = (
    "You run a web search for another Claude model, which is waiting on the "
    "result and can search again. Search once, then reply with a brief summary "
    "of the results."
)

# The Anthropic-native server-side web-search tool. Versioned type name; the
# provider executes the search itself and returns ``web_search_tool_result``
# blocks. See https://docs.claude.com/en/docs/agents-and-tools/tool-use/web-search-tool
WEB_SEARCH_TOOL_TYPE = "web_search_20250305"


def server_tool_spec(max_uses: int = 4) -> dict[str, Any]:
    """The Anthropic-native server-side web-search tool entry for a request."""
    return {"type": WEB_SEARCH_TOOL_TYPE, "name": "web_search", "max_uses": int(max_uses)}


def _domain_allowed(url: str, allowed: Sequence[str], blocked: Sequence[str]) -> bool:
    """True when ``url``'s host passes the optional allow/block domain filters."""
    try:
        host = urllib.parse.urlparse(url).hostname or ""
    except ValueError:
        return False
    if not host:
        return False

    def _matches(domain: str) -> bool:
        d = domain.strip().lower().lstrip(".")
        return bool(d) and (host == d or host.endswith("." + d))

    if allowed and not any(_matches(d) for d in allowed):
        return False
    if blocked and any(_matches(d) for d in blocked):
        return False
    return True


# -- backends --------------------------------------------------------------


def duckduckgo_search(
    query: str,
    allowed_domains: Sequence[str] = (),
    blocked_domains: Sequence[str] = (),
    max_results: int = DEFAULT_MAX_RESULTS,
    *,
    timeout: float = _HTTP_TIMEOUT,
) -> list[SearchResult]:
    """Keyless DuckDuckGo HTML (lite) search.

    The lite endpoint serves static HTML with ``class='result-link'`` anchors and
    a sibling ``class='result-snippet'`` cell, no key and no TLS impersonation
    required. Results are normalised and filtered by domain, then truncated.
    """
    url = "https://lite.duckduckgo.com/lite/?" + urllib.parse.urlencode({"q": query})
    req = urllib.request.Request(url, headers={"User-Agent": "napmem/1 (websearch)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed https
        html = resp.read().decode("utf-8", "replace")
    return _parse_ddg_lite(html, allowed_domains, blocked_domains, max_results)


_ANCHOR_RE = re.compile(
    r"<a\b[^>]*class='result-link'[^>]*>(?P<title>.*?)</a>", re.S
)
_HREF_RE = re.compile(r'href="(?P<href>[^"]+)"')
_SNIPPET_RE = re.compile(r"class='result-snippet'[^>]*>(?P<body>.*?)</td>", re.S)
_TAG_RE = re.compile(r"<[^>]+>")


def _clean_fragment(text: str) -> str:
    return " ".join(_TAG_RE.sub("", text).replace("&#x27;", "'").split())


def _decode_ddg_href(href: str) -> str:
    """DDG wraps the target in ``//duckduckgo.com/l/?uddg=<encoded>``."""
    if "uddg=" in href:
        parsed = urllib.parse.urlparse(href)
        target = urllib.parse.parse_qs(parsed.query).get("uddg", [""])[0]
        if target:
            return target
    if href.startswith("//"):
        return "https:" + href
    return href


def _parse_ddg_lite(
    html: str,
    allowed_domains: Sequence[str],
    blocked_domains: Sequence[str],
    max_results: int,
) -> list[SearchResult]:
    """Extract results from DuckDuckGo lite HTML (pure; unit-testable)."""
    out: list[SearchResult] = []
    # Split into per-result chunks by the link anchors so snippet association is
    # positional: each anchor is followed (somewhere before the next anchor) by
    # its result-snippet cell.
    anchors = list(_ANCHOR_RE.finditer(html))
    for i, m in enumerate(anchors):
        chunk_end = anchors[i + 1].start() if i + 1 < len(anchors) else len(html)
        chunk = html[m.end():chunk_end]
        # The href is on the <a> tag, inside the match we just found.
        href_m = _HREF_RE.search(m.group(0))
        if not href_m:
            continue
        url = _decode_ddg_href(href_m.group("href"))
        if not _domain_allowed(url, allowed_domains, blocked_domains):
            continue
        snip_m = _SNIPPET_RE.search(chunk)
        snippet = _clean_fragment(snip_m.group("body")) if snip_m else ""
        out.append(SearchResult(title=_clean_fragment(m.group("title")), url=url, snippet=snippet))
        if len(out) >= max_results:
            break
    return out


def server_side_search(
    query: str,
    *,
    base_url: str,
    api_key: str,
    model: str,
    max_uses: int = 4,
    timeout: float = 60.0,
) -> list[SearchResult]:
    """Run a Claude-Code-style "side query" against an Anthropic-native endpoint.

    POSTs ``/v1/messages`` with the server-side ``web_search_20250305`` tool and
    reads the ``web_search_tool_result`` blocks (title/url) plus the trailing
    text summary (used as the snippet for every result). Best-effort: returns
    ``[]`` when the endpoint does not serve the tool or the call fails.

    Only meaningful for an Anthropic-Messages-compatible endpoint (Anthropic
    itself, or a gateway such as abliteration.ai); other providers just 404/400
    here and the caller falls back to the local backend.
    """
    url = base_url.rstrip("/") + "/v1/messages"
    body = {
        "model": model,
        "max_tokens": 1024,
        "system": _DIRECTIVE_HEADER,
        "messages": [
            {"role": "user", "content": f"Perform a web search for the query: {query}"}
        ],
        "tools": [server_tool_spec(max_uses)],
        "stream": False,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "content-type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - configured endpoint
            data = json.loads(resp.read().decode("utf-8", "replace"))
    except (urllib.error.URLError, OSError, ValueError):
        return []
    return _parse_side_query(data)


def _parse_side_query(data: dict) -> list[SearchResult]:
    """Pull WebSearch results out of an Anthropic-native messages response."""
    blocks = data.get("content") or []
    summary = ""
    results: list[SearchResult] = []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "text" and not summary:
            summary = str(block.get("text") or "").strip()
        elif btype == "web_search_tool_result":
            for item in block.get("content") or []:
                if isinstance(item, dict) and item.get("url"):
                    results.append(
                        SearchResult(
                            title=str(item.get("title") or item["url"]),
                            url=str(item["url"]),
                        )
                    )
    if not results:
        return []
    # Attach the short summary as a snippet when the tool result itself has none.
    if summary:
        results = [
            SearchResult(title=r.title, url=r.url, snippet=r.snippet or summary[:280])
            for r in results
        ]
    return results


def default_search() -> SearchFn:
    """The keyless local backend used when the endpoint does not serve search."""

    def _search(
        query: str,
        allowed_domains: Sequence[str],
        blocked_domains: Sequence[str],
        max_results: int,
    ) -> list[SearchResult]:
        return duckduckgo_search(query, allowed_domains, blocked_domains, max_results)

    return _search


# -- the OpenHands tool (lazy SDK import) ---------------------------------


def server_side_search_fn(
    *,
    base_url: Optional[str],
    api_key: Optional[str],
    model: str,
    max_uses: int = 4,
) -> Optional[Callable[[str], list[SearchResult]]]:
    """A ``server_side`` callable bound to an Anthropic-native endpoint, or None.

    ``base_url`` must be an Anthropic-Messages-compatible endpoint (Anthropic
    itself, or a gateway such as abliteration.ai); the caller
    (``main._server_side_web_search_base``) decides that -- passing a non-Anthropic
    OpenAI-compatible endpoint here would just 404 on every search.

    Returns ``None`` when there's no base_url/api_key to call (the local
    backend is then the only path). The callable itself never raises -- a
    non-compatible endpoint just yields ``[]`` and the executor falls back.
    """
    if not base_url or not api_key:
        return None

    def _search(query: str) -> list[SearchResult]:
        return server_side_search(
            query, base_url=base_url, api_key=api_key, model=model, max_uses=max_uses
        )

    return _search


# -- the OpenHands tool: module-level classes ------------------------------
#
# These MUST be module-level, not local classes inside a factory: the SDK
# persists an Action/Observation event with ``kind: <ClassName>`` and
# deserializes it by looking the class up among the concrete subclasses of
# Action/Observation. A local class (<locals>) can never be deserialized
# ("Local classes not supported!"), so its event file becomes an unreadable
# stand-in (ConversationErrorEvent) on resume -- and because the
# SystemPromptEvent embeds the tool definitions too, a lost SystemPromptEvent
# makes the whole resumed conversation fail to initialise. Defined under a
# guarded import so the module still imports without the ``napmem[openhands]``
# extra.
try:  # pragma: no cover - exercised only when the extra is installed
    from openhands.sdk.tool import (
        Action,
        Observation,
        ToolAnnotations,
        ToolDefinition,
        ToolExecutor,
    )
    from pydantic import Field
except ImportError:  # the SDK is optional; the search backends still import
    Action = Observation = ToolAnnotations = ToolDefinition = ToolExecutor = None  # type: ignore[assignment]
    Field = None  # type: ignore[assignment]


if Action is not None:

    class WebSearchAction(Action):  # noqa: F811
        query: str = Field(description="The search query to use")
        allowed_domains: list[str] | None = Field(
            default=None, description="Only include results from these domains"
        )
        blocked_domains: list[str] | None = Field(
            default=None, description="Never include results from these domains"
        )

    class WebSearchObservation(Observation):  # noqa: F811
        query: str = Field(default="", description="The query that was searched")

    class WebSearchExecutor(ToolExecutor[WebSearchAction, WebSearchObservation]):  # type: ignore[valid-type,misc]
        """Runs the configured search backend (server-side first, then local)."""

        def __init__(
            self,
            search: Optional[SearchFn] = None,
            server_side: Optional[Callable[[str], list[SearchResult]]] = None,
            max_results: int = DEFAULT_MAX_RESULTS,
        ) -> None:
            self._search = search
            self._server_side = server_side
            self._max_results = max_results

        def __call__(self, action, conversation=None):  # noqa: ANN001, ARG002
            backend = self._search or default_search()
            try:
                results: list[SearchResult] = []
                if self._server_side is not None:
                    # Prefer the endpoint's own web search when it serves one
                    # (Anthropic, abliteration.ai, ...): it does the searching.
                    results = self._server_side(action.query) or []
                    if results:
                        # Server-side results aren't domain-filtered or capped by
                        # us; apply the tool contract here (filters + limit).
                        results = [
                            r
                            for r in results
                            if _domain_allowed(
                                r.url,
                                action.allowed_domains or (),
                                action.blocked_domains or (),
                            )
                        ][: self._max_results]
                if not results:
                    results = backend(
                        action.query,
                        action.allowed_domains or (),
                        action.blocked_domains or (),
                        self._max_results,
                    )
            except Exception as exc:  # noqa: BLE001 - a failed search must not break a turn
                return WebSearchObservation.from_text(
                    f"web search failed: {type(exc).__name__}: {exc}",
                    is_error=True,
                    query=action.query,
                )
            if not results:
                return WebSearchObservation.from_text(
                    f"No results for '{action.query}'.",
                    query=action.query,
                )
            text = f"Web search results for '{action.query}':\n" + "\n".join(
                r.as_line() for r in results
            )
            return WebSearchObservation.from_text(text, query=action.query)

    class WebSearchTool(ToolDefinition[WebSearchAction, WebSearchObservation]):  # type: ignore[valid-type,misc]
        @classmethod
        def create(cls, conv_state=None) -> Sequence["WebSearchTool"]:  # noqa: ANN001
            return [
                cls(
                    description=(
                        "Search the web. Returns result blocks with titles, URLs and "
                        "snippets.\n\n- Use `allowed_domains` / `blocked_domains` to "
                        "filter results.\n- After answering from results, cite the "
                        "URLs you used."
                    ),
                    action_type=WebSearchAction,
                    observation_type=WebSearchObservation,
                    annotations=ToolAnnotations(
                        title="web_search",
                        readOnlyHint=True,
                        destructiveHint=False,
                        idempotentHint=True,
                        openWorldHint=True,
                    ),
                    executor=WebSearchExecutor(
                        search=_WEBSEARCH_BACKEND["search"],
                        server_side=_WEBSEARCH_BACKEND["server_side"],
                        max_results=_WEBSEARCH_BACKEND["max_results"],
                    ),
                )
            ]

    # Register once, at import: the SDK resolves ``Tool(name="web_search")``
    # from this registry (and re-registering logs a duplicate-name warning).
    from openhands.sdk.tool import register_tool as _register_tool

    _register_tool(WebSearchTool.name, WebSearchTool)
else:  # the SDK is absent; the factory will raise if it is called
    WebSearchAction = WebSearchObservation = WebSearchExecutor = WebSearchTool = None  # type: ignore[assignment]


#: Backend configuration for ``WebSearchTool.create()``, set by
#: :func:`build_websearch_tool`. ``create()`` is invoked by the SDK with only
#: ``conv_state`` (the persisted tool spec has no params), so per-process
#: backends live here rather than on the (module-level) tool class.
_WEBSEARCH_BACKEND: dict[str, Any] = {
    "search": None,
    "server_side": None,
    "max_results": DEFAULT_MAX_RESULTS,
}


def build_websearch_tool(
    *,
    search: Optional[SearchFn] = None,
    server_side: Optional[Callable[[str], list[SearchResult]]] = None,
    max_results: int = DEFAULT_MAX_RESULTS,
):
    """Configure the backends and return the (already-registered) ``WebSearchTool``.

    The tool is registered under ``web_search`` when this module is imported
    (with the SDK present), so ``Agent(tools=[Tool(name="web_search")])``
    resolves it; this factory only sets the per-process backends that
    ``WebSearchTool.create()`` picks up. ``server_side``, when given, is tried
    first (the endpoint executes the Anthropic-native search); ``search`` is the
    local backend fallback (defaults to :func:`default_search`); ``max_results``
    caps the results returned to the model.

    The tool classes are module-level (see the guarded SDK block above) so their
    action/observation events can be deserialized when a conversation is
    resumed; the per-process backends are held in ``_WEBSEARCH_BACKEND`` for
    ``create()`` to pick up.
    """
    global _WEBSEARCH_BACKEND
    _WEBSEARCH_BACKEND = {
        "search": search or default_search(),
        "server_side": server_side,
        "max_results": max_results,
    }
    if WebSearchTool is None:
        raise ImportError(
            "napmem[openhands] extra is required to build the WebSearch tool"
        )
    return WebSearchTool
