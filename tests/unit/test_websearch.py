"""Unit tests for :mod:`napmem.websearch` (the WebSearch tool + search backends).

No network: the DuckDuckGo parser is driven with canned HTML, the side-query
parser with a canned Anthropic-native response, and the executor with injected
backends. The whole module is skipped if the ``napmem[openhands]`` extra (the
OpenHands SDK) is absent -- ``importorskip`` below skips at collection time,
so a mid-file call would skip the SDK-independent parser tests too.
"""

from __future__ import annotations

import pytest

pytest.importorskip("openhands.sdk")

from napmem.websearch import (
    SearchResult,
    _domain_allowed,
    _parse_ddg_lite,
    _parse_side_query,
    server_side_search_fn,
    server_tool_spec,
)


# A trimmed slice of real DuckDuckGo "lite" HTML (two results).
_DDG_LITE = """
<table>
<tr><td><a rel="nofollow" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fwww.python.org%2Fdownloads%2F&rut=x"
 class='result-link'>Download Python | Python.org</a></td></tr>
<tr><td class='result-snippet'> The official home of the Python programming language </td></tr>
<tr><td><a rel="nofollow" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fdevguide.python.org%2Fversions%2F&rut=y"
 class='result-link'>Status of Python versions</a></td></tr>
<tr><td class='result-snippet'> Release schedule and end-of-life dates </td></tr>
</table>
"""


def test_parse_ddg_lite_extracts_title_url_and_snippet():
    results = _parse_ddg_lite(_DDG_LITE, (), (), 8)
    assert [r.url for r in results] == [
        "https://www.python.org/downloads/",
        "https://devguide.python.org/versions/",
    ]
    assert results[0].title == "Download Python | Python.org"
    assert "Python programming language" in results[0].snippet
    assert results[1].title == "Status of Python versions"


def test_parse_ddg_lite_max_results_truncates():
    assert len(_parse_ddg_lite(_DDG_LITE, (), (), 1)) == 1


def test_parse_ddg_lite_domain_filters():
    allowed = _parse_ddg_lite(_DDG_LITE, ["devguide.python.org"], (), 8)
    assert [r.url for r in allowed] == ["https://devguide.python.org/versions/"]
    blocked = _parse_ddg_lite(_DDG_LITE, (), ["python.org"], 8)
    assert blocked == []


def test_domain_allowed_matches_subdomains():
    assert _domain_allowed("https://sub.example.com/x", ["example.com"], [])
    assert not _domain_allowed("https://other.com/x", ["example.com"], [])
    assert not _domain_allowed("https://example.com/x", [], ["example.com"])
    assert not _domain_allowed("not a url", ["x"], [])  # no host -> filtered out


def test_server_tool_spec_shape():
    spec = server_tool_spec(4)
    assert spec == {"type": "web_search_20250305", "name": "web_search", "max_uses": 4}


def test_parse_side_query_reads_web_search_tool_result_blocks():
    data = {
        "content": [
            {"type": "server_tool_use", "name": "web_search", "input": {"query": "x"}},
            {
                "type": "web_search_tool_result",
                "content": [
                    {"type": "web_search_result", "title": "T1", "url": "https://a.example/"},
                    {"type": "web_search_result", "title": "T2", "url": "https://b.example/"},
                ],
            },
            {"type": "text", "text": "A brief summary of the results."},
        ]
    }
    results = _parse_side_query(data)
    assert [r.url for r in results] == ["https://a.example/", "https://b.example/"]
    assert results[0].title == "T1"
    # the trailing text summary becomes the snippet (results carry no snippet)
    assert results[0].snippet == "A brief summary of the results."


def test_parse_side_query_empty_when_no_results():
    assert _parse_side_query({"content": [{"type": "text", "text": "nothing"}]}) == []


def test_server_side_search_fn_none_without_credentials():
    assert server_side_search_fn(base_url=None, api_key="k", model="m") is None
    assert server_side_search_fn(base_url="https://x", api_key=None, model="m") is None
    fn = server_side_search_fn(base_url="https://x", api_key="k", model="m")
    assert callable(fn)


# -- the OpenHands tool (needs the SDK) ------------------------------------


def test_build_websearch_tool_uses_injected_backend_and_filters():
    from napmem.websearch import build_websearch_tool

    seen = {}

    def fake_search(query, allowed, blocked, max_results):
        seen["query"] = query
        return [SearchResult("A", "https://a.example/"), SearchResult("B", "https://b.example/")]

    tool_cls = build_websearch_tool(search=fake_search)
    assert tool_cls.name == "web_search"
    tool = tool_cls.create()[0]
    obs = tool.executor(tool.action_type(query="hello"))
    text = " ".join(
        getattr(c, "text", str(c)) for c in getattr(obs, "content", [])
    )
    assert not obs.is_error
    assert "a.example" in text and "b.example" in text
    assert seen["query"] == "hello"


def test_build_websearch_tool_prefers_server_side_then_falls_back():
    from napmem.websearch import build_websearch_tool

    calls = {"server": 0, "local": 0}

    def server_side(query):
        calls["server"] += 1
        return [SearchResult("S", "https://server.example/")]

    def local(query, allowed, blocked, max_results):
        calls["local"] += 1
        return [SearchResult("L", "https://local.example/")]

    tool_cls = build_websearch_tool(search=local, server_side=server_side)
    tool = tool_cls.create()[0]
    obs = tool.executor(tool.action_type(query="q"))
    text = " ".join(getattr(c, "text", str(c)) for c in getattr(obs, "content", []))
    assert "server.example" in text and calls == {"server": 1, "local": 0}


def test_build_websearch_tool_falls_back_when_server_side_empty():
    from napmem.websearch import build_websearch_tool

    def server_side(query):
        return []          # endpoint doesn't serve web search

    def local(query, allowed, blocked, max_results):
        return [SearchResult("L", "https://local.example/")]

    tool_cls = build_websearch_tool(search=local, server_side=server_side)
    tool = tool_cls.create()[0]
    obs = tool.executor(tool.action_type(query="q"))
    text = " ".join(getattr(c, "text", str(c)) for c in getattr(obs, "content", []))
    assert "local.example" in text


def test_executor_reports_error_when_backend_raises():
    from napmem.websearch import build_websearch_tool

    def boom(query, allowed, blocked, max_results):
        raise RuntimeError("network down")

    tool_cls = build_websearch_tool(search=boom)
    tool = tool_cls.create()[0]
    obs = tool.executor(tool.action_type(query="q"))
    assert obs.is_error
    assert "network down" in " ".join(getattr(c, "text", str(c)) for c in obs.content)


def test_websearch_tool_classes_are_module_level_and_round_trip():
    """The action/observation classes must be module-level, not local classes.

    OpenHands persists an Action/Observation event with ``kind: <ClassName>``
    and deserializes it by looking the class up among concrete subclasses of
    Action/Observation. A local class (``<locals>``) can never be reloaded
    ("Local classes not supported!"), so its persisted event file became an
    unreadable stand-in on resume, and the lost SystemPromptEvent made
    ``init_state`` fail on every subsequent prompt.
    """
    from openhands.sdk.event.llm_convertible.action import ActionEvent
    from openhands.sdk.event.llm_convertible.observation import ObservationEvent
    from openhands.sdk.event import Event

    from napmem.websearch import (
        WebSearchAction,
        WebSearchExecutor,
        WebSearchObservation,
        WebSearchTool,
        build_websearch_tool,
    )

    for cls in (WebSearchAction, WebSearchObservation, WebSearchExecutor, WebSearchTool):
        assert "<locals>" not in cls.__qualname__, cls.__qualname__

    tool_cls = build_websearch_tool(
        search=lambda q, a, b, m: [SearchResult("A", "https://a.example/")]
    )
    tool = tool_cls.create()[0]

    action = tool.action_type(query="hello")
    dumped = action.model_dump_json()
    assert '"kind":"WebSearchAction"' in dumped
    assert WebSearchAction.model_validate_json(dumped).query == "hello"

    obs = tool.executor(action)
    obs_dumped = obs.model_dump_json()
    assert '"kind":"WebSearchObservation"' in obs_dumped
    assert WebSearchObservation.model_validate_json(obs_dumped).query == "hello"

    # The persisted event wrapper (what a resume actually reads back) must
    # also validate: this is the exact round-trip that used to fail.
    from openhands.sdk.llm import MessageToolCall

    tool_call = MessageToolCall(
        id="call_1", name="web_search",
        arguments='{"query": "hello"}', origin="completion",
    )
    action_event = ActionEvent(
        source="agent", tool_name="web_search", tool_call_id="call_1",
        action=action, tool_call=tool_call, llm_response_id="resp_1",
        thought=[],
    )
    reloaded = Event.model_validate_json(action_event.model_dump_json())
    assert reloaded.action.query == "hello"

    obs_event = ObservationEvent(
        source="environment", tool_name="web_search", tool_call_id="call_1",
        action_id=action_event.id, observation=obs,
    )
    reloaded_obs = Event.model_validate_json(obs_event.model_dump_json())
    assert reloaded_obs.observation.query == "hello"


def test_web_search_setting_choices_and_default():
    from napmem import settings as settings_mod

    assert settings_mod.DEFAULTS["web_search"] == "auto"
    assert settings_mod._coerce("web_search", "on") == "on"
    assert settings_mod._coerce("web_search", "ON") == "on"
    assert settings_mod._coerce("web_search", "off") == "off"
    with pytest.raises(ValueError):
        settings_mod._coerce("web_search", "maybe")


# -- wiring: when the server-side search is attempted, and the setting gates --


def _resolved(provider: str, *, base_url=None, api_key="k"):
    from napmem.cli.profiles import ResolvedModel

    return ResolvedModel(
        model=f"{provider}/some-model", provider=provider, api_key=api_key,
        ollama_base_url=None, base_url=base_url,
    )


def test_server_side_web_search_base_only_for_anthropic():
    """Only Anthropic-native endpoints get the side-query base URL.

    A non-anthropic provider's ``base_url`` (SubQ's OpenAI-compatible endpoint)
    must NOT be used -- an Anthropic-shaped POST there would 404 on every search
    (and send the key in an ``x-api-key`` header to an endpoint that doesn't
    speak that API).
    """
    from napmem.cli.main import _server_side_web_search_base

    assert _server_side_web_search_base(_resolved("anthropic")) == "https://api.anthropic.com"
    assert _server_side_web_search_base(
        _resolved("anthropic", base_url="https://gw.example/anthropic")
    ) == "https://gw.example/anthropic"
    assert _server_side_web_search_base(_resolved("subq", base_url="https://api.subq.ai/v1")) is None
    assert _server_side_web_search_base(_resolved("deepseek")) is None
    assert _server_side_web_search_base(_resolved("openai", base_url="https://api.openai.com/v1")) is None
    assert _server_side_web_search_base(_resolved("ollama")) is None


def test_maybe_web_search_tool_off_on_auto(monkeypatch, capsys):
    """off -> None; auto -> tool name, silently skipped on failure;
    on -> tool name, and warns on stderr when it cannot be registered."""
    from napmem.cli import main

    monkeypatch.setattr("napmem.settings.load", lambda *a, **k: {"web_search": "off"})
    assert main._maybe_web_search_tool(_resolved("deepseek")) is None

    monkeypatch.setattr("napmem.settings.load", lambda *a, **k: {"web_search": "auto"})
    assert main._maybe_web_search_tool(_resolved("deepseek")) == "web_search"

    # Registration failure: auto stays quiet, on warns.
    def boom(**kwargs):
        raise RuntimeError("no sdk")

    monkeypatch.setattr("napmem.websearch.build_websearch_tool", boom)
    monkeypatch.setattr("napmem.settings.load", lambda *a, **k: {"web_search": "auto"})
    assert main._maybe_web_search_tool(_resolved("deepseek")) is None
    assert capsys.readouterr().err == ""

    monkeypatch.setattr("napmem.settings.load", lambda *a, **k: {"web_search": "on"})
    assert main._maybe_web_search_tool(_resolved("deepseek")) is None
    err = capsys.readouterr().err
    assert "web_search is on" in err and "no sdk" in err
