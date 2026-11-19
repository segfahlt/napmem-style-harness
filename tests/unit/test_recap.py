"""Tests for napmem.recap -- the resume recap of a session's last exchanges."""

from __future__ import annotations

from pathlib import Path

from napmem.events.envelope import EventType
from napmem.recap import last_exchanges, render_recap
from napmem.recorder import EventRecorder


def _seed(napmem_home: Path, session_id: str, msgs: list[tuple[str, str]]) -> None:
    rec = EventRecorder(source_harness="openhands", session_id=session_id, home=napmem_home)
    for role, text in msgs:
        et = EventType.MESSAGE_USER if role == "you" else EventType.MESSAGE_ASSISTANT
        # inline text in the payload (the recap prefers it over the artifact)
        rec.record(et, payload={"source": role, "text": text})


def test_last_exchanges_returns_recent_messages_in_order(napmem_home: Path):
    _seed(napmem_home, "s1", [("you", "q1"), ("assistant", "a1"),
                              ("you", "q2"), ("assistant", "a2"),
                              ("you", "q3")])
    got = last_exchanges("s1", home=napmem_home, limit=3)
    assert [r for r, _ in got] == ["you", "assistant", "you"]
    assert got[-1][1] == "q3"                      # most recent last
    assert len(got) == 3


def test_last_exchanges_ignores_other_sessions_and_non_messages(napmem_home: Path):
    _seed(napmem_home, "s1", [("you", "mine")])
    _seed(napmem_home, "s2", [("you", "other")])
    # A tool event should not appear in the recap.
    rec = EventRecorder(source_harness="openhands", session_id="s1", home=napmem_home)
    rec.record(EventType.TOOL_INVOKED, payload={"tool_name": "terminal"})
    got = last_exchanges("s1", home=napmem_home)
    assert got == [("you", "mine")]


def test_render_recap_none_when_empty(napmem_home: Path):
    assert render_recap("nope", home=napmem_home) is None


def test_render_recap_includes_header_model_and_snippets(napmem_home: Path):
    _seed(napmem_home, "s9", [("you", "hello there"), ("assistant", "hi, how can I help")])
    text = render_recap("s9", home=napmem_home, model="subq/subq-savant-1.4")
    assert "resuming session" in text
    assert "subq/subq-savant-1.4" in text
    assert "hello there" in text and "hi, how can I help" in text
    assert text.index("hello there") < text.index("hi, how can I help")   # in order


def test_snippet_truncates_long_text(napmem_home: Path):
    long = "x " * 500
    _seed(napmem_home, "s2", [("you", long)])
    got = last_exchanges("s2", home=napmem_home)
    assert len(got[0][1]) <= 160 and got[0][1].endswith("…")
