"""Unit tests for napmem.session_registry (resume metadata sidecar)."""

from __future__ import annotations

import stat
from pathlib import Path

from napmem import session_registry as sr


def test_no_sessions_when_empty(napmem_home: Path) -> None:
    assert sr.list_sessions(napmem_home) == []
    assert sr.get_session("nope", napmem_home) is None


def test_record_and_get_roundtrip(napmem_home: Path) -> None:
    sr.record_session(
        "sid1",
        openhands_conversation_id="11111111-2222-3333-4444-555555555555",
        workspace="/tmp/ws1",
        persistence_dir="/tmp/state",
        home=napmem_home,
    )
    entry = sr.get_session("sid1", napmem_home)
    assert entry is not None
    assert entry.session_id == "sid1"
    assert entry.openhands_conversation_id == "11111111-2222-3333-4444-555555555555"
    assert entry.workspace == "/tmp/ws1"
    assert entry.persistence_dir == "/tmp/state"
    assert entry.created_at
    assert entry.updated_at

    mode = stat.S_IMODE(sr.sessions_file(napmem_home).stat().st_mode)
    assert mode == 0o600


def test_record_overwrites(napmem_home: Path) -> None:
    sr.record_session(
        "sid1",
        openhands_conversation_id="11111111-1111-1111-1111-111111111111",
        workspace="/tmp/a",
        persistence_dir="/tmp/pa",
        home=napmem_home,
    )
    sr.record_session(
        "sid1",
        openhands_conversation_id="22222222-2222-2222-2222-222222222222",
        workspace="/tmp/b",
        persistence_dir="/tmp/pb",
        home=napmem_home,
    )
    entry = sr.get_session("sid1", napmem_home)
    assert entry.openhands_conversation_id == "22222222-2222-2222-2222-222222222222"
    assert entry.workspace == "/tmp/b"
    assert len(sr.list_sessions(napmem_home)) == 1


def test_list_sessions_newest_first(napmem_home: Path) -> None:
    sr.record_session(
        "older",
        openhands_conversation_id="1" * 36,
        workspace="/tmp/a",
        persistence_dir="/tmp/pa",
        home=napmem_home,
    )
    sr.record_session(
        "newer",
        openhands_conversation_id="2" * 36,
        workspace="/tmp/b",
        persistence_dir="/tmp/pb",
        home=napmem_home,
    )
    ids = [r["session_id"] for r in sr.list_sessions(napmem_home)]
    assert ids == ["newer", "older"]
    assert sr.list_sessions(napmem_home)[0]["openhands_conversation_id"] == "2" * 36
