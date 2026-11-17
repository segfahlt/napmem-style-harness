"""Unit tests for napmem.session_registry (resume metadata sidecar)."""

from __future__ import annotations

import os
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
    if os.name != "nt":  # POSIX mode bits; Windows uses ACLs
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


def test_list_workspaces_empty(napmem_home: Path) -> None:
    assert sr.list_workspaces(napmem_home) == []


def test_list_workspaces_deduplicates_and_sorts_by_last_used(napmem_home: Path) -> None:
    sr.record_session(
        "s1", openhands_conversation_id="1" * 36, workspace="/tmp/ws-a",
        persistence_dir="/tmp/pa", home=napmem_home,
    )
    sr.record_session(
        "s2", openhands_conversation_id="2" * 36, workspace="/tmp/ws-b",
        persistence_dir="/tmp/pb", home=napmem_home,
    )
    # Reopen ws-a a second time -- must collapse into a single row.
    sr.record_session(
        "s3", openhands_conversation_id="3" * 36, workspace="/tmp/ws-a",
        persistence_dir="/tmp/pa", home=napmem_home,
    )

    # s3 (ws-a) is the most recently recorded (its updated_at is now), so
    # ws-a sorts first; ws-b follows.
    rows = sr.list_workspaces(napmem_home)
    assert [r["workspace"] for r in rows] == ["/tmp/ws-a", "/tmp/ws-b"]
    by_ws = {r["workspace"]: r for r in rows}
    assert by_ws["/tmp/ws-a"]["session_count"] == 2
    assert by_ws["/tmp/ws-b"]["session_count"] == 1
    assert by_ws["/tmp/ws-a"]["last_used"]
    assert by_ws["/tmp/ws-b"]["last_used"]
    assert by_ws["/tmp/ws-a"]["last_used"] >= by_ws["/tmp/ws-b"]["last_used"]


def test_list_workspaces_skips_blank_workspace(napmem_home: Path) -> None:
    sr.record_session(
        "s1", openhands_conversation_id="1" * 36, workspace="",
        persistence_dir="/tmp/pa", home=napmem_home,
    )
    assert sr.list_workspaces(napmem_home) == []


# ---------------------------------------------------------------------------
# archived flag + auto-resume heuristic
# ---------------------------------------------------------------------------


def test_record_session_archived_flag_roundtrip(napmem_home: Path) -> None:
    sr.record_session(
        "sid-a",
        openhands_conversation_id="1" * 36,
        workspace="/tmp/ws-a",
        persistence_dir="/tmp/pa",
        archived=True,
        home=napmem_home,
    )
    entry = sr.get_session("sid-a", napmem_home)
    assert entry is not None
    assert entry.archived is True
    row = sr.list_sessions(napmem_home)[0]
    assert row["archived"] is True


def test_record_session_defaults_not_archived(napmem_home: Path) -> None:
    sr.record_session(
        "sid-a",
        openhands_conversation_id="1" * 36,
        workspace="/tmp/ws-a",
        persistence_dir="/tmp/pa",
        home=napmem_home,
    )
    entry = sr.get_session("sid-a", napmem_home)
    assert entry is not None
    assert entry.archived is False


def test_mark_archived_returns_true_and_persists(napmem_home: Path) -> None:
    sr.record_session(
        "sid-a",
        openhands_conversation_id="1" * 36,
        workspace="/tmp/ws-a",
        persistence_dir="/tmp/pa",
        home=napmem_home,
    )
    assert sr.mark_archived("sid-a", napmem_home) is True
    assert sr.get_session("sid-a", napmem_home).archived is True


def test_mark_archived_unknown_returns_false(napmem_home: Path) -> None:
    assert sr.mark_archived("missing", napmem_home) is False


def test_latest_active_session_picks_newest_non_archived_for_workspace(napmem_home: Path) -> None:
    sr.record_session(
        "same-old", openhands_conversation_id="1" * 36, workspace="/tmp/ws",
        persistence_dir="/tmp/pa", home=napmem_home,
    )
    sr.record_session(
        "same-new", openhands_conversation_id="2" * 36, workspace="/tmp/ws",
        persistence_dir="/tmp/pb", home=napmem_home,
    )
    sr.record_session(
        "other-ws", openhands_conversation_id="3" * 36, workspace="/tmp/other",
        persistence_dir="/tmp/pc", home=napmem_home,
    )
    candidate = sr.latest_active_session("/tmp/ws", napmem_home)
    assert candidate is not None
    assert candidate.session_id == "same-new"


def test_latest_active_session_skips_archived(napmem_home: Path) -> None:
    sr.record_session(
        "seed", openhands_conversation_id="1" * 36, workspace="/tmp/ws",
        persistence_dir="/tmp/pa", home=napmem_home,
    )
    # A later session that gets archived must not shadow the older active one.
    sr.record_session(
        "later", openhands_conversation_id="2" * 36, workspace="/tmp/ws",
        persistence_dir="/tmp/pb", home=napmem_home,
    )
    sr.mark_archived("later", napmem_home)
    candidate = sr.latest_active_session("/tmp/ws", napmem_home)
    assert candidate is not None
    assert candidate.session_id == "seed"


def test_latest_active_session_none_when_all_archived_or_absent(napmem_home: Path) -> None:
    sr.record_session(
        "only", openhands_conversation_id="1" * 36, workspace="/tmp/ws",
        persistence_dir="/tmp/pa", home=napmem_home,
    )
    sr.mark_archived("only", napmem_home)
    assert sr.latest_active_session("/tmp/ws", napmem_home) is None
    assert sr.latest_active_session("/tmp/never-used", napmem_home) is None


def test_latest_active_session_empty_registry(napmem_home: Path) -> None:
    assert sr.latest_active_session("/tmp/ws", napmem_home) is None


def test_record_session_archived_overwrite(napmem_home: Path) -> None:
    """Re-recording clears a prior archived flag unless it is passed again."""
    sr.record_session(
        "sid-a", openhands_conversation_id="1" * 36, workspace="/tmp/ws-a",
        persistence_dir="/tmp/pa", home=napmem_home,
    )
    sr.mark_archived("sid-a", napmem_home)
    sr.record_session(
        "sid-a", openhands_conversation_id="1" * 36, workspace="/tmp/ws-a",
        persistence_dir="/tmp/pa", home=napmem_home,
    )
    assert sr.get_session("sid-a", napmem_home).archived is False
