"""Tests for the activity log -- the side channel that keeps tool traffic out of
the chat window and puts it in a file you can tail separately."""

from __future__ import annotations

import threading
from pathlib import Path

from napmem.activity import ActivityLog, default_path, strip_ansi


def test_write_appends_and_flushes(tmp_path: Path):
    log = ActivityLog(tmp_path / "sub" / "activity.log")
    log.write("[tool] terminal ls")
    log.write("[result] terminal file1")
    text = log.path.read_text(encoding="utf-8")
    assert "[tool] terminal ls" in text
    assert "[result] terminal file1" in text
    # Parent dir was created.
    assert log.path.parent.is_dir()


def test_disabled_log_writes_nothing(tmp_path: Path):
    log = ActivityLog(tmp_path / "activity.log", enabled=False)
    assert log.enabled is False
    log.write("should not appear")
    assert not log.path.exists()


def test_no_path_writes_nothing(tmp_path: Path):
    log = ActivityLog(None)
    assert log.enabled is False
    log.write("nope")  # no exception, no file


def test_ansi_is_stripped(tmp_path: Path):
    log = ActivityLog(tmp_path / "activity.log")
    log.write("\x1b[31mred line\x1b[0m")
    assert log.path.read_text(encoding="utf-8").strip() == "red line"
    assert strip_ansi("\x1b[1;32mX\x1b[0m") == "X"


def test_banner_wraps_text(tmp_path: Path):
    log = ActivityLog(tmp_path / "activity.log")
    log.banner("system prompt")
    assert "── system prompt ──" in log.path.read_text(encoding="utf-8")


def test_concurrent_writes_do_not_interleave_lines(tmp_path: Path):
    log = ActivityLog(tmp_path / "activity.log")

    def worker(n: int) -> None:
        for i in range(200):
            log.write(f"line-{n}-{i}")

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    lines = log.path.read_text(encoding="utf-8").splitlines()
    # Every write should land on its own line, with no partial interleaving.
    assert len(lines) == 6 * 200
    assert all(line.count("-") == 2 for line in lines)


def test_default_path_uses_session_id(tmp_path: Path):
    p = default_path("SES123", tmp_path)
    assert p == tmp_path / "activity" / "SES123.log"
    assert default_path(None, tmp_path).name == "session.log"
