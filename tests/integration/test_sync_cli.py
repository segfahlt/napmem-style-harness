from __future__ import annotations

import hashlib
from pathlib import Path

from typer.testing import CliRunner

from napmem.cli.main import app
from napmem.config import events_root
from napmem.device import get_or_create_device_identity
from napmem.events.envelope import DataClassification, EventType
from napmem.query import iter_all_events
from napmem.recorder import EventRecorder

runner = CliRunner()


def run(home: Path, *args: str):
    return runner.invoke(app, list(args), env={"NAPMEM_HOME": str(home)})


def capture_quiet_device(home: Path, text="hello", classification=None, artifact=None):
    """Capture, then simulate the recorder process having exited (stale .part)."""
    device_id = get_or_create_device_identity(home).device_id
    rec = EventRecorder(source_harness="openhands", session_id="s1", home=home)
    kwargs = {"classification": classification} if classification else {}
    rec.record(EventType.MESSAGE_USER, payload={"text": text}, **kwargs)
    if artifact:
        rec.record(EventType.TOOL_COMPLETED, payload={"tool_name": "t"}, large_payload=artifact, **kwargs)
    for marker in (events_root(home) / device_id).glob(".active*"):
        marker.unlink()
    return device_id


def test_default_policy_blocks_everything_and_nothing_leaves(tmp_path):
    home, remote = tmp_path / "a", tmp_path / "remote"
    capture_quiet_device(home)
    assert run(home, "sync", "remote", "add", "r", "--local-path", str(remote)).exit_code == 0
    result = run(home, "sync", "push")
    assert result.exit_code == 0, result.output
    assert "uploaded 0 segment(s)" in result.output and "blocked" in result.output
    assert not remote.exists() or not any(remote.rglob("*.zst"))


def test_opt_in_then_push_pull_round_trip(tmp_path):
    a, b, remote = tmp_path / "a", tmp_path / "b", tmp_path / "remote"
    capture_quiet_device(a, artifact="tool body")
    run(a, "sync", "remote", "add", "r", "--local-path", str(remote))
    assert run(a, "sync", "policy", "allow-unclassified").exit_code == 0

    dry = run(a, "sync", "push", "--dry-run")
    assert "would upload 1 segment(s)" in dry.output and not list(remote.rglob("*.zst"))

    real = run(a, "sync", "push")
    assert real.exit_code == 0 and "uploaded 1 segment(s)" in real.output, real.output
    assert "1 artifact(s) uploaded" in real.output

    run(b, "sync", "remote", "add", "r", "--local-path", str(remote))
    pulled = run(b, "sync", "pull")
    assert pulled.exit_code == 0 and "2 new event(s)" in pulled.output, pulled.output
    assert len(list(iter_all_events(b))) == 2

    status = run(a, "sync", "status")
    assert "1/1 closed segment(s) pushed" in status.output
    again = run(b, "sync", "pull")
    assert "0 new event(s)" in again.output and "1 already ingested" in again.output


def test_sensitive_data_never_syncs_even_with_opt_in(tmp_path):
    home, remote = tmp_path / "a", tmp_path / "remote"
    capture_quiet_device(home, classification=DataClassification.SENSITIVE)
    run(home, "sync", "remote", "add", "r", "--local-path", str(remote))
    run(home, "sync", "policy", "allow-unclassified")
    result = run(home, "sync", "push")
    assert "uploaded 0 segment(s)" in result.output and "'sensitive'" in result.output
    assert not any(remote.rglob("*.zst"))


def test_secret_added_after_capture_is_caught_by_the_rescan(tmp_path, monkeypatch):
    """Content captured under older scrubber rules is re-checked at upload time."""
    import napmem.events.scrubber as scrubber

    home, remote = tmp_path / "a", tmp_path / "remote"
    capture_quiet_device(home, text="my internal codename is ZEBRA-7")
    run(home, "sync", "remote", "add", "r", "--local-path", str(remote))
    run(home, "sync", "policy", "allow-unclassified")
    import re

    monkeypatch.setattr(scrubber, "_PATTERNS", [*scrubber._PATTERNS, ("codename", re.compile(r"ZEBRA-\d"))])
    result = run(home, "sync", "push")
    assert "uploaded 0 segment(s)" in result.output and "codename" in result.output
    assert "ZEBRA" not in result.output
    assert not any(remote.rglob("*.zst"))


def test_remote_validation(tmp_path):
    home = tmp_path / "a"
    assert run(home, "sync", "remote", "add", "x").exit_code == 1
    bad = run(home, "sync", "remote", "add", "x", "--bucket", "b", "--endpoint-url", "http://example.com")
    assert bad.exit_code == 1 and "https" in bad.output
    ok = run(home, "sync", "remote", "add", "r2", "--bucket", "b", "--endpoint-url", "https://acct.r2.cloudflarestorage.com", "--region", "auto")
    assert ok.exit_code == 0
    assert "s3://b/" in run(home, "sync", "remote", "list").output
    assert run(home, "sync", "remote", "remove", "r2").exit_code == 0
    assert run(home, "sync", "push", "--remote", "nope").exit_code == 1


def test_push_requires_a_remote_choice_when_ambiguous(tmp_path):
    home = tmp_path / "a"
    run(home, "sync", "remote", "add", "one", "--local-path", str(tmp_path / "r1"))
    run(home, "sync", "remote", "add", "two", "--local-path", str(tmp_path / "r2"))
    result = run(home, "sync", "push")
    assert result.exit_code == 1 and "--remote" in result.output


def test_policy_commands_round_trip(tmp_path):
    home = tmp_path / "a"
    assert "nothing" in run(home, "sync", "policy", "show").output
    run(home, "sync", "policy", "allow-unclassified")
    run(home, "sync", "policy", "allow-binary")
    shown = run(home, "sync", "policy", "show").output
    assert "unclassified" in shown and "binary artifacts: allowed" in shown
    run(home, "sync", "policy", "deny-unclassified")
    run(home, "sync", "policy", "deny-binary")
    assert "nothing" in run(home, "sync", "policy", "show").output
