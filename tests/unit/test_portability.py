"""Cross-platform guarantees (Linux, macOS, WSL, native Windows).

These run on every platform; the interesting ones are the real-subprocess tests,
because lock and process-death semantics are exactly where Windows differs.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from napmem.config import atomic_write_json, events_root
from napmem.events.envelope import EventType
from napmem.locking import hold_exclusive, is_held_elsewhere
from napmem.osutil import O_BINARY, IS_WINDOWS
from napmem.query import iter_all_events
from napmem.recorder import EventRecorder
from napmem.store.segment_store import recover_orphaned_segments

SRC = Path(__file__).resolve().parents[2] / "src"


def _spawn(code: str, *args: str) -> subprocess.Popen:
    env = {**os.environ, "PYTHONPATH": str(SRC), "PYTHONIOENCODING": "utf-8"}
    return subprocess.Popen(
        [sys.executable, "-c", textwrap.dedent(code), *args],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )


def _wait_ready(proc: subprocess.Popen, timeout: float = 30.0) -> None:
    line = proc.stdout.readline()
    if line.strip() != "READY":
        proc.kill()
        raise AssertionError(f"child did not become ready: {line!r} / {proc.stderr.read()!r}")


def _eventually(cond, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.05)
    return cond()


# ── the lock primitive ──────────────────────────────────────────────────────


def test_hold_exclusive_is_exclusive_and_releasable(tmp_path: Path):
    lock = tmp_path / "x.lock"
    first = hold_exclusive(lock)
    assert first is not None
    assert hold_exclusive(lock, wait=0.05) is None  # a second handle (same process) is refused
    assert is_held_elsewhere(lock) is True
    first.release()
    assert is_held_elsewhere(lock) is False
    again = hold_exclusive(lock)
    assert again is not None
    again.release()


def test_probing_a_missing_lock_file_creates_nothing(tmp_path: Path):
    assert is_held_elsewhere(tmp_path / "nope.lock") is False
    assert not (tmp_path / "nope.lock").exists()


def test_lock_is_released_by_the_os_when_the_holder_process_dies(tmp_path: Path):
    """A crash must never leave a stale lock: kill the holder, the lock frees."""
    lock = tmp_path / "x.lock"
    child = _spawn(
        """
        import sys, time
        from pathlib import Path
        from napmem.locking import hold_exclusive
        held = hold_exclusive(Path(sys.argv[1]))
        print("READY" if held else "FAILED", flush=True)
        time.sleep(120)
        """,
        str(lock),
    )
    try:
        _wait_ready(child)
        assert is_held_elsewhere(lock) is True
        assert hold_exclusive(lock, wait=0.05) is None
        child.kill()  # SIGKILL / TerminateProcess: no cleanup code runs
        child.wait(timeout=15)
        assert _eventually(lambda: not is_held_elsewhere(lock)), "lock survived its holder"
        reacquired = hold_exclusive(lock)
        assert reacquired is not None
        reacquired.release()
    finally:
        child.kill()
        child.wait(timeout=15)


# ── live vs dead capture process ────────────────────────────────────────────


def test_orphan_recovery_leaves_a_live_other_process_alone_and_finalizes_a_dead_one(tmp_path: Path):
    home = tmp_path / "home"
    child = _spawn(
        """
        import sys, time
        from pathlib import Path
        from napmem.events.envelope import EventType
        from napmem.recorder import EventRecorder
        rec = EventRecorder(source_harness="openhands", session_id="live", home=Path(sys.argv[1]))
        rec.record(EventType.MESSAGE_USER, payload={"text": "from the live process"})
        print("READY", flush=True)
        time.sleep(120)
        """,
        str(home),
    )
    try:
        _wait_ready(child)
        device_dir = next((events_root(home)).iterdir())
        device_id = device_dir.name
        parts_before = list(device_dir.glob("*/*/*/*.jsonl.part"))
        assert len(parts_before) == 1

        # While the recorder lives, its segment must NOT be finalized from outside.
        assert recover_orphaned_segments(events_root(home), device_id) == []
        assert parts_before[0].exists()

        child.kill()  # crash: no clean shutdown
        child.wait(timeout=15)
        assert _eventually(lambda: not is_held_elsewhere(device_dir / ".active.lock"))

        finalized = recover_orphaned_segments(events_root(home), device_id)
        assert len(finalized) == 1 and finalized[0].endswith(".jsonl.zst")
        assert [e.payload["text"] for e in iter_all_events(home)] == ["from the live process"]
    finally:
        child.kill()
        child.wait(timeout=15)


def test_recorder_close_releases_the_claim(tmp_path: Path):
    home = tmp_path / "home"
    rec = EventRecorder(source_harness="openhands", session_id="s", home=home)
    rec.record(EventType.MESSAGE_USER, payload={"text": "x"})
    device_dir = events_root(home) / rec.device_id
    assert is_held_elsewhere(device_dir / ".active.lock") is True  # as seen by another handle
    rec.close()
    rec.close()  # idempotent
    assert is_held_elsewhere(device_dir / ".active.lock") is False
    assert len(recover_orphaned_segments(events_root(home), rec.device_id)) == 1


def test_no_os_kill_anywhere_in_the_source():
    """os.kill(pid, 0) terminates the process on Windows; never reintroduce a call to it."""
    import ast

    offenders = []
    for path in SRC.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "kill"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "os"
            ):
                offenders.append(f"{path.relative_to(SRC)}:{node.lineno}")
    assert offenders == []


# ── concurrent writers from several real processes ──────────────────────────


def test_concurrent_processes_never_duplicate_or_lose_a_sequence_number(tmp_path: Path):
    home = tmp_path / "home"
    workers, per_worker = 4, 15
    code = """
        import sys
        from pathlib import Path
        from napmem.events.envelope import EventType
        from napmem.recorder import EventRecorder
        rec = EventRecorder(source_harness="openhands", session_id=sys.argv[2], home=Path(sys.argv[1]))
        for i in range(int(sys.argv[3])):
            rec.record(EventType.MESSAGE_USER, payload={"text": f"{sys.argv[2]}-{i}"})
        rec.close()
    """
    procs = [_spawn(code, str(home), f"w{n}", str(per_worker)) for n in range(workers)]
    for p in procs:
        out, err = p.communicate(timeout=180)
        assert p.returncode == 0, err
    events = list(iter_all_events(home))
    seqs = sorted(e.seq for e in events)
    assert seqs == list(range(1, workers * per_worker + 1))  # contiguous: none lost, none duplicated
    assert all(e.verify_integrity() for e in events)
    texts = {e.payload["text"] for e in events}
    assert len(texts) == workers * per_worker


# ── bytes on disk are exactly what we wrote (no CRLF translation) ───────────


def test_o_binary_is_set_where_it_exists():
    assert O_BINARY == getattr(os, "O_BINARY", 0)
    if IS_WINDOWS:
        assert O_BINARY != 0


def test_stored_bytes_are_exact_with_no_newline_translation(tmp_path: Path):
    home = tmp_path / "home"
    rec = EventRecorder(source_harness="openhands", session_id="s", home=home)
    body = b"line1\nline2\r\nline3\rend\x00\xff"
    for i in range(3):
        rec.record(EventType.MESSAGE_USER, payload={"i": i}, large_payload=body, large_payload_content_type="application/octet-stream")
    rec.close()

    device_dir = events_root(home) / rec.device_id
    (part,) = device_dir.glob("*/*/*/*.jsonl.part")
    data = part.read_bytes()
    assert b"\r" not in data                      # JSON lines are \n only
    assert data.count(b"\n") == 3                 # exactly one terminator per event
    events = list(iter_all_events(home))
    assert all(e.verify_integrity() for e in events)

    sha = events[0].artifact_ref.sha256
    from napmem.artifacts.store import ArtifactStore
    from napmem.config import artifacts_root

    assert ArtifactStore(artifacts_root(home)).get(sha) == body  # byte-exact round trip

    seq_file = next((home / "seq").glob("*.state"))
    assert re.fullmatch(rb"\d{20}", seq_file.read_bytes())  # the counter has no stray CR/LF


def test_json_state_files_use_lf_and_utf8(tmp_path: Path):
    path = tmp_path / "state.json"
    atomic_write_json(path, {"name": "café ✓", "n": 1}, 0o600)
    raw = path.read_bytes()
    assert b"\r" not in raw and raw.endswith(b"\n")
    import json

    assert json.loads(raw.decode("utf-8")) == {"name": "café ✓", "n": 1}


# ── paths with spaces and non-ASCII characters (common in Windows profiles) ─


def test_full_capture_search_and_sync_under_a_non_ascii_path_with_spaces(tmp_path: Path):
    from napmem.memory import tools
    from napmem.sync.engine import GateDecision, pull, push
    from napmem.sync.local_store import LocalObjectStore

    allow = lambda events, read: GateDecision(True)  # noqa: E731
    a = tmp_path / "José Núñez" / "napmem a"
    b = tmp_path / "José Núñez" / "napmem b"
    rec = EventRecorder(source_harness="openhands", session_id="s", home=a)
    rec.record(EventType.MESSAGE_USER, payload={"text": "café résumé naïve"}, large_payload="tool output ünïcode ✓")
    rec.close()
    recover_orphaned_segments(events_root(a), rec.device_id)  # what `napmem sync push` does first

    remote = LocalObjectStore(tmp_path / "remote ünï")
    assert push(a, remote, allow).ok
    report = pull(b, remote)
    assert report.ok and report.events_imported == 1 and report.artifacts_downloaded == 1, report
    assert tools.search_evidence("résumé", home=b)["count"] == 1
    assert tools.search_evidence("ünïcode", home=b)["count"] == 1


# ── the host-shell escape works with the platform's own shell ───────────────


def test_host_shell_command_runs_with_the_platform_shell(tmp_path: Path, capsys):
    from napmem.cli.main import _run_host_command

    _run_host_command("echo portable-shell-ok", cwd=tmp_path)
    assert "portable-shell-ok" in capsys.readouterr().out


# ── first run: concurrent processes must agree on ONE device identity ───────


def test_concurrent_first_run_creates_exactly_one_device_identity(tmp_path: Path):
    """Regression: N processes starting at once on a fresh home each minted their
    own device id and the last write won, splitting one installation's events
    across several devices."""
    from napmem.device import get_or_create_device_identity

    home = tmp_path / "home"
    code = """
        import sys
        from pathlib import Path
        from napmem.device import get_or_create_device_identity
        print(get_or_create_device_identity(Path(sys.argv[1])).device_id)
    """
    procs = [_spawn(code, str(home)) for _ in range(6)]
    ids = []
    for p in procs:
        out, err = p.communicate(timeout=120)
        assert p.returncode == 0, err
        ids.append(out.strip())
    assert len(set(ids)) == 1, ids
    assert get_or_create_device_identity(home).device_id == ids[0]
    assert not list(home.glob(".device.json.new-*"))  # no temp files left behind


def test_concurrent_first_run_in_threads_also_agrees(tmp_path: Path):
    from concurrent.futures import ThreadPoolExecutor

    from napmem.device import get_or_create_device_identity

    home = tmp_path / "home"
    with ThreadPoolExecutor(max_workers=16) as pool:
        ids = list(pool.map(lambda _: get_or_create_device_identity(home).device_id, range(32)))
    assert len(set(ids)) == 1


# ── `napmem doctor` platform checks ─────────────────────────────────────────


def test_home_boundary_warning_detects_a_home_shared_across_windows_and_wsl():
    from napmem.osutil import home_boundary_warning

    assert "Windows drive" in home_boundary_warning(Path("/mnt/c/Users/x/.napmem"), wsl=True, windows=False)
    assert "Windows drive" in home_boundary_warning(Path("/mnt/D/data/napmem"), wsl=True, windows=False)
    assert "WSL's filesystem" in home_boundary_warning(Path("//wsl$/Ubuntu/home/x/.napmem"), wsl=False, windows=True)
    assert "WSL's filesystem" in home_boundary_warning(Path("\\\\wsl.localhost\\Ubuntu\\home\\x"), wsl=False, windows=True)
    # not a problem: each side using its own filesystem
    assert home_boundary_warning(Path("/home/x/.napmem"), wsl=True, windows=False) is None
    assert home_boundary_warning(Path("C:/Users/x/.napmem"), wsl=False, windows=True) is None
    assert home_boundary_warning(Path("/mnt/c/Users/x/.napmem"), wsl=False, windows=False) is None  # plain Linux


def test_platform_self_checks_pass_here(tmp_path: Path):
    from napmem.osutil import check_fts5, check_locking, describe_platform

    assert check_locking(tmp_path) == (True, "ok")
    assert not list(tmp_path.glob(".lockcheck-*"))
    assert check_fts5()[0] is True
    assert "Python" in describe_platform()


def test_doctor_reports_platform_locking_and_search(napmem_home: Path):
    from typer.testing import CliRunner

    from napmem.cli.main import app

    out = CliRunner().invoke(app, ["doctor"], env={"NAPMEM_HOME": str(napmem_home)})
    assert out.exit_code == 0, out.output
    assert "platform:" in out.output and "locking: ok" in out.output and "FTS5): ok" in out.output


# ── Windows transient-error handling (simulated: runs on every platform) ────


def test_create_only_publish_treats_a_windows_permission_error_correctly(tmp_path: Path, monkeypatch):
    from napmem import osutil

    class FakeOs:
        """Proxy so only osutil sees the failing rename (not pytest, not the interpreter)."""

        def __init__(self, rename):
            self.rename = rename

        def __getattr__(self, name):
            return getattr(os, name)

    monkeypatch.setattr(osutil, "IS_WINDOWS", True)
    monkeypatch.setattr(osutil, "_REPLACE_DELAY", 0)
    tmp, target = tmp_path / "t.tmp", tmp_path / "t.json"
    tmp.write_text("x", encoding="utf-8")

    # 1) rename fails with PermissionError because the target now exists: that is
    #    "someone else won", i.e. FileExistsError, not a crash.
    target.write_text("winner", encoding="utf-8")

    def denied(src, dst):
        raise PermissionError("WinError 5")

    monkeypatch.setattr(osutil, "os", FakeOs(denied))
    with pytest.raises(FileExistsError):
        osutil.publish_create_only(tmp, target)
    target.unlink()

    # 2) a transient PermissionError with no target is retried, then succeeds.
    calls = {"n": 0}

    def flaky(src, dst):
        calls["n"] += 1
        if calls["n"] < 3:
            raise PermissionError("WinError 32: held by a scanner")
        os.rename(src, dst)

    monkeypatch.setattr(osutil, "os", FakeOs(flaky))
    osutil.publish_create_only(tmp, target)
    assert calls["n"] == 3 and target.read_text(encoding="utf-8") == "x"

    # 3) a persistent PermissionError with no target is surfaced, not swallowed.
    tmp.write_text("y", encoding="utf-8")
    target.unlink()
    monkeypatch.setattr(osutil, "os", FakeOs(denied))
    with pytest.raises(PermissionError):
        osutil.publish_create_only(tmp, target)


def test_unlink_quiet_never_raises(tmp_path: Path):
    from napmem.osutil import unlink_quiet

    unlink_quiet(tmp_path / "missing")  # no error
    f = tmp_path / "f"
    f.write_text("x", encoding="utf-8")
    unlink_quiet(f)
    assert not f.exists()


# ── console/redirect encodings must never crash a command ───────────────────


def test_configure_stdio_never_raises_on_odd_streams(monkeypatch):
    import io

    from napmem import osutil

    class NoReconfigure:
        pass

    class Refuses:
        def isatty(self):
            return False

        def reconfigure(self, **kw):
            raise ValueError("cannot reconfigure")

    monkeypatch.setattr(osutil.sys, "stdout", NoReconfigure())
    monkeypatch.setattr(osutil.sys, "stderr", Refuses())
    osutil.configure_stdio()  # must not raise

    buf = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
    monkeypatch.setattr(osutil.sys, "stdout", buf)
    monkeypatch.setattr(osutil.sys, "stderr", buf)
    osutil.configure_stdio()
    print("日本語 ✓", file=buf)  # would raise UnicodeEncodeError if still strict cp1252
    buf.flush()


def test_cli_does_not_crash_when_stdout_is_redirected_with_a_narrow_encoding(tmp_path: Path):
    """Regression: on Windows `napmem memory search` exited 1 (UnicodeEncodeError) for
    text outside cp1252 whenever output was piped."""
    home = tmp_path / "home"
    rec = EventRecorder(source_harness="openhands", session_id="s", home=home)
    ev = rec.record(EventType.MESSAGE_USER, payload={"text": "cafe naïve 日本語 ✓ résumé"})
    rec.close()

    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONIOENCODING", "PYTHONUTF8")}
    env.update({"NAPMEM_HOME": str(home), "PYTHONPATH": str(SRC), "OPENHANDS_SUPPRESS_BANNER": "1"})
    if not IS_WINDOWS:
        env["PYTHONIOENCODING"] = "cp1252"  # simulate the narrow Windows default
    for args in (["memory", "search", "naïve"], ["memory", "search", "naïve", "--json"]):
        r = subprocess.run([sys.executable, "-m", "napmem.cli.main", *args], capture_output=True, env=env)
        assert r.returncode == 0, r.stderr.decode("utf-8", "replace")
        assert ev.event_id.encode() in r.stdout
        if IS_WINDOWS and "--json" in args:
            assert "日本語" in r.stdout.decode("utf-8")  # redirected Windows output is UTF-8


def test_read_text_shared_retries_transient_windows_permission_errors(tmp_path: Path, monkeypatch):
    """Observed on native Windows: reading a file at the instant another process
    renames it into place raised PermissionError. The retry is Windows-only; on
    POSIX the first error is raised unchanged."""
    from napmem import osutil

    path = tmp_path / "shared.json"
    path.write_text('{"ok": true}', encoding="utf-8")

    class Flaky(type(path)):
        failures = 3

        def read_text(self, encoding=None, errors=None, newline=None):
            if Flaky.failures > 0:
                Flaky.failures -= 1
                raise PermissionError(13, "Permission denied (renamed into place)")
            return super().read_text(encoding=encoding)

    monkeypatch.setattr(osutil, "_REPLACE_DELAY", 0)

    monkeypatch.setattr(osutil, "IS_WINDOWS", True)
    assert osutil.read_text_shared(Flaky(path)) == '{"ok": true}'  # retried through 3 failures

    Flaky.failures = 10_000  # persistent: must surface, not hang or swallow
    with pytest.raises(PermissionError):
        osutil.read_text_shared(Flaky(path))

    monkeypatch.setattr(osutil, "IS_WINDOWS", False)
    Flaky.failures = 1  # POSIX: no retry, the first error is the answer
    with pytest.raises(PermissionError):
        osutil.read_text_shared(Flaky(path))
