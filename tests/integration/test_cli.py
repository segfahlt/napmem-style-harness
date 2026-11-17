from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from napmem.cli.main import app
from napmem.events.envelope import EventType
from napmem.recorder import EventRecorder

runner = CliRunner()


def _seed_session(home: Path, session_id: str = "sess-cli-1") -> list[str]:
    recorder = EventRecorder(source_harness="openhands", session_id=session_id, home=home)
    ids = []
    for i, (etype, payload) in enumerate(
        [
            (EventType.SESSION_STARTED, {"model": "m"}),
            (EventType.MESSAGE_USER, {"source": "user"}),
            (EventType.TOOL_INVOKED, {"tool_name": "terminal"}),
            (EventType.TOOL_COMPLETED, {"tool_name": "terminal"}),
            (EventType.SESSION_ENDED, {"status": "ok"}),
        ]
    ):
        env = recorder.record(etype, payload=payload)
        assert env is not None
        ids.append(env.event_id)
    return ids


def test_sessions_list_shows_seeded_session(napmem_home: Path):
    _seed_session(napmem_home)
    result = runner.invoke(app, ["sessions", "list"], env={"NAPMEM_HOME": str(napmem_home)})
    assert result.exit_code == 0, result.output
    assert "sess-cli-1" in result.output
    assert "source_harness=openhands" in result.output
    assert "events=5" in result.output


def test_sessions_list_empty(napmem_home: Path):
    result = runner.invoke(app, ["sessions", "list"], env={"NAPMEM_HOME": str(napmem_home)})
    assert result.exit_code == 0
    assert "no sessions found" in result.output


def test_sessions_show_prints_ordered_timeline(napmem_home: Path):
    _seed_session(napmem_home)
    result = runner.invoke(
        app, ["sessions", "show", "sess-cli-1"], env={"NAPMEM_HOME": str(napmem_home)}
    )
    assert result.exit_code == 0, result.output
    lines = [l for l in result.output.splitlines() if l.startswith("[seq=")]
    assert len(lines) == 5
    assert "session.started" in lines[0]
    assert "session.ended" in lines[-1]


def test_sessions_show_unknown_session_errors(napmem_home: Path):
    result = runner.invoke(
        app, ["sessions", "show", "no-such-session"], env={"NAPMEM_HOME": str(napmem_home)}
    )
    assert result.exit_code != 0


def test_export_produces_valid_standalone_jsonl(napmem_home: Path, tmp_path: Path):
    _seed_session(napmem_home)
    out_file = tmp_path / "session.jsonl"
    result = runner.invoke(
        app,
        ["export", "sess-cli-1", "--out", str(out_file)],
        env={"NAPMEM_HOME": str(napmem_home)},
    )
    assert result.exit_code == 0, result.output
    assert out_file.exists()

    lines = out_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 5
    for line in lines:
        record = json.loads(line)  # must parse as standalone plain JSON
        assert "event_id" in record
        assert "integrity_hash" in record


def test_accept_command_creates_new_referencing_event(napmem_home: Path):
    ids = _seed_session(napmem_home)
    target_id = ids[2]  # tool.invoked
    result = runner.invoke(
        app, ["accept", target_id, "--note", "looks good"], env={"NAPMEM_HOME": str(napmem_home)}
    )
    assert result.exit_code == 0, result.output
    assert "patch.accepted" in result.output

    result2 = runner.invoke(app, ["sessions", "list"], env={"NAPMEM_HOME": str(napmem_home)})
    # two sessions now: the original seeded one, plus the one-shot annotation session
    assert result2.output.count("source_harness=") == 2


def test_rate_requires_score_via_cli(napmem_home: Path):
    ids = _seed_session(napmem_home)
    result = runner.invoke(app, ["rate", ids[0]], env={"NAPMEM_HOME": str(napmem_home)})
    assert result.exit_code != 0


def test_doctor_reports_device_and_segments(napmem_home: Path):
    _seed_session(napmem_home)
    result = runner.invoke(app, ["doctor"], env={"NAPMEM_HOME": str(napmem_home)})
    assert result.exit_code == 0, result.output
    assert "device_id:" in result.output
    assert "segment files for this device: 1" in result.output


def test_doctor_recovers_orphaned_segment(napmem_home: Path):
    _seed_session(napmem_home)
    # No orphan yet (segment store still "active" only in-process memory,
    # which no longer exists once _seed_session's recorder goes out of
    # scope) -- doctor's own recover_orphaned_segments should find and
    # finalize the leftover .part from the seeding run.
    result = runner.invoke(app, ["doctor"], env={"NAPMEM_HOME": str(napmem_home)})
    assert result.exit_code == 0, result.output
    assert "recovered 1 orphaned segment" in result.output

    # idempotent: nothing left to recover the second time
    result2 = runner.invoke(app, ["doctor"], env={"NAPMEM_HOME": str(napmem_home)})
    assert "no orphaned segments found" in result2.output
