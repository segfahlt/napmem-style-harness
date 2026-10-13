from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from typer.testing import CliRunner

from napmem.cli.main import app
from napmem.events.envelope import EventEnvelope, EventType
from napmem.query import iter_all_events
from napmem.recorder import EventRecorder

runner = CliRunner()


def _bundle(path: Path, envs: list[EventEnvelope], mutate=None) -> Path:
    lines = []
    for env in envs:
        record = env.model_dump(mode="json")
        if mutate:
            mutate(record)
        lines.append(json.dumps(record, sort_keys=True))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _envs(n: int = 3, device: str = "remote-dev") -> list[EventEnvelope]:
    return [
        EventEnvelope.create(
            event_id=f"01JC0000000000000000{i:06d}",
            event_type=EventType.MESSAGE_USER,
            device_id=device,
            session_id="01JC0SESSION000000000000AB",
            seq=i,
            observed_at=datetime(2026, 10, 12, 20, 0, i, tzinfo=timezone.utc),
            source_harness="cfpairagent",
            payload={"text": f"m{i}"},
        )
        for i in range(1, n + 1)
    ]


def test_import_cli_round_trip(napmem_home: Path, tmp_path: Path):
    bundle = _bundle(tmp_path / "b.jsonl", _envs())
    result = runner.invoke(app, ["import", str(bundle)], env={"NAPMEM_HOME": str(napmem_home)})
    assert result.exit_code == 0, result.output
    assert "imported 3 event(s) (0 already present)" in result.output
    assert len(list(iter_all_events(napmem_home))) == 3

    again = runner.invoke(app, ["import", str(bundle)], env={"NAPMEM_HOME": str(napmem_home)})
    assert again.exit_code == 0
    assert "imported 0 event(s) (3 already present)" in again.output


def test_import_cli_rejects_tampered_bundle_with_exit_1(napmem_home: Path, tmp_path: Path):
    def tamper(record: dict) -> None:
        if record["seq"] == 2:
            record["payload"]["text"] = "evil"

    bundle = _bundle(tmp_path / "b.jsonl", _envs(), mutate=tamper)
    result = runner.invoke(app, ["import", str(bundle)], env={"NAPMEM_HOME": str(napmem_home)})
    assert result.exit_code == 1
    assert "nothing was written" in result.output
    assert list(iter_all_events(napmem_home)) == []


def test_sessions_list_sees_imported_session(napmem_home: Path, tmp_path: Path):
    bundle = _bundle(tmp_path / "b.jsonl", _envs())
    runner.invoke(app, ["import", str(bundle)], env={"NAPMEM_HOME": str(napmem_home)})
    result = runner.invoke(app, ["sessions", "list"], env={"NAPMEM_HOME": str(napmem_home)})
    assert result.exit_code == 0, result.output
    assert "01JC0SESSION000000000000AB" in result.output
    assert "source_harness=cfpairagent" in result.output


def test_export_then_import_round_trips_between_homes(tmp_path: Path):
    src_home, dst_home = tmp_path / "src", tmp_path / "dst"
    rec = EventRecorder(source_harness="openhands", session_id="S-RT", home=src_home)
    rec.record(EventType.MESSAGE_USER, payload={"text": "hello ✓"})
    rec.record(EventType.TOOL_COMPLETED, payload={"tool": "t"}, large_payload="big output")

    out = tmp_path / "s.jsonl"
    r1 = runner.invoke(
        app,
        ["export", "S-RT", "--out", str(out), "--include-artifacts"],
        env={"NAPMEM_HOME": str(src_home)},
    )
    assert r1.exit_code == 0, r1.output

    r2 = runner.invoke(app, ["import", str(out)], env={"NAPMEM_HOME": str(dst_home)})
    assert r2.exit_code == 0, r2.output
    assert "2 event(s)" in r2.output and "1 artifact(s) written" in r2.output

    src_events = sorted((e.event_id, e.integrity_hash) for e in iter_all_events(src_home))
    dst_events = sorted((e.event_id, e.integrity_hash) for e in iter_all_events(dst_home))
    assert src_events == dst_events


def test_label_cli_records_decision_label(napmem_home: Path, tmp_path: Path):
    decision = _envs(1)[0]
    bundle = _bundle(tmp_path / "b.jsonl", [decision])
    runner.invoke(app, ["import", str(bundle)], env={"NAPMEM_HOME": str(napmem_home)})

    ok = runner.invoke(
        app,
        ["label", decision.event_id, "--expected", '{"needs_memory": true, "scope": "repository"}', "--note", "n"],
        env={"NAPMEM_HOME": str(napmem_home)},
    )
    assert ok.exit_code == 0, ok.output
    assert "decision.labeled" in ok.output

    bad = runner.invoke(
        app, ["label", decision.event_id, "--expected", "[1,2]"], env={"NAPMEM_HOME": str(napmem_home)}
    )
    assert bad.exit_code == 2
    notjson = runner.invoke(
        app, ["label", decision.event_id, "--expected", "nope"], env={"NAPMEM_HOME": str(napmem_home)}
    )
    assert notjson.exit_code == 2
