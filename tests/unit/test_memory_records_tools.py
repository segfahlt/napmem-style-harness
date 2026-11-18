from __future__ import annotations

import json
import re
from pathlib import Path

from typer.testing import CliRunner

from napmem.cli.main import app
from napmem.derived.query import iter_all_derived
from napmem.events.envelope import DataClassification, EventType
from napmem.memory import records as R
from napmem.memory import tools
from napmem.recorder import EventRecorder

U = R.scope_user()


def ev(home: Path, session="s1", classification=DataClassification.UNCLASSIFIED):
    rec = EventRecorder(source_harness="openhands", session_id=session, home=home)
    e = rec.record(EventType.MESSAGE_USER, payload={"text": "evidence"}, classification=classification)
    rec.close()
    return e


def snapshot(home: Path):
    return {r.derived_id: r.integrity_hash for r in iter_all_derived(home)}


def test_read_tools_return_records_profiles_and_topics_and_write_nothing(napmem_home: Path):
    e = ev(napmem_home)
    R.propose_record(napmem_home, "we use pytest", "fact", U, [e.event_id], topic="testing")
    R.propose_record(napmem_home, "Always run linters", "instruction", U, [e.event_id], key="lint")
    R.propose_record(napmem_home, "Linting is optional", "instruction", U, [e.event_id], statement="inferred", key="lint")
    R.propose_record(napmem_home, "uses django", "fact", R.scope_repo("acme", "w"), [e.event_id])
    before = snapshot(napmem_home)

    recs = tools.list_memory_records(scope=U, home=napmem_home)
    assert recs["total"] == 3 and {r["text"] for r in recs["records"]} == {"we use pytest", "Always run linters", "Linting is optional"}
    assert all(r["evidence"] == [e.event_id] for r in recs["records"])
    assert tools.list_memory_records(record_type="fact", limit=1, home=napmem_home)["count"] == 1
    prof = tools.get_profile(U, home=napmem_home)["profile"]
    assert len(prof["entries"]) == 3 and len(prof["contradictions"]) == 1
    assert tools.list_topics(home=napmem_home)["topics"] == [{"topic": "testing", "current_records": 1}]
    track = tools.read_topic("testing", home=napmem_home)["track"]
    assert [t["text"] for t in track["timeline"]] == ["we use pytest"]
    assert snapshot(napmem_home) == before                                  # computing a profile/track persisted nothing

    assert "error" in tools.get_profile("galaxy", home=napmem_home)
    assert "error" in tools.read_topic("none", home=napmem_home) and "error" in tools.read_topic(" ", home=napmem_home)
    assert "error" in tools.list_memory_records(scope="nope", home=napmem_home)
    assert "error" in tools.list_memory_records(record_type="nope", home=napmem_home)


def test_sensitive_records_are_hidden_from_every_read_tool(napmem_home: Path):
    ok, secret = ev(napmem_home, "s1"), ev(napmem_home, "s2", DataClassification.SENSITIVE)
    R.propose_record(napmem_home, "ordinary fact", "fact", U, [ok.event_id], topic="t")
    R.propose_record(napmem_home, "diagnosis details", "fact", U, [secret.event_id], topic="t")     # inherits 'sensitive'
    for result in (tools.list_memory_records(home=napmem_home), tools.get_profile(U, home=napmem_home),
                   tools.read_topic("t", home=napmem_home), tools.list_topics(home=napmem_home)):
        assert "diagnosis" not in json.dumps(result)
    assert tools.list_topics(home=napmem_home)["topics"] == [{"topic": "t", "current_records": 1}]
    shown = tools.list_memory_records(include_sensitive=True, home=napmem_home)
    assert "diagnosis details" in json.dumps(shown)


def test_new_tools_scrub_their_output(napmem_home: Path, monkeypatch):
    import napmem.events.scrubber as scrubber

    e = ev(napmem_home)
    R.propose_record(napmem_home, "the codename is ZEBRA-7", "fact", U, [e.event_id])
    monkeypatch.setattr(scrubber, "_PATTERNS", [*scrubber._PATTERNS, ("codename", re.compile(r"ZEBRA-\d"))])
    out = json.dumps(tools.list_memory_records(home=napmem_home)) + json.dumps(tools.get_profile(U, home=napmem_home))
    assert "ZEBRA" not in out and "[REDACTED:codename]" in out


def run(home: Path, *args: str):
    return CliRunner().invoke(app, list(args), env={"NAPMEM_HOME": str(home)})


def test_cli_memory_records_flow(napmem_home: Path):
    e = ev(napmem_home)
    stored = run(napmem_home, "memory", "remember", "we deploy on fridays", "--evidence", e.event_id, "--topic", "release")
    assert stored.exit_code == 0 and stored.output.startswith("store")
    assert run(napmem_home, "memory", "remember", "WE DEPLOY on fridays", "--evidence", e.event_id).output.startswith("skip_duplicate")
    a = run(napmem_home, "memory", "remember", "Always lint", "--type", "instruction", "--key", "lint", "--evidence", e.event_id)
    assert a.exit_code == 0
    clash = run(napmem_home, "memory", "remember", "Linting optional", "--type", "instruction", "--key", "lint", "--inferred", "--evidence", e.event_id)
    assert clash.output.startswith("contradict") and "both records remain current" in clash.output
    assert "Linting optional" in run(napmem_home, "memory", "contradictions").output
    loser = next(r for r in R.current_records(napmem_home) if r.text == "Linting optional")
    assert run(napmem_home, "memory", "retire", loser.derived_id, "--reason", "confirmed required").exit_code == 0
    assert "no unresolved" in run(napmem_home, "memory", "contradictions").output
    listed = run(napmem_home, "memory", "records", "--scope", "user")
    assert "we deploy on fridays" in listed.output and "Linting optional" not in listed.output

    prof = run(napmem_home, "memory", "profile", "user", "--save")
    assert prof.exit_code == 0 and "saved new version" in prof.output and "[instruction/explicit] Always lint" in prof.output
    assert "unchanged" in run(napmem_home, "memory", "profile", "user", "--save").output
    assert "release  (1 current record(s))" in run(napmem_home, "memory", "topics").output
    topic = run(napmem_home, "memory", "topic", "release", "--save")
    assert topic.exit_code == 0 and "we deploy on fridays" in topic.output and "current" in topic.output

    rid = R.current_records(napmem_home, scope=U)[0].derived_id
    queued = run(napmem_home, "memory", "problems", "report", rid, "--kind", "outdated", "--note", "stale")
    assert queued.exit_code == 0
    assert "outdated" in run(napmem_home, "memory", "problems", "list").output
    pid = R.list_problems(napmem_home)[0].derived_id
    assert run(napmem_home, "memory", "problems", "resolve", pid, "--resolution", "checked").exit_code == 0
    assert "no problems" in run(napmem_home, "memory", "problems", "list").output


def test_cli_rejects_bad_input(napmem_home: Path):
    e = ev(napmem_home)
    assert run(napmem_home, "memory", "remember", "x", "--evidence", "01NOPE").exit_code == 1
    assert run(napmem_home, "memory", "remember", "x", "--scope", "everywhere", "--evidence", e.event_id).exit_code == 1
    assert run(napmem_home, "memory", "remember", "x").exit_code != 0                         # evidence is required
    assert run(napmem_home, "memory", "profile", "galaxy").exit_code == 1
    assert run(napmem_home, "memory", "topic", "none").exit_code == 1
    assert run(napmem_home, "memory", "retire", "nope", "--reason", "x").exit_code == 1
    assert run(napmem_home, "memory", "problems", "report", "nope", "--kind", "wrong").exit_code == 1
