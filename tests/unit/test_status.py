from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from napmem import status as S
from napmem.cli.main import app
from napmem.datasets.policy import DatasetPolicy, save_policy
from napmem.events.envelope import EventType, TrainingEligibility

from tests.unit.dataset_helpers import Builder

runner = CliRunner()
ELIGIBLE = TrainingEligibility.ELIGIBLE


def seed(home: Path, *, eligible: bool, rate: bool = True) -> Builder:
    b = Builder(home)
    kw = {} if eligible else {"eligible": TrainingEligibility.UNKNOWN}
    b.ev(EventType.SESSION_STARTED, "S1", **kw)
    b.model(**kw)
    b.msg("user", "how do I reverse a list?", **kw)
    first = b.finish("use list.reverse()", **kw)
    b.msg("user", "and sort descending?", **kw)
    second = b.finish("sorted(xs, reverse=True)", **kw)
    if rate:
        b.rate(second, 5)
        b.rate(first, 1)
        b.correct(first, "use reversed(xs) when you need a copy")
    b.flush()
    return b


def test_status_of_an_empty_home_points_at_capturing(napmem_home: Path):
    r = S.collect(napmem_home)
    assert r["capture"]["sessions"] == 0 and r["next_steps"][0].startswith("Capture some work")
    assert "napmem chat" in S.render(r)


def test_status_counts_capture_and_feedback(napmem_home: Path):
    seed(napmem_home, eligible=True)
    r = S.collect(napmem_home)
    assert r["capture"]["sessions"] == 1 and r["capture"]["assistant_answers"] == 2
    fb = r["feedback"]
    assert (fb["rated_good"], fb["rated_bad"], fb["corrections"], fb["explicit_total"]) == (1, 1, 1, 3)
    text = S.render(r)
    assert "2 assistant answer(s)" in text and "1 good, 1 bad" in text


def test_dry_run_reports_examples_without_writing_anything(napmem_home: Path):
    seed(napmem_home, eligible=True)
    save_policy(DatasetPolicy(allowed_providers=("deepseek",)), napmem_home)
    before = sorted(str(p.relative_to(napmem_home)) for p in napmem_home.rglob("*") if p.is_file())
    ds = S.collect(napmem_home)["dataset"]
    after = sorted(str(p.relative_to(napmem_home)) for p in napmem_home.rglob("*") if p.is_file())
    assert ds["examples"] >= 1 and ds["train"] + ds["eval"] == ds["examples"]
    assert before == after, "status must be read-only (no split ledger, no datasets, no files)"


def test_unrated_or_unopted_data_gives_actionable_next_steps(napmem_home: Path):
    seed(napmem_home, eligible=False, rate=False)
    r = S.collect(napmem_home)
    steps = " ".join(r["next_steps"])
    assert "/good or /bad" in steps                     # nothing rated yet
    assert r["dataset"]["examples"] == 0


def test_status_cli_text_and_json(napmem_home: Path):
    seed(napmem_home, eligible=True)
    res = runner.invoke(app, ["status"])
    assert res.exit_code == 0, res.output
    assert "CAPTURE" in res.output and "NEXT" in res.output and "nothing is trained yet" in res.output
    js = runner.invoke(app, ["status", "--json"])
    assert js.exit_code == 0, js.output
    data = json.loads(js.output)
    assert data["capture"]["sessions"] == 1 and isinstance(data["readiness"], list) and data["next_steps"]


def test_feedback_given_through_chat_signals_shows_up_in_status(napmem_home: Path):
    """The whole loop with the real recorder: capture -> /good, /correct -> status counts it."""
    from napmem import chat_signals as C
    from napmem.recorder import EventRecorder

    rec = EventRecorder(source_harness="openhands", session_id="live", home=napmem_home)
    rec.record(EventType.SESSION_STARTED, payload={})
    rec.record(EventType.MESSAGE_USER, payload={"text": "q"})
    rec.record(EventType.TOOL_INVOKED, payload={"tool_name": "finish", "tool_call_id": "c"},
               large_payload=json.dumps({"message": "an answer", "kind": "FinishAction"}), large_payload_content_type="application/json")
    rec.close()
    assert S.collect(napmem_home)["feedback"]["explicit_total"] == 0
    assert any("/good or /bad" in s for s in S.collect(napmem_home)["next_steps"])
    assert C.rate_last(napmem_home, "live", 5).ok and C.correct_last(napmem_home, "live", "better").ok
    r = S.collect(napmem_home)
    assert (r["feedback"]["rated_good"], r["feedback"]["corrections"], r["feedback"]["explicit_total"]) == (1, 1, 2)
    assert not any("/good or /bad" in s for s in r["next_steps"])
    assert r["readiness"][0]["ok"]
