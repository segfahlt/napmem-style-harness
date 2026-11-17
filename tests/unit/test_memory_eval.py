from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from napmem.cli.main import app
from napmem.events.envelope import EventType
from napmem.memory.eval import Case, CaseFileError, evaluate_search, lexical_search, load_cases
from napmem.recorder import EventRecorder

runner = CliRunner()


def _fake(rankings: dict[str, list[str]]):
    return lambda kind, query, limit: rankings.get(query, [])[:limit]


def test_metrics_hit_recall_mrr():
    cases = [
        Case("q1", ("a",)),                 # rank 1
        Case("q2", ("x", "y")),             # y at rank 2, x missing -> recall 0.5
        Case("q3", ("z",)),                 # miss
    ]
    report = evaluate_search(cases, _fake({"q1": ["a", "b"], "q2": ["w", "y"], "q3": ["n"]}), k=2)
    assert report.total == 3 and report.hits == 2
    assert report.hit_rate == pytest.approx(2 / 3)
    assert report.recall == pytest.approx((1 + 0.5 + 0) / 3)
    assert report.mrr == pytest.approx((1 + 0.5 + 0) / 3)
    assert [m.case.query for m in report.misses] == ["q3"]


def test_k_is_a_hard_cutoff():
    report = evaluate_search([Case("q", ("t",))], _fake({"q": ["a", "b", "t"]}), k=2)
    assert report.hits == 0 and report.misses


@pytest.mark.parametrize(
    "line,msg",
    [
        ("not json", "invalid JSON"),
        ('{"expected_ids": ["a"]}', "query"),
        ('{"query": "q"}', "expected_ids"),
        ('{"query": "q", "expected_ids": []}', "expected_ids"),
        ('{"query": "q", "expected_ids": ["a"], "kind": "nope"}', "kind"),
    ],
)
def test_bad_case_files_are_rejected(tmp_path: Path, line, msg):
    f = tmp_path / "c.jsonl"
    f.write_text(line + "\n", encoding="utf-8")
    with pytest.raises(CaseFileError, match=msg):
        load_cases(f)
    f.write_text("\n", encoding="utf-8")
    with pytest.raises(CaseFileError, match="no cases"):
        load_cases(f)


def test_end_to_end_against_the_real_index_and_cli(napmem_home: Path, tmp_path: Path):
    r = EventRecorder(source_harness="openhands", session_id="s1", home=napmem_home)
    good = r.record(EventType.MESSAGE_USER, payload={"text": "migrate the database schema carefully"})
    r.record(EventType.MESSAGE_USER, payload={"text": "unrelated chatter about lunch"})
    cases = tmp_path / "cases.jsonl"
    cases.write_text(
        json.dumps({"query": "database migration", "expected_ids": [good.event_id]}) + "\n"
        + json.dumps({"query": "kubernetes", "expected_ids": [good.event_id], "note": "not in the data"}) + "\n"
    )
    report = evaluate_search(load_cases(cases), lexical_search(napmem_home), k=3)
    assert report.hits == 1 and len(report.misses) == 1

    env = {"NAPMEM_HOME": str(napmem_home)}
    out = runner.invoke(app, ["eval", "memory", str(cases), "--k", "3"], env=env)
    assert out.exit_code == 0 and "MISS 'kubernetes'" in out.output and "hit@k 50%" in out.output
    gated = runner.invoke(app, ["eval", "memory", str(cases), "--min-recall", "0.9"], env=env)
    assert gated.exit_code == 1 and "below the required" in gated.output
    as_json = runner.invoke(app, ["eval", "memory", str(cases), "--json"], env=env)
    assert json.loads(as_json.output)["misses"][0]["query"] == "kubernetes"
    assert runner.invoke(app, ["eval", "memory", str(tmp_path / "nope.jsonl")], env=env).exit_code == 1
