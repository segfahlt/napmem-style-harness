"""Tests for napmem.web.label_server -- the local labelling page (no browser)."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

import pytest

from napmem.derived.assembler import assemble_episode_from_session
from napmem.derived.recorder import record_node
from napmem.events.envelope import EventType
from napmem.recorder import EventRecorder
from napmem.web.label_server import make_server


@pytest.fixture
def served(napmem_home: Path):
    rec = EventRecorder(source_harness="openhands", session_id="S1", home=napmem_home)
    rec.record(EventType.MESSAGE_USER, payload={"text": "hi"})
    ep = assemble_episode_from_session(napmem_home, "S1")
    record_node(napmem_home, episode_id=ep.derived_id, node_type="fact",
                content={"text": "a fact to label"}, derivation_method="model")
    server = make_server(napmem_home, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    base = f"http://{host}:{port}"
    try:
        yield base, napmem_home
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _get(url: str) -> str:
    with urllib.request.urlopen(url, timeout=5) as r:
        return r.read().decode("utf-8")


def _post(url: str, obj: dict) -> dict:
    data = json.dumps(obj).encode()
    req = urllib.request.Request(url, data=data, headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read())


def test_page_served(served):
    base, _ = served
    html = _get(base + "/")
    assert "<title>napmem" in html and "/api/label" in html


def test_targets_and_summary(served):
    base, _ = served
    targets = json.loads(_get(base + "/api/targets"))["targets"]
    assert targets and all("id" in t and "kind" in t for t in targets)
    summary = json.loads(_get(base + "/api/summary"))
    assert summary["pending"] == len(targets)


def test_post_label_applies_and_reduces_pending(served):
    base, home = served
    targets = json.loads(_get(base + "/api/targets"))["targets"]
    node = next(t for t in targets if t["kind"] == "node")
    before = json.loads(_get(base + "/api/summary"))["pending"]
    res = _post(base + "/api/label", {"id": node["id"], "verdict": "reject"})
    assert res["ok"] is True
    after = json.loads(_get(base + "/api/summary"))["pending"]
    assert after == before - 1


def test_post_label_unknown_id_is_404(served):
    base, _ = served
    with pytest.raises(urllib.error.HTTPError) as ei:
        _post(base + "/api/label", {"id": "nope", "verdict": "reject"})
    assert ei.value.code == 404
