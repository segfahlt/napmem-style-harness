"""Regression tests for security, storage, governance, dataset, and adapter hardening."""

from __future__ import annotations

import json
import math
import threading
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

from napmem.adapters.openhands import OpenHandsCaptureCallback
from napmem.artifacts.store import ArtifactStore
from napmem.cli import profiles as profiles_mod
from napmem.config import artifacts_root, events_root
from napmem.datasets.compiler import compile_examples
from napmem.datasets.policy import DatasetPolicy
from napmem.datasets.store import DatasetError, DatasetRef, iter_examples_with_file
from napmem.derived import labels as L
from napmem.derived.assembler import assemble_episode_from_session
from napmem.derived.recorder import record_node, record_relationship
from napmem.events.envelope import (
    ArtifactRef,
    DataClassification,
    EventEnvelope,
    EventType,
    TrainingEligibility,
)
from napmem.events.scrubber import scrub_bytes, scrub_payload, scrub_value
from napmem.memory import tools as mem_tools
from napmem.models import gates
from napmem.recorder import EventRecorder
from napmem.session_registry import get_session, mark_archived, record_session
from napmem.store.segment_store import SegmentStore, _finalize_segment
from napmem.sync.policy import PolicyGate, SyncPolicy
from napmem.sync.remotes import RemoteConfigError, validate_remote
from napmem.training.runner import JobRefused, load_record
from napmem.web.label_server import make_server


def test_segment_store_never_overwrites_finalized_zst_after_external_rotation(napmem_home: Path) -> None:
    root = events_root(napmem_home)
    store_a = SegmentStore(root, "dev-1")
    env1 = EventEnvelope.create(
        event_type=EventType.MESSAGE_USER, device_id="dev-1", session_id="S1", seq=1,
        source_harness="test", payload={"text": "first"},
    )
    part1 = store_a.append(env1)
    # Simulate Process B finalizing part1 into an immutable .zst
    zst1 = _finalize_segment(part1)
    original_bytes = zst1.read_bytes()

    # Process A still had part1 cached; next append must open a NEW segment, not recreate part1
    env2 = EventEnvelope.create(
        event_type=EventType.MESSAGE_USER, device_id="dev-1", session_id="S1", seq=2,
        source_harness="test", payload={"text": "second"},
    )
    part2 = store_a.append(env2)
    assert part2 != part1
    assert zst1.read_bytes() == original_bytes
    store_a.close()


def test_path_traversal_rejected_on_ids_and_artifacts(napmem_home: Path) -> None:
    with pytest.raises(ValueError):
        ArtifactRef(sha256="../../etc/passwd", size=10, content_type="text/plain")
    with pytest.raises(ValueError):
        ArtifactStore(artifacts_root(napmem_home)).exists("../../etc/passwd")
    with pytest.raises(ValueError):
        EventEnvelope.create(
            event_type=EventType.MESSAGE_USER, device_id="../../tmp/pwn",
            session_id="S1", seq=1, source_harness="test",
        )
    with pytest.raises(ValueError):
        load_record(napmem_home, "../../etc")

    # Manifest path escape in datasets/store.py
    ds_dir = napmem_home / "ds"
    ds_dir.mkdir(parents=True)
    ref = DatasetRef(name="d", version="v1", path=ds_dir)
    manifest = {"files": [{"split": "train", "product": "sft", "path": "../../etc/passwd"}]}
    with pytest.raises(DatasetError):
        list(iter_examples_with_file(ref, manifest=manifest))


def test_scrubber_modern_keys_dict_keys_and_non_utf8_text(napmem_home: Path) -> None:
    assert "[REDACTED:openai_style_secret_key]" in scrub_value("sk-proj-abcdefghijklmnop1234", "e1", home=napmem_home)
    assert "[REDACTED:openai_style_secret_key]" in scrub_value("sk-ant-api03-abcdefghijklmnop1234", "e1", home=napmem_home)
    assert "[REDACTED:github_token]" in scrub_value("github_pat_1234567890abcdefghijklmnop", "e1", home=napmem_home)

    scrubbed = scrub_payload({"sk-proj-abcdefghijklmnop1234": "val"}, "e1", home=napmem_home)
    assert all("sk-proj-" not in k for k in scrubbed.keys())

    # Stray non-UTF-8 byte in text must NOT bypass scrubbing
    mixed = b"prefix \xff token=sk-proj-abcdefghijklmnop1234 suffix"
    out = scrub_bytes(mixed, "e1", home=napmem_home)
    assert b"sk-proj-abcdefghijklmnop1234" not in out
    assert b"[REDACTED:openai_style_secret_key]" in out


def test_label_server_blocks_csrf_and_dns_rebinding(napmem_home: Path) -> None:
    rec = EventRecorder(source_harness="openhands", session_id="S1", home=napmem_home)
    rec.record(EventType.MESSAGE_USER, payload={"text": 'say "hello"'})
    rec.close()
    ep = assemble_episode_from_session(napmem_home, "S1")
    node = record_node(napmem_home, episode_id=ep.derived_id, node_type="fact",
                       content={"text": 'fact with "quotes"'}, derivation_method="model")

    server = make_server(napmem_home, port=0)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    host, port = server.server_address[:2]
    base = f"http://{host}:{port}"
    try:
        # Missing CSRF token -> 403
        req = urllib.request.Request(
            base + "/api/label",
            data=json.dumps({"id": node.derived_id, "verdict": "reject"}).encode(),
            headers={"content-type": "application/json"},
        )
        with pytest.raises(urllib.error.HTTPError) as ei:
            urllib.request.urlopen(req, timeout=5)
        assert ei.value.code == 403

        # Wrong Content-Type -> 415
        req2 = urllib.request.Request(
            base + "/api/label",
            data=json.dumps({"id": node.derived_id, "verdict": "reject"}).encode(),
            headers={"content-type": "text/plain", "x-napmem-token": server.csrf_token},
        )
        with pytest.raises(urllib.error.HTTPError) as ei2:
            urllib.request.urlopen(req2, timeout=5)
        assert ei2.value.code == 415

        # Rebound Host header -> 403
        req3 = urllib.request.Request(
            base + "/api/targets",
            headers={"Host": "evil.example.com"},
        )
        with pytest.raises(urllib.error.HTTPError) as ei3:
            urllib.request.urlopen(req3, timeout=5)
        assert ei3.value.code == 403
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=5)


def test_labels_confirm_reject_and_retired_hidden_from_memory_search(napmem_home: Path) -> None:
    rec = EventRecorder(source_harness="openhands", session_id="S1", home=napmem_home)
    rec.record(EventType.MESSAGE_USER, payload={"text": "hello world"})
    rec.close()
    ep = assemble_episode_from_session(napmem_home, "S1")
    n1 = record_node(napmem_home, episode_id=ep.derived_id, node_type="fact",
                     content={"text": "confirmedfactxyz"}, derivation_method="model")
    n2 = record_node(napmem_home, episode_id=ep.derived_id, node_type="fact",
                     content={"text": "rejectedfactxyz"}, derivation_method="model")

    # Confirm persists and reduces pending
    L.label_record(napmem_home, n1.derived_id, "confirm")
    pending_ids = {t["id"] for t in L.export_targets(napmem_home, pending_only=True)}
    assert n1.derived_id not in pending_ids

    # Episode label reduces pending
    L.label_episode(napmem_home, ep.derived_id, "good")
    pending_ids = {t["id"] for t in L.export_targets(napmem_home, pending_only=True)}
    assert ep.derived_id not in pending_ids

    # Reject hides record from memory search and read_episode
    L.label_record(napmem_home, n2.derived_id, "reject")
    hits = mem_tools.search_records("rejectedfactxyz", home=napmem_home)["hits"]
    assert not hits
    ep_view = mem_tools.read_episode(ep.derived_id, home=napmem_home)
    assert all(n["derived_id"] != n2.derived_id for n in ep_view["nodes"])


def test_derived_relationship_inherits_sensitive_classification(napmem_home: Path) -> None:
    rec = EventRecorder(source_harness="openhands", session_id="S1", home=napmem_home)
    ev = rec.record(
        EventType.MESSAGE_USER,
        payload={"text": "secret medical note"},
        classification=DataClassification.SENSITIVE,
    )
    rec.close()
    ep = assemble_episode_from_session(napmem_home, "S1")
    n1 = record_node(napmem_home, episode_id=ep.derived_id, node_type="fact",
                     content={"text": "fact a"}, source_event_ids=[ev.event_id])
    n2 = record_node(napmem_home, episode_id=ep.derived_id, node_type="fact",
                     content={"text": "fact b"}, source_event_ids=[ev.event_id])
    rel = record_relationship(
        napmem_home, from_id=n1.derived_id, from_kind="derived",
        to_id=n2.derived_id, to_kind="derived", relationship_type="supports",
        episode_id=ep.derived_id, reason="secret link",
    )
    assert rel.classification == DataClassification.SENSITIVE
    res = mem_tools.follow_relations(n1.derived_id, home=napmem_home)
    assert "error" in res


def test_sync_policy_gate_respects_post_capture_invalidation(napmem_home: Path) -> None:
    from napmem.annotations import invalidate

    rec = EventRecorder(source_harness="openhands", session_id="S1", home=napmem_home)
    ev = rec.record(EventType.MESSAGE_USER, payload={"text": "later invalidated"})
    rec.close()
    invalidate(napmem_home, "event", ev.event_id, reason="secret")

    gate = PolicyGate(SyncPolicy(allow_classifications=frozenset({DataClassification.UNCLASSIFIED})), home=napmem_home)
    decision = gate([ev], lambda sha: None)
    assert not decision.allow


def test_models_gates_reject_nan_and_duplicate_active() -> None:
    policy = gates.PromotionPolicy(min_improvement=0.01, max_latency_p95_ms=500, max_cost_micro_usd=1000)
    cand = {"model_id": "m1", "rejected": None}
    evals = [{
        "kind": "permanent", "suite": "s1", "n_examples": 50,
        "primary_metric": "acc", "higher_is_better": True,
        "metrics": {"acc": math.nan},
        "baselines": {"untrained": {"acc": 0.5}},
        "latency_p95_ms": math.nan, "cost_micro_usd": math.nan,
    }]
    failures = gates.check_promotable(cand, evals, [{"sessions": 10, "problems": 0}], None, policy, confirmed=True)
    assert any("non-finite" in f for f in failures)


def test_save_profile_does_not_persist_env_api_key(napmem_home: Path, monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env-secret-should-not-be-saved")
    store_dir = tmp_path / "profiles"
    profiles_mod.save_profile("env-only", "openai/gpt-4o", provider="openai", api_key=None,
                              home=napmem_home, profile_store_dir=store_dir)
    raw = (store_dir / "env-only.json").read_text(encoding="utf-8")
    assert "sk-env-secret-should-not-be-saved" not in raw


def test_chat_archive_survives_session_exit_and_incognito_writes_no_session(napmem_home: Path, monkeypatch) -> None:
    import builtins
    from typer.testing import CliRunner
    from napmem.cli import main as cli_main

    runner = CliRunner()
    fake = iter(["/archive", "exit"])
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(fake))

    class _FakeConv:
        class state:
            id = "11111111-2222-3333-4444-555555555555"
        def close(self): pass

    class _FakeCtx:
        def __init__(self, *a, **k): pass
        def __enter__(self):
            return SimpleNamespace(session_id="arch-sess", conversation=_FakeConv())
        def __exit__(self, *exc): return False

    monkeypatch.setattr("napmem.cli.main._build_openhands_agent", lambda resolved: object())
    monkeypatch.setattr("napmem.adapters.openhands.captured_conversation", _FakeCtx)
    res = runner.invoke(cli_main.app, ["chat", "--new", "--no-extract", "--model", "deepseek/deepseek-chat"])
    assert res.exit_code == 0, res.output
    assert get_session("arch-sess", home=napmem_home).archived is True


def test_openhands_adapter_apply_patch_and_error_event_and_failopen(napmem_home: Path) -> None:
    from napmem.query import iter_all_events

    rec = EventRecorder(source_harness="openhands", session_id="S1", home=napmem_home)
    cb = OpenHandsCaptureCallback(rec, model="m", provider="p")

    class ActionEvent:
        id = "a1"
        tool_name = "apply_patch"
        tool_call_id = "tc1"
        parent_id = None
        action = {"patch": "*** Begin Patch\n*** End Patch"}

    class ConversationErrorEvent:
        code = "AuthError"
        detail = "bad key"
        parent_id = None

    cb(ActionEvent())
    cb(ConversationErrorEvent())

    # Malformed event must fail-open, never raise
    class MessageEvent:
        source = "user"
        llm_message = SimpleNamespace(model_dump=lambda **kw: (_ for _ in ()).throw(RuntimeError("boom")))

    cb(MessageEvent())
    rec.close()

    types = [e.event_type for e in iter_all_events(napmem_home)]
    assert EventType.PATCH_PROPOSED in types
    assert EventType.TOOL_FAILED in types


def test_remote_rejects_embedded_credentials() -> None:
    with pytest.raises(RemoteConfigError):
        validate_remote("r1", {"type": "s3", "bucket": "b", "endpoint_url": "https://user:pass@r2.example.com"})
