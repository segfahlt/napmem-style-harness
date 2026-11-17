"""Two-device simulation of Phase 2 sync against the local object store.

Two independent NAPMEM homes (two device identities) share one "remote".
Covers: idempotent upload, offline recovery, dedup, corruption detection,
deterministic union, fail-closed gate.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import zstandard

from napmem.config import events_root, sync_state_file
from napmem.device import get_or_create_device_identity
from napmem.events.envelope import EventEnvelope, EventType
from napmem.query import iter_all_events
from napmem.recorder import EventRecorder
from napmem.store.segment_store import _finalize_segment
from napmem.sync.engine import GateDecision, artifact_key, pull, push
from napmem.sync.local_store import LocalObjectStore
from napmem.sync.object_store import ObjectInfo, ObjectStoreError

ALLOW = lambda events, read: GateDecision(True)  # noqa: E731
DENY = lambda events, read: GateDecision(False, "policy says no")  # noqa: E731


class Device:
    """One simulated installation: its own home and device id."""

    def __init__(self, tmp_path: Path, name: str):
        self.home = tmp_path / name
        self.device_id = get_or_create_device_identity(self.home).device_id

    def capture(self, session: str, n: int = 3, artifact: str | None = None, close: bool = True):
        rec = EventRecorder(source_harness="openhands", session_id=session, home=self.home)
        for i in range(n):
            rec.record(EventType.MESSAGE_USER, payload={"text": f"{self.device_id[:4]}-{session}-{i}"})
        refs = []
        if artifact is not None:
            ev = rec.record(
                EventType.TOOL_COMPLETED,
                payload={"tool_name": "terminal"},
                large_payload=artifact,
                large_payload_content_type="text/plain",
            )
            refs.append(ev)
        if close:
            self.close_segments()
        return refs

    def close_segments(self):
        for part in (events_root(self.home) / self.device_id).glob("*/*/*/*.jsonl.part"):
            _finalize_segment(part)

    def events(self) -> dict[str, str]:
        return {e.event_id: e.integrity_hash for e in iter_all_events(self.home)}


@pytest.fixture
def remote(tmp_path: Path) -> LocalObjectStore:
    return LocalObjectStore(tmp_path / "remote")


@pytest.fixture
def dev_a(tmp_path: Path) -> Device:
    return Device(tmp_path, "a")


@pytest.fixture
def dev_b(tmp_path: Path) -> Device:
    return Device(tmp_path, "b")


# ── push ────────────────────────────────────────────────────────────────────


def test_push_uploads_closed_segments_and_artifacts_but_not_active(dev_a, remote):
    dev_a.capture("s1", artifact="tool output body")
    dev_a.capture("s2", close=False)  # active .part must stay local

    report = push(dev_a.home, remote, ALLOW)

    assert report.ok, report.errors
    assert len(report.segments_uploaded) == 1
    assert report.segments_active_skipped == 1
    assert report.artifacts_uploaded == 1
    keys = list(remote.list())
    assert sum(k.endswith(".jsonl.zst") for k in keys) == 1
    assert not any(k.endswith(".part") for k in keys)
    sha = hashlib.sha256(b"tool output body").hexdigest()
    assert remote.get(artifact_key(sha)) == b"tool output body"


def test_push_is_idempotent_and_survives_losing_the_state_cache(dev_a, remote):
    dev_a.capture("s1", artifact="body")
    first = push(dev_a.home, remote, ALLOW)
    again = push(dev_a.home, remote, ALLOW)
    assert first.segments_uploaded and not again.segments_uploaded
    assert again.segments_already_remote == first.segments_uploaded

    sync_state_file("default", dev_a.home).unlink()  # state is only a cache
    rebuilt = push(dev_a.home, remote, ALLOW)
    assert rebuilt.ok and not rebuilt.segments_uploaded
    assert rebuilt.segments_already_remote == first.segments_uploaded


def test_gate_is_fail_closed(dev_a, remote):
    dev_a.capture("s1", artifact="secret-ish body")
    denied = push(dev_a.home, remote, DENY)
    assert denied.segments_blocked and denied.segments_blocked[0][1] == "policy says no"
    assert list(remote.list()) == []  # nothing, including artifacts, left the machine

    def broken_gate(events, read):
        raise RuntimeError("classifier offline")

    broken = push(dev_a.home, remote, broken_gate)
    assert "classifier offline" in broken.segments_blocked[0][1]
    assert list(remote.list()) == []


def test_interrupted_push_marks_nothing_durable_and_recovers(dev_a, remote, monkeypatch):
    dev_a.capture("s1", artifact="body")
    real_put = remote.put
    calls = {"n": 0}

    def flaky_put(key, data):
        calls["n"] += 1
        if key.startswith("events/"):
            raise ObjectStoreError("network dropped")  # artifact went up, segment did not
        return real_put(key, data)

    monkeypatch.setattr(remote, "put", flaky_put)
    failed = push(dev_a.home, remote, ALLOW)
    assert not failed.ok and not failed.segments_uploaded
    assert not any(k.startswith("events/") for k in remote.list())

    monkeypatch.undo()  # network back
    ok = push(dev_a.home, remote, ALLOW)
    assert ok.ok and len(ok.segments_uploaded) == 1
    assert ok.artifacts_already_remote == 1  # the earlier artifact upload was kept


def test_unconfirmed_remote_copy_is_not_marked_pushed(dev_a, remote, monkeypatch):
    dev_a.capture("s1")
    monkeypatch.setattr(remote, "head", lambda key: ObjectInfo(size=1, sha256="0" * 64))
    report = push(dev_a.home, remote, ALLOW)
    assert not report.ok and "durability not confirmed" in report.errors[0]
    monkeypatch.undo()
    assert push(dev_a.home, remote, ALLOW).ok  # retried cleanly


def test_corrupt_local_segment_is_not_uploaded(dev_a, remote):
    dev_a.capture("s1")
    seg = next((events_root(dev_a.home) / dev_a.device_id).glob("*/*/*/*.jsonl.zst"))
    seg.write_bytes(b"this is not a zstd frame")
    report = push(dev_a.home, remote, ALLOW)
    assert report.errors and list(remote.list()) == []


def test_only_own_device_segments_are_pushed(dev_a, dev_b, remote):
    dev_b.capture("sb")
    push(dev_b.home, remote, ALLOW)
    pull(dev_a.home, remote)  # a now holds b's events as a foreign device
    dev_a.capture("sa")
    before = set(remote.list())
    push(dev_a.home, remote, ALLOW)
    new_segments = {k for k in set(remote.list()) - before if k.endswith(".zst")}
    assert len(new_segments) == 1 and dev_a.device_id in next(iter(new_segments))


# ── pull ────────────────────────────────────────────────────────────────────


def test_two_device_round_trip_union(dev_a, dev_b, remote):
    dev_a.capture("sa", artifact="from a")
    dev_b.capture("sb", artifact="from b")
    assert push(dev_a.home, remote, ALLOW).ok and push(dev_b.home, remote, ALLOW).ok

    pa = pull(dev_a.home, remote)
    pb = pull(dev_b.home, remote)

    assert pa.ok and pb.ok, (pa, pb)
    assert pa.events_imported == 4 and pb.events_imported == 4
    assert pa.segments_own_device_skipped == 1
    assert dev_a.events() == dev_b.events()  # deterministic union
    assert len(dev_a.events()) == 8
    assert pa.artifacts_downloaded == 1 and pb.artifacts_downloaded == 1


def test_pull_is_idempotent_and_dedupes_without_the_state_cache(dev_a, dev_b, remote):
    dev_a.capture("sa", artifact="x")
    push(dev_a.home, remote, ALLOW)
    first = pull(dev_b.home, remote)
    second = pull(dev_b.home, remote)
    assert first.events_imported == 4 and second.events_imported == 0
    assert second.segments_already_ingested == 1

    sync_state_file("default", dev_b.home).unlink()
    third = pull(dev_b.home, remote)
    assert third.ok and third.events_imported == 0 and third.events_duplicate == 4
    assert len(dev_b.events()) == 4  # no duplicate events stored


def test_union_is_order_independent(tmp_path, dev_a, dev_b, remote):
    """Incremental pulls (a, then b) and one combined pull converge to the same set."""
    dev_a.capture("sa")
    push(dev_a.home, remote, ALLOW)
    incremental = Device(tmp_path, "inc")
    pull(incremental.home, remote)  # sees only A so far

    dev_b.capture("sb")
    push(dev_b.home, remote, ALLOW)
    pull(incremental.home, remote)  # now B's segment arrives

    at_once = Device(tmp_path, "once")
    pull(at_once.home, remote)

    expected = {**dev_a.events(), **dev_b.events()}
    assert incremental.events() == at_once.events() == expected
    assert len(expected) == 6


def test_pull_survives_a_failed_artifact_and_retries(dev_a, dev_b, remote, monkeypatch):
    dev_a.capture("sa", artifact="body")
    push(dev_a.home, remote, ALLOW)
    sha = hashlib.sha256(b"body").hexdigest()
    real_get = remote.get

    def flaky_get(key):
        if key == artifact_key(sha):
            raise ObjectStoreError("timeout")
        return real_get(key)

    monkeypatch.setattr(remote, "get", flaky_get)
    first = pull(dev_b.home, remote)
    assert first.errors and not first.segments_pulled

    monkeypatch.undo()
    second = pull(dev_b.home, remote)
    assert second.ok and second.artifacts_downloaded == 1 and second.segments_pulled
    assert len(dev_b.events()) == 4  # events were imported once, not duplicated


def test_withheld_artifact_is_reported_not_fatal(dev_a, dev_b, remote):
    dev_a.capture("sa", artifact="body")
    push(dev_a.home, remote, ALLOW)
    (remote.root / artifact_key(hashlib.sha256(b"body").hexdigest())).unlink()
    report = pull(dev_b.home, remote)
    assert report.ok and report.artifacts_unavailable == 1 and report.segments_pulled


# ── corruption / hostile remote ─────────────────────────────────────────────


def _remote_segment(remote: LocalObjectStore) -> Path:
    return next(p for p in remote.root.rglob("*.jsonl.zst"))


def test_pull_rejects_a_tampered_event(dev_a, dev_b, remote):
    dev_a.capture("sa")
    push(dev_a.home, remote, ALLOW)
    seg = _remote_segment(remote)
    raw = zstandard.ZstdDecompressor().decompress(seg.read_bytes())
    tampered = raw.replace(b"-sa-0", b"-XX-0")
    assert tampered != raw
    seg.write_bytes(zstandard.ZstdCompressor().compress(tampered))

    report = pull(dev_b.home, remote)
    assert report.segments_rejected and "integrity hash mismatch" in report.segments_rejected[0][1]
    assert dev_b.events() == {}  # nothing from the bad segment was ingested


def test_pull_rejects_garbage_bytes(dev_a, dev_b, remote):
    dev_a.capture("sa")
    push(dev_a.home, remote, ALLOW)
    _remote_segment(remote).write_bytes(b"\x00\x01 not zstd")
    report = pull(dev_b.home, remote)
    assert report.segments_rejected and not report.segments_pulled
    assert dev_b.events() == {}


def test_pull_rejects_events_claiming_a_different_device_than_the_key(dev_a, dev_b, remote, tmp_path):
    dev_a.capture("sa")
    push(dev_a.home, remote, ALLOW)
    # Put device A's (valid, hash-correct) segment under a third device's key.
    seg = _remote_segment(remote)
    spoof_key = "events/v1/00000000-0000-4000-8000-000000000000/" + "/".join(seg.parts[-4:])
    remote.put(spoof_key, seg.read_bytes())
    report = pull(dev_b.home, remote)
    spoofed = [r for r in report.segments_rejected if "other than the key's" in r[1]]
    assert len(spoofed) == 1
    assert len(dev_b.events()) == 3  # the honestly-keyed copy still arrived


def test_pull_ignores_unrecognised_keys(dev_b, remote):
    remote.put("events/v1/some-device/notes.txt", b"hi")
    remote.put("events/v1/some-device/2026/10/12/not-a-ulid.jsonl.zst", b"x")
    report = pull(dev_b.home, remote)
    assert sorted(report.keys_ignored) == [
        "events/v1/some-device/2026/10/12/not-a-ulid.jsonl.zst",
        "events/v1/some-device/notes.txt",
    ]
    assert dev_b.events() == {}


def test_pull_rejects_a_tampered_artifact_and_keeps_the_segment_pending(dev_a, dev_b, remote):
    dev_a.capture("sa", artifact="honest body")
    push(dev_a.home, remote, ALLOW)
    path = remote.root / artifact_key(hashlib.sha256(b"honest body").hexdigest())
    path.write_bytes(b"evil body")

    bad = pull(dev_b.home, remote)
    assert bad.errors and not bad.segments_pulled
    assert not (dev_b.home / "artifacts").exists() or not list((dev_b.home / "artifacts").rglob("*"))

    path.write_bytes(b"honest body")  # repaired
    good = pull(dev_b.home, remote)
    assert good.ok and good.artifacts_downloaded == 1


def test_pull_rejects_conflicting_content_for_an_existing_event_id(dev_a, dev_b, remote):
    """Same event_id, different content than what is already stored locally."""
    dev_a.capture("sa")
    push(dev_a.home, remote, ALLOW)
    pull(dev_b.home, remote)

    # A hostile remote re-keys a modified copy of an already-ingested event.
    seg = _remote_segment(remote)
    raw = zstandard.ZstdDecompressor().decompress(seg.read_bytes())
    first = EventEnvelope.model_validate_json(raw.split(b"\n")[0])
    forged = EventEnvelope.create(
        event_id=first.event_id,
        event_type=first.event_type,
        device_id=first.device_id,
        session_id=first.session_id,
        seq=first.seq,
        observed_at=first.observed_at,
        source_harness=first.source_harness,
        payload={"text": "forged"},
    )
    key = "events/v1/" + first.device_id + "/2099/01/01/" + "0" * 25 + "1.jsonl.zst"
    remote.put(key, zstandard.ZstdCompressor().compress(forged.model_dump_json().encode() + b"\n"))

    before = dev_b.events()
    report = pull(dev_b.home, remote)
    assert any(r[0] == key and "different content" in r[1] for r in report.segments_rejected)
    assert dev_b.events() == before


# ── same scenarios over the S3 backend ──────────────────────────────────────


def test_two_device_round_trip_over_s3(tmp_path, monkeypatch):
    boto3 = pytest.importorskip("boto3")
    moto = pytest.importorskip("moto")
    from napmem.sync.s3_store import S3ObjectStore

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    a, b = Device(tmp_path, "a"), Device(tmp_path, "b")
    a.capture("sa", artifact="from a")
    b.capture("sb", artifact="from b")
    with moto.mock_aws():
        boto3.client("s3", region_name="us-east-1").create_bucket(Bucket="napmem-test")
        s3 = S3ObjectStore("napmem-test", prefix="napmem", region_name="us-east-1")
        assert push(a.home, s3, ALLOW).ok and push(b.home, s3, ALLOW).ok
        assert push(a.home, s3, ALLOW).segments_uploaded == []  # idempotent
        pa, pb = pull(a.home, s3), pull(b.home, s3)
        assert pa.ok and pb.ok, (pa, pb)
        assert a.events() == b.events() and len(a.events()) == 8
        assert pa.artifacts_downloaded == 1 and pb.artifacts_downloaded == 1


def test_two_device_round_trip_over_live_r2(tmp_path):
    """Opt-in: the same scenario against a real R2 bucket (see test_object_store.py)."""
    import os
    import uuid

    from napmem.sync.s3_store import S3ObjectStore

    endpoint, bucket = os.environ.get("NAPMEM_LIVE_R2_ENDPOINT"), os.environ.get("NAPMEM_LIVE_R2_BUCKET")
    if not (endpoint and bucket):
        pytest.skip("set NAPMEM_LIVE_R2_ENDPOINT and NAPMEM_LIVE_R2_BUCKET to run against real R2")
    r2 = S3ObjectStore(bucket, prefix=f"roundtrip-{uuid.uuid4().hex}", endpoint_url=endpoint, region_name="auto")
    a, b = Device(tmp_path, "a"), Device(tmp_path, "b")
    a.capture("sa", artifact="from a")
    b.capture("sb", artifact="from b")
    assert push(a.home, r2, ALLOW).ok and push(b.home, r2, ALLOW).ok
    assert push(a.home, r2, ALLOW).segments_uploaded == []  # idempotent against the real service
    pa, pb = pull(a.home, r2), pull(b.home, r2)
    assert pa.ok and pb.ok, (pa, pb)
    assert a.events() == b.events() and len(a.events()) == 8
    assert pa.artifacts_downloaded == 1 and pb.artifacts_downloaded == 1
