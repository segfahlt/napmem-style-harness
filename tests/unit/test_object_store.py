"""Contract tests every ObjectStore backend must pass.

Add a backend (e.g. the S3/R2 adapter) by adding a param to ``store`` --
the suite below is the definition of "correct".
"""

from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path

import pytest

from napmem.sync.local_store import LocalObjectStore
from napmem.sync.object_store import (
    InvalidKeyError,
    ObjectConflictError,
    ObjectNotFoundError,
)


@pytest.fixture(params=["local", "s3", "r2-live"])
def store(request, tmp_path: Path, monkeypatch):
    if request.param == "local":
        yield LocalObjectStore(tmp_path / "remote")
    elif request.param == "s3":
        boto3 = pytest.importorskip("boto3")
        moto = pytest.importorskip("moto")
        from napmem.sync.s3_store import S3ObjectStore

        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
        with moto.mock_aws():
            boto3.client("s3", region_name="us-east-1").create_bucket(Bucket="napmem-test")
            yield S3ObjectStore("napmem-test", region_name="us-east-1")
    elif request.param == "r2-live":
        # Opt-in: runs against a real R2 bucket only when explicitly configured
        # (NAPMEM_LIVE_R2_ENDPOINT / NAPMEM_LIVE_R2_BUCKET + AWS_* credentials in the env).
        import uuid

        from napmem.sync.s3_store import S3ObjectStore

        endpoint = os.environ.get("NAPMEM_LIVE_R2_ENDPOINT")
        bucket = os.environ.get("NAPMEM_LIVE_R2_BUCKET")
        if not (endpoint and bucket):
            pytest.skip("set NAPMEM_LIVE_R2_ENDPOINT and NAPMEM_LIVE_R2_BUCKET to run against real R2")
        yield S3ObjectStore(bucket, prefix=f"contract-{uuid.uuid4().hex}", endpoint_url=endpoint, region_name="auto")
    else:
        raise AssertionError(request.param)


def test_put_get_head_round_trip(store):
    assert store.put("events/v1/dev/a.bin", b"hello") == "created"
    assert store.get("events/v1/dev/a.bin") == b"hello"
    info = store.head("events/v1/dev/a.bin")
    assert info.size == 5
    assert info.sha256 in (None, hashlib.sha256(b"hello").hexdigest())


def test_put_identical_is_a_noop(store):
    store.put("k/a", b"same")
    assert store.put("k/a", b"same") == "exists"
    assert store.get("k/a") == b"same"


def test_put_different_bytes_conflicts_and_never_overwrites(store):
    store.put("k/a", b"original")
    with pytest.raises(ObjectConflictError):
        store.put("k/a", b"different")
    assert store.get("k/a") == b"original"


def test_missing_key(store):
    with pytest.raises(ObjectNotFoundError):
        store.get("k/missing")
    assert store.head("k/missing") is None


def test_list_by_prefix(store):
    for key in ("events/v1/d1/x", "events/v1/d2/y", "artifacts/v1/ab/z"):
        store.put(key, key.encode())
    assert sorted(store.list("events/v1/")) == ["events/v1/d1/x", "events/v1/d2/y"]
    assert sorted(store.list("events/v1/d1/")) == ["events/v1/d1/x"]
    assert sorted(store.list()) == ["artifacts/v1/ab/z", "events/v1/d1/x", "events/v1/d2/y"]
    assert list(store.list("nothing/here/")) == []


def test_list_never_exposes_internal_temp_files(store):
    store.put("a/b", b"1")
    assert all(not k.startswith(".") and ".tmp" not in k for k in store.list())


@pytest.mark.parametrize(
    "bad",
    ["", "/abs", "a//b", "../x", "a/../b", "a/./b", ".hidden", "a/.hidden", "a\\b", "a/", "x\x00y", "a b"],
)
def test_unsafe_keys_are_refused(store, bad):
    with pytest.raises(InvalidKeyError):
        store.put(bad, b"x")
    with pytest.raises(InvalidKeyError):
        store.get(bad)


def test_racing_writers_cannot_overwrite_each_other(store):
    outcomes: list[str] = []

    def writer(payload: bytes):
        try:
            outcomes.append(store.put("race/key", payload))
        except ObjectConflictError:
            outcomes.append("conflict")

    threads = [threading.Thread(target=writer, args=(f"v{i}".encode(),)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert outcomes.count("created") == 1
    assert outcomes.count("conflict") == 7
    winner = store.get("race/key")
    assert winner in {f"v{i}".encode() for i in range(8)}
