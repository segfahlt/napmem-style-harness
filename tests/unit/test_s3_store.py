"""S3 adapter behaviour beyond the shared contract suite (moto-backed)."""

from __future__ import annotations

import hashlib

import pytest

boto3 = pytest.importorskip("boto3")
moto = pytest.importorskip("moto")
from botocore.exceptions import ClientError  # noqa: E402

from napmem.sync.object_store import ObjectConflictError, ObjectStoreError  # noqa: E402
from napmem.sync.s3_store import S3ObjectStore  # noqa: E402

BUCKET = "napmem-test"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    with moto.mock_aws():
        c = boto3.client("s3", region_name="us-east-1")
        c.create_bucket(Bucket=BUCKET)
        yield c


def _client_error(code: str, status: int = 400) -> ClientError:
    return ClientError({"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status}}, "PutObject")


class Flaky:
    """Wraps a real client; the first N put_object calls raise ``error``."""

    def __init__(self, inner, error: Exception, times: int, only_conditional: bool = False):
        self._inner, self._error, self._left, self._only_conditional = inner, error, times, only_conditional
        self.put_calls: list[dict] = []

    def put_object(self, **kwargs):
        self.put_calls.append(kwargs)
        if self._left > 0 and (not self._only_conditional or "IfNoneMatch" in kwargs):
            self._left -= 1
            raise self._error
        return self._inner.put_object(**kwargs)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def test_prefix_isolates_and_is_stripped_from_listed_keys(client):
    a = S3ObjectStore(BUCKET, prefix="user-a", client=client)
    b = S3ObjectStore(BUCKET, prefix="user-b/", client=client)
    a.put("events/v1/x", b"1")
    b.put("events/v1/y", b"2")
    assert list(a.list()) == ["events/v1/x"]
    assert list(b.list()) == ["events/v1/y"]
    assert client.head_object(Bucket=BUCKET, Key="user-a/events/v1/x")["ContentLength"] == 1


def test_head_reports_sha256_from_metadata(client):
    store = S3ObjectStore(BUCKET, client=client)
    store.put("k/a", b"payload")
    assert store.head("k/a").sha256 == hashlib.sha256(b"payload").hexdigest()


def test_put_uses_a_conditional_write(client):
    flaky = Flaky(client, _client_error("X"), times=0)
    S3ObjectStore(BUCKET, client=flaky).put("k/a", b"1")
    assert flaky.put_calls[0]["IfNoneMatch"] == "*"


def test_conflicting_inflight_request_is_retried(client, monkeypatch):
    monkeypatch.setattr("napmem.sync.s3_store.time.sleep", lambda s: None)
    flaky = Flaky(client, _client_error("ConditionalRequestConflict", 409), times=2)
    store = S3ObjectStore(BUCKET, client=flaky)
    assert store.put("k/a", b"1") == "created"
    assert len(flaky.put_calls) == 3


def test_persistent_conflict_resolves_against_the_existing_object(client, monkeypatch):
    monkeypatch.setattr("napmem.sync.s3_store.time.sleep", lambda s: None)
    client.put_object(Bucket=BUCKET, Key="k/a", Body=b"1")
    flaky = Flaky(client, _client_error("ConditionalRequestConflict", 409), times=99)
    store = S3ObjectStore(BUCKET, client=flaky)
    assert store.put("k/a", b"1") == "exists"
    with pytest.raises(ObjectConflictError):
        store.put("k/a", b"2")


def test_unimplemented_conditional_falls_back_to_head_then_put(client):
    flaky = Flaky(client, _client_error("NotImplemented", 501), times=99, only_conditional=True)
    store = S3ObjectStore(BUCKET, client=flaky)
    assert store.put("k/a", b"1") == "created"
    assert store.put("k/a", b"1") == "exists"
    with pytest.raises(ObjectConflictError):
        store.put("k/a", b"2")
    assert store.get("k/a") == b"1"  # never overwritten even on the weaker path


def test_other_server_errors_surface_as_store_errors_not_silence(client):
    flaky = Flaky(client, _client_error("AccessDenied", 403), times=1)
    with pytest.raises(ObjectStoreError, match="AccessDenied"):
        S3ObjectStore(BUCKET, client=flaky).put("k/a", b"1")


def test_etag_mismatch_is_detected(client):
    class BadEtag(Flaky):
        def put_object(self, **kwargs):
            super().put_object(**kwargs)
            return {"ETag": '"' + "0" * 32 + '"'}

    with pytest.raises(ObjectStoreError, match="ETag"):
        S3ObjectStore(BUCKET, client=BadEtag(client, _client_error("X"), times=0)).put("k/a", b"1")


def test_invalid_prefix_is_refused(client):
    with pytest.raises(ValueError):
        S3ObjectStore(BUCKET, prefix="../evil", client=client)
