"""S3-compatible :class:`~napmem.sync.object_store.ObjectStore` (AWS S3, Cloudflare R2, MinIO, ...).

Requires the optional extra: ``pip install 'napmem[s3]'`` (boto3).

Create-only ``put`` uses the S3 conditional write ``If-None-Match: *``. AWS S3
documents it as "write only if no object with this key exists" (``412
PreconditionFailed`` otherwise); Cloudflare R2 additionally documents the check
as atomic with the commit, so of several racing writers to an absent key at most
one succeeds. S3 may also answer ``409 ConditionalRequestConflict`` for
conflicting in-flight requests, which is retried. (Checked against the AWS and
Cloudflare docs on 2026-11-16. Verified against a live Cloudflare R2 bucket on
2026-11-17: the full contract suite, including 8 concurrent writers racing on one
key, and a two-device push/pull round trip all passed; not run against AWS S3.) A 412 is resolved by comparing the existing
object's bytes with ours: identical => ``"exists"``, different =>
:class:`ObjectConflictError`.

If a self-hosted S3-compatible service rejects the header as unimplemented, the
adapter falls back to head-then-put, which is NOT atomic against concurrent
writers. Sync is still safe in practice -- a device only ever writes keys under
its own ``device_id`` and artifacts are content-addressed -- but it is a weaker
guarantee, so the fallback is only taken on an explicit "not implemented" error.

Every object carries ``x-amz-meta-napmem-sha256`` so ``head`` can report the
content hash without downloading. A successful put also checks the returned
ETag against the MD5 of the bytes sent whenever the ETag is a plain MD5.

Credentials are never stored by napmem: use the standard AWS credential chain
or environment variables (``AWS_ACCESS_KEY_ID`` / ``AWS_SECRET_ACCESS_KEY``).
"""

from __future__ import annotations

import hashlib
import time
from typing import Any, Iterator, Optional

from napmem.sync.object_store import (
    ObjectConflictError,
    ObjectInfo,
    ObjectNotFoundError,
    ObjectStoreError,
    PutResult,
    validate_key,
    validate_prefix,
)

_SHA_META = "napmem-sha256"
_NOT_FOUND_CODES = {"404", "NoSuchKey", "NotFound"}
_PRECONDITION_CODES = {"PreconditionFailed", "412"}
_CONFLICT_CODES = {"ConditionalRequestConflict", "409"}
_UNSUPPORTED_CODES = {"NotImplemented", "501"}
_MAX_CONFLICT_RETRIES = 4


def _error_code(exc: Any) -> str:
    response = getattr(exc, "response", None) or {}
    code = str(response.get("Error", {}).get("Code", ""))
    return code or str(response.get("ResponseMetadata", {}).get("HTTPStatusCode", ""))


class S3ObjectStore:
    def __init__(
        self,
        bucket: str,
        *,
        prefix: str = "",
        endpoint_url: Optional[str] = None,
        region_name: Optional[str] = None,
        client: Any = None,
    ):
        if prefix:
            validate_prefix(prefix if prefix.endswith("/") else prefix + "/")
        self._bucket = bucket
        self._prefix = prefix if (not prefix or prefix.endswith("/")) else prefix + "/"
        if client is None:
            try:
                import boto3
                from botocore.config import Config
            except ImportError as exc:  # pragma: no cover - exercised only without the extra
                raise RuntimeError("the S3 backend needs boto3: pip install 'napmem[s3]'") from exc
            client = boto3.client(
                "s3",
                endpoint_url=endpoint_url,
                region_name=region_name,
                config=Config(
                    retries={"max_attempts": 5, "mode": "standard"},
                    # Newer boto3 adds default checksum headers some S3-compatible
                    # services reject; only send them when the API requires it.
                    request_checksum_calculation="when_required",
                    response_checksum_validation="when_required",
                ),
            )
        self._client = client

    def _full(self, key: str) -> str:
        return self._prefix + validate_key(key)

    # ── put ────────────────────────────────────────────────────────────────

    def put(self, key: str, data: bytes) -> PutResult:
        full = self._full(key)
        digest = hashlib.sha256(data).hexdigest()
        kwargs = dict(
            Bucket=self._bucket,
            Key=full,
            Body=data,
            ContentType="application/octet-stream",
            Metadata={_SHA_META: digest},
        )
        attempts = 0
        while True:
            try:
                response = self._client.put_object(IfNoneMatch="*", **kwargs)
            except Exception as exc:
                code = _error_code(exc)
                if code in _PRECONDITION_CODES:
                    return self._same_or_conflict(key, full, digest)
                if code in _CONFLICT_CODES and attempts < _MAX_CONFLICT_RETRIES:
                    attempts += 1
                    time.sleep(0.2 * attempts)
                    continue
                if code in _CONFLICT_CODES:
                    return self._same_or_conflict(key, full, digest)
                if code in _UNSUPPORTED_CODES:
                    return self._put_without_conditional(key, full, digest, kwargs)
                raise ObjectStoreError(f"put {key!r} failed: {type(exc).__name__}: {exc}") from exc
            self._check_etag(key, data, response)
            return "created"

    def _put_without_conditional(self, key: str, full: str, digest: str, kwargs: dict) -> PutResult:
        if self.head(key) is not None:
            return self._same_or_conflict(key, full, digest)
        try:
            response = self._client.put_object(**kwargs)
        except Exception as exc:
            raise ObjectStoreError(f"put {key!r} failed: {type(exc).__name__}: {exc}") from exc
        self._check_etag(key, kwargs["Body"], response)
        return "created"

    def _same_or_conflict(self, key: str, full: str, digest: str) -> PutResult:
        from contextlib import closing

        try:
            body = self._client.get_object(Bucket=self._bucket, Key=full)["Body"]
            with closing(body):
                existing = body.read()
        except Exception as exc:
            raise ObjectStoreError(f"could not read existing {key!r}: {type(exc).__name__}: {exc}") from exc
        if hashlib.sha256(existing).hexdigest() == digest:
            return "exists"
        raise ObjectConflictError(f"object {key!r} already exists with different content")

    @staticmethod
    def _check_etag(key: str, data: bytes, response: dict) -> None:
        etag = str(response.get("ETag", "")).strip('"')
        if len(etag) == 32 and all(c in "0123456789abcdef" for c in etag):
            if etag != hashlib.md5(data, usedforsecurity=False).hexdigest():
                raise ObjectStoreError(f"{key!r}: stored ETag does not match the bytes sent")

    # ── get / head / list ──────────────────────────────────────────────────

    def get(self, key: str) -> bytes:
        from contextlib import closing

        full = self._full(key)
        try:
            body = self._client.get_object(Bucket=self._bucket, Key=full)["Body"]
            with closing(body):
                return body.read()
        except Exception as exc:
            if _error_code(exc) in _NOT_FOUND_CODES:
                raise ObjectNotFoundError(key) from None
            raise ObjectStoreError(f"get {key!r} failed: {type(exc).__name__}: {exc}") from exc

    def head(self, key: str) -> Optional[ObjectInfo]:
        full = self._full(key)
        try:
            response = self._client.head_object(Bucket=self._bucket, Key=full)
        except Exception as exc:
            if _error_code(exc) in _NOT_FOUND_CODES:
                return None
            raise ObjectStoreError(f"head {key!r} failed: {type(exc).__name__}: {exc}") from exc
        meta = {k.lower(): v for k, v in (response.get("Metadata") or {}).items()}
        return ObjectInfo(size=int(response["ContentLength"]), sha256=meta.get(_SHA_META))

    def list(self, prefix: str = "") -> Iterator[str]:
        validate_prefix(prefix)
        paginator = self._client.get_paginator("list_objects_v2")
        try:
            for page in paginator.paginate(Bucket=self._bucket, Prefix=self._prefix + prefix):
                for obj in page.get("Contents", []):
                    key = obj["Key"][len(self._prefix):]
                    try:
                        validate_key(key)
                    except ValueError:
                        continue  # cannot be addressed through this interface
                    yield key
        except Exception as exc:
            raise ObjectStoreError(f"list {prefix!r} failed: {type(exc).__name__}: {exc}") from exc
