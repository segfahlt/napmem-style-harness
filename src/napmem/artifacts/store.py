"""Content-addressed artifact store.

Design rule from the plan: patch diffs, command stdout/stderr, and raw tool
results always go through here rather than being inlined in an event's
``payload`` -- even when small -- which keeps segments lean and greppable
and gets free deduplication (e.g. an identical system-prompt text across
many sessions collapses to one artifact).

Layout: ``artifacts/v1/{sha256[:2]}/{sha256}`` -- the exact prefix-sharded
shape from AGENTS.md's Phase 2 object-store key layout, rooted locally so
Phase 2 sync is "read this directory and upload," not a rewrite.

Writes are idempotent and content-addressed: if the target already exists,
``put`` is a no-op (the content is already there, by definition identical
since the path is derived from its hash); otherwise it's written to a
temp file and atomically renamed into place, so a reader can never observe
a partially-written artifact.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from napmem.events.envelope import ArtifactRef
from napmem.osutil import O_BINARY, replace_atomic


class ArtifactCorruptionError(RuntimeError):
    """Raised by ``get(..., verify=True)`` when on-disk bytes don't match their hash."""


class ArtifactStore:
    def __init__(self, root: Path):
        self._root = root

    @property
    def root(self) -> Path:
        return self._root

    def _path_for(self, sha256: str) -> Path:
        return self._root / sha256[:2] / sha256

    def put(self, data: bytes, content_type: str) -> ArtifactRef:
        digest = hashlib.sha256(data).hexdigest()
        target = self._path_for(digest)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(f".{target.name}.tmp-{os.getpid()}")
            try:
                fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_BINARY, 0o600)
                try:
                    with os.fdopen(fd, "wb") as f:
                        f.write(data)
                        f.flush()
                        os.fsync(f.fileno())
                    replace_atomic(tmp, target)
                except BaseException:
                    tmp.unlink(missing_ok=True)
                    raise
            except FileExistsError:
                # Another writer beat us to a same-named tmp file (rare,
                # e.g. duplicate pid across containers); retry with a
                # random-ish extra suffix to avoid a live race.
                tmp = target.with_name(f".{target.name}.tmp-{os.getpid()}-{id(data)}")
                fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_BINARY, 0o600)
                with os.fdopen(fd, "wb") as f:
                    f.write(data)
                    f.flush()
                    os.fsync(f.fileno())
                replace_atomic(tmp, target)
        return ArtifactRef(sha256=digest, size=len(data), content_type=content_type)

    def get(self, sha256: str, verify: bool = True) -> bytes:
        path = self._path_for(sha256)
        data = path.read_bytes()
        if verify:
            actual = hashlib.sha256(data).hexdigest()
            if actual != sha256:
                raise ArtifactCorruptionError(
                    f"artifact {sha256} is corrupt on disk (actual hash {actual})"
                )
        return data

    def exists(self, sha256: str) -> bool:
        return self._path_for(sha256).exists()
