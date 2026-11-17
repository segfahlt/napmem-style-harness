"""Local-filesystem :class:`~napmem.sync.object_store.ObjectStore`.

The backend used by tests and by a "folder as remote" setup (e.g. a mounted
drive). Create-only semantics come from writing to a private temp file and
publishing it with a create-only primitive (``os.link`` on POSIX, ``os.rename`` on
Windows, where rename refuses to overwrite) that fails atomically if the target
exists -- so two writers racing on one key can never overwrite each other, and a reader
never sees a partial object.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Iterator, Optional

from napmem.osutil import O_BINARY, publish_create_only, unlink_quiet
from napmem.sync.object_store import (
    ObjectConflictError,
    ObjectInfo,
    ObjectNotFoundError,
    PutResult,
    validate_key,
    validate_prefix,
)

_TMP_DIR = ".tmp-napmem"


class LocalObjectStore:
    def __init__(self, root: Path):
        self._root = Path(root)
        self._root.mkdir(parents=True, exist_ok=True)

    @property
    def root(self) -> Path:
        return self._root

    def _path(self, key: str) -> Path:
        return self._root / validate_key(key)

    def put(self, key: str, data: bytes) -> PutResult:
        target = self._path(key)
        digest = hashlib.sha256(data).hexdigest()
        if target.exists():
            return self._same_or_conflict(key, target, digest)

        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_dir = self._root / _TMP_DIR
        tmp_dir.mkdir(exist_ok=True)
        tmp = tmp_dir / f"{os.getpid()}-{digest[:16]}-{os.urandom(4).hex()}"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_BINARY, 0o600)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            try:
                publish_create_only(tmp, target)  # atomic, never overwrites
            except FileExistsError:
                return self._same_or_conflict(key, target, digest)
            return "created"
        finally:
            unlink_quiet(tmp)

    def _same_or_conflict(self, key: str, target: Path, digest: str) -> PutResult:
        if hashlib.sha256(target.read_bytes()).hexdigest() == digest:
            return "exists"
        raise ObjectConflictError(f"object {key!r} already exists with different content")

    def get(self, key: str) -> bytes:
        try:
            return self._path(key).read_bytes()
        except FileNotFoundError:
            raise ObjectNotFoundError(key) from None

    def head(self, key: str) -> Optional[ObjectInfo]:
        try:
            data = self._path(key).read_bytes()
        except FileNotFoundError:
            return None
        return ObjectInfo(size=len(data), sha256=hashlib.sha256(data).hexdigest())

    def list(self, prefix: str = "") -> Iterator[str]:
        validate_prefix(prefix)
        base = self._root / prefix.rpartition("/")[0] if "/" in prefix else self._root
        if not base.is_dir():
            return
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(self._root)
            if rel.parts[0] == _TMP_DIR:
                continue
            key = rel.as_posix()
            if key.startswith(prefix):
                yield key
