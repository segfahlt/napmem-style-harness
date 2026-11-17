"""The narrow object-store interface sync is written against.

Provider-specific code (local directory, S3/R2, ...) lives behind this
Protocol; nothing in :mod:`napmem.sync.engine` knows which backend it has.

Contract every backend must satisfy (``tests/unit/test_object_store.py`` runs
the same suite against each implementation):

* ``put`` is **create-only**. Writing a key that already holds *identical*
  bytes is a no-op (``"exists"``); writing different bytes to an existing key
  raises :class:`ObjectConflictError` -- an object is never overwritten
  (AGENTS.md: "no overwrite of an object with different bytes").
* A reader never observes a partial object.
* ``get`` raises :class:`ObjectNotFoundError` for a missing key.
* ``head`` returns ``None`` for a missing key, else size and (when the backend
  can supply it) the sha256 of the stored bytes.
* ``list`` yields every key beginning with ``prefix``.
* Keys are validated by :func:`validate_key`; a backend must refuse anything
  else, because keys also arrive from a *remote listing*, which is untrusted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterator, Literal, Optional, Protocol

PutResult = Literal["created", "exists"]

_MAX_KEY_LEN = 1024
_COMPONENT_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._\-=]*$")


class ObjectStoreError(RuntimeError):
    """Base class for object-store failures."""


class ObjectConflictError(ObjectStoreError):
    """``put`` to an existing key with different bytes. Never overwritten."""


class ObjectNotFoundError(ObjectStoreError):
    """``get`` of a key that does not exist."""


class InvalidKeyError(ObjectStoreError, ValueError):
    """A key (or prefix) that is not a safe relative object key."""


@dataclass(frozen=True)
class ObjectInfo:
    size: int
    sha256: Optional[str] = None  # None when the backend cannot supply it cheaply


def validate_key(key: str) -> str:
    """Return ``key`` if it is a safe relative key, else raise :class:`InvalidKeyError`.

    ``a/b/c``-style: non-empty components of ``[A-Za-z0-9._-=]`` that do not
    start with ``.`` (so no ``.``/``..``, no hidden temp files), no leading,
    trailing or doubled ``/``, no backslashes or NULs.
    """
    if not isinstance(key, str) or not key or len(key) > _MAX_KEY_LEN:
        raise InvalidKeyError(f"invalid object key: {key!r}")
    for part in key.split("/"):
        if not _COMPONENT_RE.match(part):
            raise InvalidKeyError(f"invalid object key: {key!r}")
    return key


def validate_prefix(prefix: str) -> str:
    """A prefix is ``""`` or a key-like string that may end in ``/``."""
    if prefix == "":
        return prefix
    validate_key(prefix[:-1] if prefix.endswith("/") else prefix)
    return prefix


class ObjectStore(Protocol):
    def put(self, key: str, data: bytes) -> PutResult: ...

    def get(self, key: str) -> bytes: ...

    def head(self, key: str) -> Optional[ObjectInfo]: ...

    def list(self, prefix: str = "") -> Iterator[str]: ...
