"""Named sync remotes (``~/.napmem/sync_remotes.json``).

Holds only non-secret connection details. **Credentials are never stored**: the
S3 backend uses the standard AWS credential chain / environment variables.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

from napmem.config import atomic_write_json, sync_remotes_file
from napmem.sync.object_store import ObjectStore
from napmem.osutil import read_text_shared

_NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_\-]*\Z")
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class RemoteConfigError(ValueError):
    pass


def validate_remote(name: str, cfg: dict[str, Any]) -> dict[str, Any]:
    if not _NAME_RE.match(name):
        raise RemoteConfigError(f"invalid remote name {name!r}")
    kind = cfg.get("type")
    if kind == "local":
        path = cfg.get("path")
        if not isinstance(path, str) or not path:
            raise RemoteConfigError("local remote needs a path")
        return {"type": "local", "path": str(Path(path).expanduser().resolve())}
    if kind == "s3":
        bucket = cfg.get("bucket")
        if not isinstance(bucket, str) or not bucket:
            raise RemoteConfigError("s3 remote needs a bucket")
        out: dict[str, Any] = {"type": "s3", "bucket": bucket}
        if cfg.get("prefix"):
            out["prefix"] = str(cfg["prefix"]).strip("/")
        if cfg.get("region"):
            out["region"] = str(cfg["region"])
        endpoint = cfg.get("endpoint_url")
        if endpoint:
            parsed = urlparse(str(endpoint))
            if parsed.username or parsed.password:
                raise RemoteConfigError("endpoint_url must not contain embedded credentials")
            if parsed.scheme == "http" and parsed.hostname not in _LOCAL_HOSTS:
                raise RemoteConfigError("endpoint_url must be https (http is allowed only for localhost)")
            if parsed.scheme not in ("http", "https") or not parsed.hostname:
                raise RemoteConfigError(f"invalid endpoint_url {endpoint!r}")
            out["endpoint_url"] = str(endpoint)
        return out
    raise RemoteConfigError(f"unknown remote type {kind!r} (expected 'local' or 's3')")


def load_remotes(home: Optional[Path] = None) -> dict[str, dict[str, Any]]:
    path = sync_remotes_file(home)
    try:
        raw = json.loads(read_text_shared(path))
    except FileNotFoundError:
        return {}
    except json.JSONDecodeError as exc:
        raise RemoteConfigError(f"{path}: not valid JSON ({exc.msg})") from None
    remotes = raw.get("remotes") if isinstance(raw, dict) else None
    if not isinstance(remotes, dict):
        raise RemoteConfigError(f"{path}: expected an object with a 'remotes' map")
    out_remotes: dict[str, dict[str, Any]] = {}
    for name, cfg in remotes.items():
        if not isinstance(cfg, dict):
            raise RemoteConfigError(f"{path}: remote {name!r} must be a JSON object")
        out_remotes[name] = validate_remote(name, cfg)
    return out_remotes


def save_remotes(remotes: dict[str, dict[str, Any]], home: Optional[Path] = None) -> None:
    atomic_write_json(sync_remotes_file(home), {"version": 1, "remotes": remotes}, 0o600)


def open_store(cfg: dict[str, Any]) -> ObjectStore:
    if cfg["type"] == "local":
        from napmem.sync.local_store import LocalObjectStore

        return LocalObjectStore(Path(cfg["path"]))
    from napmem.sync.s3_store import S3ObjectStore

    return S3ObjectStore(
        cfg["bucket"],
        prefix=cfg.get("prefix", ""),
        endpoint_url=cfg.get("endpoint_url"),
        region_name=cfg.get("region"),
    )
