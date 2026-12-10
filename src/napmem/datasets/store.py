"""Immutable, versioned, reproducible datasets on disk.

Layout under ``~/.napmem/datasets/v1/``::

    splits.jsonl                          # the permanent split ledger (splits.py)
    <name>/
        0001-<id16>/
            manifest.json                 # what is inside, how it was made, hashes of every file
            train/<product>.jsonl         # the ONLY files training may read
            eval/<product>.jsonl          # permanent evaluation data: NEVER train on these
            excluded.jsonl                # reasons + provenance of what was left out (no content)
        tainted/<version>.json            # written by `verify --record-taint` if a later
                                          # invalidation reaches into a built dataset

A version directory is written once (to a temp directory, then renamed into place)
and never modified. The ``<id16>`` is a hash of the dataset's *content* (file hashes,
policy hash, compiler version, split rules), so rebuilding from the same data and
policy yields the same version instead of a new one, and any change to the policy or
the examples yields a new one. Timestamps and the corpus snapshot are recorded in the
manifest but are not part of the id.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

from napmem.config import datasets_root
from napmem.datasets.compiler import (
    COMPILER_VERSION,
    EXAMPLE_SCHEMA_VERSION,
    CompileResult,
    Example,
    canonical_json,
)
from napmem.datasets.policy import DatasetPolicy
from napmem.locking import device_lock
from napmem.osutil import IS_WINDOWS, replace_atomic

MANIFEST_VERSION = 1
_USAGE = {
    "train": "Files under train/ are the only files that may be used for training.",
    "eval": "Files under eval/ are permanent evaluation data. NEVER train on them.",
}


class DatasetError(RuntimeError):
    pass


@dataclass(frozen=True)
class DatasetRef:
    name: str
    version: str
    path: Path


def _name_ok(name: str) -> str:
    if not name or not all(c.isalnum() or c in "-_" for c in name) or name in ("tainted",):
        raise DatasetError(f"invalid dataset name {name!r} (letters, digits, - and _ only)")
    return name


def _lines(examples: list[Example]) -> bytes:
    return b"".join(canonical_json(e.to_json()).encode("utf-8") + b"\n" for e in examples)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def manifest_core(manifest: dict[str, Any]) -> dict[str, Any]:
    """The parts of a manifest that define the dataset's identity."""
    return {
        "manifest_version": manifest["manifest_version"],
        "compiler_version": manifest["compiler_version"],
        "example_schema_version": manifest["example_schema_version"],
        "policy_hash": manifest["policy"]["hash"],
        "products": manifest["products"],
        "split_rule": manifest["split"]["rule"],
        "files": [{k: f[k] for k in ("path", "sha256", "bytes", "lines")} for f in manifest["files"]],
        "excluded_sha256": manifest["excluded"]["sha256"],
    }


def dataset_id(manifest: dict[str, Any]) -> str:
    return _sha(canonical_json(manifest_core(manifest)).encode("utf-8"))


def _version_dirs(name_dir: Path) -> list[Path]:
    if not name_dir.is_dir():
        return []
    return sorted(p for p in name_dir.iterdir() if p.is_dir() and p.name != "tainted" and p.name[:4].isdigit())


def list_datasets(home: Path) -> dict[str, list[DatasetRef]]:
    root = datasets_root(home)
    out: dict[str, list[DatasetRef]] = {}
    if not root.is_dir():
        return out
    for name_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        refs = [DatasetRef(name_dir.name, v.name, v) for v in _version_dirs(name_dir)]
        if refs:
            out[name_dir.name] = refs
    return out


def resolve(home: Path, spec: str) -> DatasetRef:
    """``name`` (latest version) or ``name@version`` (a unique version prefix is enough)."""
    name, _, version = spec.partition("@")
    refs = list_datasets(home).get(_name_ok(name), [])
    if not refs:
        raise DatasetError(f"no dataset named {name!r}")
    if not version:
        return refs[-1]
    matches = [r for r in refs if r.version == version or r.version.startswith(version) or r.version.split("-", 1)[-1].startswith(version)]
    if len(matches) != 1:
        raise DatasetError(f"{'no' if not matches else 'ambiguous'} version {version!r} of {name!r}")
    return matches[0]


def load_manifest(ref: DatasetRef) -> dict[str, Any]:
    try:
        return json.loads((ref.path / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DatasetError(f"{ref.path}: unreadable manifest ({exc})") from None


def iter_examples_with_file(ref: DatasetRef, manifest: Optional[dict] = None, split: Optional[str] = None, product: Optional[str] = None) -> Iterator[tuple[dict, dict]]:
    """``(manifest file entry, example)`` pairs, so callers know which file an example is in."""
    from napmem.osutil import resolve_within

    manifest = manifest or load_manifest(ref)
    for f in manifest["files"]:
        if (split and f["split"] != split) or (product and f["product"] != product):
            continue
        try:
            file_path = resolve_within(ref.path, f["path"])
        except ValueError as exc:
            raise DatasetError(f"{ref.path}: unsafe manifest path ({exc})") from None
        with file_path.open("rb") as fh:
            for line in fh:
                if line.strip():
                    yield f, json.loads(line.decode("utf-8"))


def iter_examples(ref: DatasetRef, manifest: Optional[dict] = None, split: Optional[str] = None, product: Optional[str] = None) -> Iterator[dict]:
    for _f, ex in iter_examples_with_file(ref, manifest, split, product):
        yield ex


def write_dataset(home: Path, name: str, result: CompileResult, policy: DatasetPolicy, products: tuple[str, ...]) -> tuple[DatasetRef, dict, bool]:
    """Write the compiled examples as a new immutable version (or find the identical one).

    Returns ``(ref, manifest, created)``; ``created`` is False when a version with the same
    content id already exists, in which case nothing is written.
    """
    name = _name_ok(name)
    name_dir = datasets_root(home) / name
    name_dir.mkdir(parents=True, exist_ok=True)

    files: list[dict[str, Any]] = []
    blobs: dict[str, bytes] = {}
    for split_dir, split in (("train", "train"), ("eval", "holdout")):
        for product in sorted(products):
            chosen = [e for e in result.examples if e.product == product and e.split == split]
            if not chosen:
                continue
            data = _lines(chosen)
            rel = f"{split_dir}/{product}.jsonl"
            blobs[rel] = data
            files.append({"path": rel, "split": split_dir, "product": product, "sha256": _sha(data), "bytes": len(data), "lines": len(chosen)})
    excluded_blob = b"".join(
        canonical_json({"product": x.product, "session_id": x.session_id, "reasons": list(x.reasons), "content_hash": x.content_hash, "source_event_ids": list(x.source_event_ids)}).encode("utf-8") + b"\n"
        for x in sorted(result.excluded, key=lambda x: (x.product, x.content_hash, x.reasons))
    )
    counts = result.counts()
    manifest: dict[str, Any] = {
        "manifest_version": MANIFEST_VERSION,
        "dataset": name,
        "compiler_version": COMPILER_VERSION,
        "example_schema_version": EXAMPLE_SCHEMA_VERSION,
        "policy": {"hash": policy.canonical_hash(), "values": policy.to_json()},
        "products": sorted(products),
        "inputs": {"snapshot_hash": result.snapshot_hash, "ledger_tip": result.ledger_tip, **result.corpus},
        "split": {
            "rule": {"hash_rule": "sha256('napmem-split-v1:'+group) % 10000 < holdout_bp", "holdout_bp": policy.holdout_bp, "group_by": policy.holdout_group_by},
        },
        "files": files,
        "excluded": {"file": "excluded.jsonl", "sha256": _sha(excluded_blob), "count": len(result.excluded)},
        "counts": counts,
        "warnings": sorted(set(result.warnings)),
        "split_conflicts": sorted(set(result.split_conflicts)),
        "anomaly_sessions": len(result.anomalies),
        "usage": _USAGE,
    }
    did = dataset_id(manifest)

    with device_lock(name_dir):
        for existing in _version_dirs(name_dir):
            if existing.name.endswith("-" + did[:16]):
                ref = DatasetRef(name, existing.name, existing)
                return ref, load_manifest(ref), False
        seq = len(_version_dirs(name_dir)) + 1
        version = f"{seq:04d}-{did[:16]}"
        manifest["version"] = version
        manifest["dataset_id"] = did
        manifest["created_at"] = datetime.now(timezone.utc).isoformat()

        staging = name_dir / f".staging-{os.getpid()}-{did[:8]}"
        shutil.rmtree(staging, ignore_errors=True)
        (staging / "train").mkdir(parents=True)
        (staging / "eval").mkdir()
        try:
            for rel, data in blobs.items():
                (staging / rel).write_bytes(data)
            (staging / "excluded.jsonl").write_bytes(excluded_blob)
            (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
            if not IS_WINDOWS:  # read-only: immutable in spirit; Windows relies on never rewriting
                for p in staging.rglob("*"):
                    if p.is_file():
                        os.chmod(p, 0o444)
            final = name_dir / version
            replace_atomic(staging, final)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
    return DatasetRef(name, version, name_dir / version), manifest, True
