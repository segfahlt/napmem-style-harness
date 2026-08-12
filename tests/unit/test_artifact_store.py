from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from napmem.artifacts.store import ArtifactCorruptionError, ArtifactStore


def test_put_get_round_trip(tmp_path: Path):
    store = ArtifactStore(tmp_path)
    data = b"hello world"
    ref = store.put(data, "text/plain")
    assert ref.sha256 == hashlib.sha256(data).hexdigest()
    assert ref.size == len(data)
    assert ref.content_type == "text/plain"
    assert store.get(ref.sha256) == data


def test_layout_is_sha256_prefix_sharded(tmp_path: Path):
    store = ArtifactStore(tmp_path)
    data = b"some content"
    ref = store.put(data, "text/plain")
    expected_path = tmp_path / ref.sha256[:2] / ref.sha256
    assert expected_path.exists()
    assert expected_path.read_bytes() == data


def test_put_is_idempotent(tmp_path: Path):
    store = ArtifactStore(tmp_path)
    data = b"identical bytes"
    ref1 = store.put(data, "text/plain")
    mtime1 = (tmp_path / ref1.sha256[:2] / ref1.sha256).stat().st_mtime_ns
    ref2 = store.put(data, "text/plain")
    assert ref1.sha256 == ref2.sha256
    mtime2 = (tmp_path / ref2.sha256[:2] / ref2.sha256).stat().st_mtime_ns
    assert mtime1 == mtime2  # not rewritten


def test_different_content_different_hash(tmp_path: Path):
    store = ArtifactStore(tmp_path)
    ref1 = store.put(b"a", "text/plain")
    ref2 = store.put(b"b", "text/plain")
    assert ref1.sha256 != ref2.sha256


def test_get_detects_corruption(tmp_path: Path):
    store = ArtifactStore(tmp_path)
    ref = store.put(b"original", "text/plain")
    path = tmp_path / ref.sha256[:2] / ref.sha256
    path.write_bytes(b"corrupted!!")
    with pytest.raises(ArtifactCorruptionError):
        store.get(ref.sha256, verify=True)
    # unverified read still works (caller explicitly opted out)
    assert store.get(ref.sha256, verify=False) == b"corrupted!!"


def test_exists(tmp_path: Path):
    store = ArtifactStore(tmp_path)
    ref = store.put(b"x", "text/plain")
    assert store.exists(ref.sha256)
    assert not store.exists("0" * 64)
