from __future__ import annotations

import threading
from pathlib import Path

import pytest

from napmem.sequence import DeviceSequence, SequenceCorruptionError


def test_starts_at_one_and_increments(tmp_path: Path):
    seq = DeviceSequence(tmp_path / "dev.state")
    assert seq.next() == 1
    assert seq.next() == 2
    assert seq.next() == 3


def test_fixed_width_on_disk(tmp_path: Path):
    path = tmp_path / "dev.state"
    seq = DeviceSequence(path)
    seq.next()
    raw = path.read_bytes()
    assert len(raw) == 20
    assert raw == b"00000000000000000001"


def test_persists_across_simulated_restart(tmp_path: Path):
    path = tmp_path / "dev.state"
    seq1 = DeviceSequence(path)
    for _ in range(5):
        seq1.next()

    # simulate process restart: a brand new DeviceSequence over the same file
    seq2 = DeviceSequence(path)
    assert seq2.next() == 6
    assert seq2.next() == 7


def test_peek_does_not_increment(tmp_path: Path):
    seq = DeviceSequence(tmp_path / "dev.state")
    seq.next()
    seq.next()
    assert seq.peek() == 2
    assert seq.peek() == 2
    assert seq.next() == 3


def test_peek_on_unset_file_is_zero(tmp_path: Path):
    seq = DeviceSequence(tmp_path / "dev.state")
    assert seq.peek() == 0


def test_corrupted_state_file_raises_loudly(tmp_path: Path):
    path = tmp_path / "dev.state"
    path.write_bytes(b"not-a-number--------")  # 21 bytes, non-numeric
    seq = DeviceSequence(path)
    with pytest.raises(SequenceCorruptionError):
        seq.next()


def test_wrong_width_raises(tmp_path: Path):
    path = tmp_path / "dev.state"
    path.write_bytes(b"123")  # valid digits but wrong width
    seq = DeviceSequence(path)
    with pytest.raises(SequenceCorruptionError):
        seq.next()


def test_concurrent_threads_produce_no_duplicates_or_regressions(tmp_path: Path):
    path = tmp_path / "dev.state"
    seq = DeviceSequence(path)

    n_threads = 16
    n_per_thread = 50
    results: list[int] = []
    lock = threading.Lock()

    def worker():
        local = []
        for _ in range(n_per_thread):
            local.append(seq.next())
        with lock:
            results.extend(local)

    threads = [threading.Thread(target=worker) for _ in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(results) == n_threads * n_per_thread
    assert len(set(results)) == len(results), "duplicate sequence numbers observed"
    assert sorted(results) == list(range(1, n_threads * n_per_thread + 1)), "gap or regression observed"
