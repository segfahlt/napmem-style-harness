from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from napmem.locking import device_lock


def test_mutual_exclusion_across_threads(tmp_path: Path):
    order: list[str] = []

    def hold_lock(name: str, hold_seconds: float):
        with device_lock(tmp_path):
            order.append(f"{name}-start")
            time.sleep(hold_seconds)
            order.append(f"{name}-end")

    t1 = threading.Thread(target=hold_lock, args=("a", 0.05))
    t2 = threading.Thread(target=hold_lock, args=("b", 0.0))
    t1.start()
    time.sleep(0.01)  # ensure t1 grabs the lock first
    t2.start()
    t1.join()
    t2.join()

    # b must not start until a has ended -- no interleaving of critical sections
    a_end = order.index("a-end")
    b_start = order.index("b-start")
    assert a_end < b_start


def test_lock_file_created(tmp_path: Path):
    with device_lock(tmp_path):
        pass
    assert (tmp_path / ".write.lock").exists()


def test_timeout_raises_when_held(tmp_path: Path):
    holder_ready = threading.Event()
    release = threading.Event()

    def hold():
        with device_lock(tmp_path):
            holder_ready.set()
            release.wait(timeout=2)

    t = threading.Thread(target=hold)
    t.start()
    holder_ready.wait(timeout=2)
    try:
        with pytest.raises(TimeoutError):
            with device_lock(tmp_path, timeout=0.1):
                pass
    finally:
        release.set()
        t.join()
