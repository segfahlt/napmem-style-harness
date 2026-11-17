from __future__ import annotations

import os

import pytest
import stat
from pathlib import Path

from napmem.device import get_or_create_device_identity


def test_creates_home_and_device_json(napmem_home: Path):
    assert not napmem_home.exists()
    identity = get_or_create_device_identity(napmem_home)
    assert napmem_home.is_dir()
    device_file = napmem_home / "device.json"
    assert device_file.exists()
    assert identity.device_id
    assert identity.created_at


@pytest.mark.skipif(os.name == "nt", reason="POSIX mode bits; Windows access is governed by ACLs")
def test_permissions_are_restrictive(napmem_home: Path):
    get_or_create_device_identity(napmem_home)
    home_mode = stat.S_IMODE(napmem_home.stat().st_mode)
    file_mode = stat.S_IMODE((napmem_home / "device.json").stat().st_mode)
    assert home_mode == 0o700
    assert file_mode == 0o600


def test_idempotent_across_calls(napmem_home: Path):
    first = get_or_create_device_identity(napmem_home)
    second = get_or_create_device_identity(napmem_home)
    assert first.device_id == second.device_id
    assert first.created_at == second.created_at


def test_device_id_not_derived_from_hostname(napmem_home: Path, monkeypatch):
    import socket

    identity = get_or_create_device_identity(napmem_home)
    assert socket.gethostname() not in identity.device_id


def test_device_id_is_uuid4_format(napmem_home: Path):
    import uuid

    identity = get_or_create_device_identity(napmem_home)
    parsed = uuid.UUID(identity.device_id)
    assert parsed.version == 4
