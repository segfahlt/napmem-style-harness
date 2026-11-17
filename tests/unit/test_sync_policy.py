from __future__ import annotations

import os
import json
from pathlib import Path

import pytest

from napmem.config import sync_policy_file
from napmem.events.envelope import DataClassification, EventEnvelope, EventType
from napmem.sync.policy import (
    PolicyError,
    PolicyGate,
    SyncPolicy,
    load_policy,
    parse_policy,
    save_policy,
)

UNCLASS = SyncPolicy(frozenset({DataClassification.UNCLASSIFIED}))
SECRET = "gh" + "p_" + "abcdefghijklmnopqrstuvwxyz0123"


def _ev(i=1, classification=DataClassification.UNCLASSIFIED, payload=None, artifact=None):
    from datetime import datetime, timezone

    from napmem.events.envelope import ArtifactRef

    return EventEnvelope.create(
        event_id=f"01JC0000000000000000{i:06d}",
        event_type=EventType.MESSAGE_USER,
        device_id="dev",
        session_id="01JC0SESSION000000000000AB",
        seq=i,
        observed_at=datetime(2026, 10, 12, 20, 0, i, tzinfo=timezone.utc),
        source_harness="t",
        payload=payload or {"text": "hello"},
        classification=classification,
        artifact_ref=ArtifactRef(sha256=artifact[0], size=len(artifact[1]), content_type="text/plain") if artifact else None,
    )


def _reader(blobs):
    return lambda sha: blobs.get(sha)


def test_no_policy_file_blocks_everything(napmem_home: Path):
    gate = PolicyGate(load_policy(napmem_home))
    decision = gate([_ev()], _reader({}))
    assert not decision.allow and "no classification is allowed" in decision.reason


def test_opt_in_allows_clean_unclassified():
    assert PolicyGate(UNCLASS)([_ev()], _reader({})).allow


@pytest.mark.parametrize("cls", [DataClassification.SENSITIVE, DataClassification.EXCLUDED])
def test_sensitive_and_excluded_are_blocked_even_in_a_mixed_segment(cls):
    decision = PolicyGate(UNCLASS)([_ev(1), _ev(2, classification=cls)], _reader({}))
    assert not decision.allow and cls.value in decision.reason


@pytest.mark.parametrize("cls", ["sensitive", "excluded"])
def test_policy_file_cannot_allow_sensitive_or_excluded(cls):
    with pytest.raises(PolicyError, match="can never be allowed"):
        parse_policy({"allow_classifications": [cls]})


@pytest.mark.parametrize(
    "raw", [[], {"allow_classifications": "unclassified"}, {"allow_classifications": ["bogus"]}, {"allow_binary_artifacts": "yes"}]
)
def test_malformed_policy_is_rejected(raw):
    with pytest.raises(PolicyError):
        parse_policy(raw)


def test_secret_in_payload_blocks_without_echoing_it():
    decision = PolicyGate(UNCLASS)([_ev(payload={"text": f"token {SECRET}"})], _reader({}))
    assert not decision.allow and "github_token" in decision.reason
    assert SECRET not in decision.reason


def test_secret_in_artifact_blocks():
    sha = "a" * 64
    decision = PolicyGate(UNCLASS)([_ev(artifact=(sha, b"x"))], _reader({sha: f"key={SECRET}".encode()}))
    assert not decision.allow and "artifact matches" in decision.reason


def test_binary_artifact_blocked_unless_allowed():
    sha = "b" * 64
    blobs = {sha: b"\xff\xfe\x00binary"}
    assert not PolicyGate(UNCLASS)([_ev(artifact=(sha, b"x"))], _reader(blobs)).allow
    permissive = SyncPolicy(frozenset({DataClassification.UNCLASSIFIED}), allow_binary_artifacts=True)
    assert PolicyGate(permissive)([_ev(artifact=(sha, b"x"))], _reader(blobs)).allow


def test_withheld_artifact_does_not_block():
    sha = "c" * 64
    assert PolicyGate(UNCLASS)([_ev(artifact=(sha, b"x"))], _reader({})).allow


def test_save_and_load_round_trip(napmem_home: Path):
    save_policy(UNCLASS, napmem_home)
    assert load_policy(napmem_home) == UNCLASS
    if os.name != "nt":  # POSIX mode bits; Windows uses ACLs
        assert oct(sync_policy_file(napmem_home).stat().st_mode & 0o777) == "0o600"


def test_corrupt_policy_file_raises_not_allows(napmem_home: Path):
    path = sync_policy_file(napmem_home)
    path.parent.mkdir(parents=True)
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(PolicyError):
        load_policy(napmem_home)
