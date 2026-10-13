"""The committed cross-language contract fixtures must match the code.

If one of these fails you have changed canonicalization or the scrubber.
That is a *contract change*: every non-Python emitter (CFPairAgent today) must
be updated against the regenerated fixtures. Regenerate with:

    python -m napmem.contract_vectors tests/fixtures/contract
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from napmem.contract_vectors import render_fixtures
from napmem.events.envelope import EventEnvelope
from napmem.events.hashing import compute_integrity_hash
from napmem.events.scrubber import scrub_value

CONTRACT_DIR = Path(__file__).parent.parent / "fixtures" / "contract"


def _load(name: str) -> dict:
    return json.loads((CONTRACT_DIR / name).read_text(encoding="utf-8"))


def test_committed_fixtures_match_generator():
    for filename, expected in render_fixtures().items():
        committed = (CONTRACT_DIR / filename).read_bytes().decode("utf-8")
        assert committed == expected, (
            f"{filename} is stale. Regenerate: "
            f"python -m napmem.contract_vectors tests/fixtures/contract"
        )


def test_fixtures_are_ascii_and_lf_only():
    for filename in ("hash_vectors.json", "scrubber_vectors.json"):
        raw = (CONTRACT_DIR / filename).read_bytes()
        assert raw.isascii(), "fixtures must be ASCII (non-ASCII is \\u-escaped) so every toolchain reads them identically"
        assert b"\r" not in raw


@pytest.mark.parametrize("vector", _load("hash_vectors.json")["vectors"], ids=lambda v: v["name"])
def test_hash_vector_is_reproducible_from_the_raw_line_alone(vector):
    """The documented recipe, applied to nothing but the JSONL line, reproduces the hash."""
    raw = json.loads(vector["line"])
    claimed = raw.pop("integrity_hash")
    assert claimed == vector["integrity_hash"]
    assert compute_integrity_hash(raw) == claimed
    # ...and the recorded canonical string is exactly what gets hashed.
    assert json.dumps(raw, sort_keys=True, separators=(",", ":")) == vector["canonical"]


@pytest.mark.parametrize("vector", _load("hash_vectors.json")["vectors"], ids=lambda v: v["name"])
def test_hash_vector_line_round_trips_through_the_model(vector):
    env = EventEnvelope.model_validate_json(vector["line"])
    assert env.verify_integrity()
    assert env.model_dump_json() == vector["line"]


def _by_name(name: str) -> dict:
    return next(v for v in _load("hash_vectors.json")["vectors"] if v["name"] == name)


def test_vectors_pin_the_known_cross_language_pitfalls():
    millis = _by_name("timestamp-millis")["canonical"]
    assert '"observed_at":"2026-10-12T20:00:00.123000Z"' in millis

    whole = _by_name("timestamp-whole-second")["canonical"]
    assert '"observed_at":"2026-10-12T20:00:00Z"' in whole

    astral = _by_name("non-ascii-astral")["canonical"]
    assert "\\ud83d\\ude00" in astral and "\\ud835\\udcb3" in astral

    bmp = _by_name("non-ascii-bmp")["canonical"]
    assert "caf\\u00e9 \\u2192 \\u2713" in bmp

    # Code-point order: U+FFFF precedes U+1F600 (whose first UTF-16 unit is 0xD83D < 0xFFFF).
    keys = _by_name("key-order-code-point")["canonical"]
    assert keys.index("\\uffff") < keys.index("\\ud83d\\ude00")


def test_decision_vectors_contain_no_floats():
    for name in ("decision-made", "decision-labeled", "memory-recalled", "memory-retained"):
        payload = _by_name(name)["input"]["payload"]

        def walk(value):
            assert not isinstance(value, float), f"{name}: float in payload ({value!r})"
            if isinstance(value, dict):
                for v in value.values():
                    walk(v)
            elif isinstance(value, list):
                for v in value:
                    walk(v)

        walk(payload)


@pytest.mark.parametrize("vector", _load("scrubber_vectors.json")["vectors"], ids=lambda v: v["name"])
def test_scrubber_vector_reproduces(vector, tmp_path: Path):
    assert scrub_value(vector["input"], "ev", home=tmp_path) == vector["expected"]
