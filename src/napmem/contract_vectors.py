"""Cross-language contract fixtures: integrity-hash and scrubber vectors.

A non-Python runtime that emits NapMem events (CFPairAgent's TypeScript
Worker is the first) must reproduce this package's canonicalization
byte-for-byte, or ``napmem import`` will -- correctly -- reject its events.
Rather than describe the recipe in prose and hope, NapMem *generates* a
fixture file with its own code and every consumer's test suite replays it.

The files under ``tests/fixtures/contract/`` are committed. A unit test fails
if they drift from what this module generates, so changing canonicalization
(or the scrubber) is always a visible, deliberate contract change:

    python -m napmem.contract_vectors tests/fixtures/contract

Each hash vector pins one known cross-language divergence:

* timestamps are emitted with six fractional digits, or none when the
  fraction is zero (JavaScript's ``toISOString`` always emits three);
* strings are ASCII-escaped, astral characters as UTF-16 surrogate pairs;
* object keys sort by Unicode *code point* (JavaScript's default sort is by
  UTF-16 code unit, which orders astral characters before U+E000-U+FFFF);
* integers print without a fraction, ``1.0`` prints as ``1.0`` (so emitters
  must not produce floats -- use integers such as basis points).
"""

from __future__ import annotations

import json
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from napmem.events.envelope import (
    SCHEMA_VERSION,
    ArtifactRef,
    DataClassification,
    EventEnvelope,
    EventType,
    TrainingEligibility,
)
from napmem.events.hashing import compute_integrity_hash
from napmem.events.scrubber import scrub_value

CONTRACT_VERSION = 1
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)

_DEVICE = "7f3c1e9a-52b4-4f0e-9a51-0c2d8d3b6a10"
_SESSION = "01JAZ3M5Q8R2T4V6X8Z0B2D4F6"
_SHA = "a" * 64


def _micros(dt: datetime) -> int:
    return (dt - _EPOCH) // timedelta(microseconds=1)


def _dt(**kw: int) -> datetime:
    base = dict(year=2026, month=10, day=12, hour=20, minute=0, second=0, microsecond=0)
    base.update(kw)
    return datetime(**base, tzinfo=timezone.utc)


def _vector(
    name: str,
    note: str,
    *,
    event_type: EventType = EventType.MESSAGE_USER,
    observed_at: datetime | None = None,
    payload: dict[str, Any] | None = None,
    seq: int = 1,
    parent_event_id: str | None = None,
    references: list[str] | None = None,
    artifact_ref: ArtifactRef | None = None,
    classification: DataClassification = DataClassification.UNCLASSIFIED,
    training_eligible: TrainingEligibility = TrainingEligibility.UNKNOWN,
    source_harness_version: str | None = None,
) -> dict[str, Any]:
    observed_at = observed_at or _dt()
    env = EventEnvelope.create(
        event_id=f"01JAZ3M5Q8R2T4V6X8Z0B2{seq:04d}"[:26].ljust(26, "0"),
        event_type=event_type,
        device_id=_DEVICE,
        session_id=_SESSION,
        seq=seq,
        observed_at=observed_at,
        source_harness="cfpairagent",
        source_harness_version=source_harness_version,
        parent_event_id=parent_event_id,
        references=references or [],
        payload=payload or {},
        artifact_ref=artifact_ref,
        classification=classification,
        training_eligible=training_eligible,
    )
    fields = env.model_dump(mode="json")
    fields.pop("integrity_hash")
    canonical = json.dumps(fields, sort_keys=True, separators=(",", ":"), default=str)
    assert compute_integrity_hash(fields) == env.integrity_hash
    return {
        "name": name,
        "note": note,
        # False when the timestamp has sub-millisecond precision, which a
        # JavaScript Date cannot hold; JS emitters skip those vectors.
        "ts_representable_in_ms": observed_at.microsecond % 1000 == 0,
        "input": {
            "event_id": env.event_id,
            "schema_version": env.schema_version,
            "event_type": env.event_type.value,
            "device_id": env.device_id,
            "session_id": env.session_id,
            "seq": env.seq,
            "observed_at_epoch_micros": _micros(observed_at),
            "source_harness": env.source_harness,
            "source_harness_version": env.source_harness_version,
            "parent_event_id": env.parent_event_id,
            "references": list(env.references),
            "payload": payload or {},
            "artifact_ref": (
                {"sha256": artifact_ref.sha256, "size": artifact_ref.size, "content_type": artifact_ref.content_type}
                if artifact_ref
                else None
            ),
            "classification": env.classification.value,
            "training_eligible": env.training_eligible.value,
        },
        "canonical": canonical,
        "integrity_hash": env.integrity_hash,
        "line": env.model_dump_json(),
    }


def hash_vectors() -> list[dict[str, Any]]:
    return [
        _vector("ascii-basic", "Plain ASCII payload, whole-second timestamp.", payload={"text": "hello"}),
        _vector(
            "timestamp-millis",
            "Millisecond fraction is padded to six digits (.123 -> .123000). JS toISOString gives .123.",
            observed_at=_dt(microsecond=123_000),
        ),
        _vector(
            "timestamp-whole-second",
            "Zero fraction is DROPPED entirely (no .000000). JS toISOString gives .000.",
            observed_at=_dt(),
        ),
        _vector(
            "timestamp-micros",
            "Sub-millisecond precision; not representable by a JS Date.",
            observed_at=_dt(microsecond=123_456),
        ),
        _vector(
            "timestamp-single-micro",
            "Smallest non-zero fraction keeps all six digits.",
            observed_at=_dt(microsecond=1),
        ),
        _vector(
            "non-ascii-bmp",
            "BMP non-ASCII is \\uXXXX-escaped with lowercase hex.",
            payload={"text": "café → ✓ ñ"},
        ),
        _vector(
            "non-ascii-astral",
            "Astral characters are escaped as a UTF-16 surrogate pair.",
            payload={"text": "ok 😀 𝒳"},
        ),
        _vector(
            "key-order-code-point",
            "Keys sort by code point: U+FFFF sorts BEFORE U+1F600 (JS default sort reverses them).",
            payload={"\U0001f600": 1, "￿": 2, "z": 3, "é": 4, "A": 5, "a": 6},
        ),
        _vector(
            "nested-and-types",
            "Nested objects/arrays, booleans, null, empty containers, negative and large-ish integers.",
            payload={
                "b": True,
                "n": None,
                "neg": -7,
                "big": 2147483648,
                "empty_obj": {},
                "empty_arr": [],
                "nested": {"z": [1, {"y": False, "x": None}], "a": "s"},
            },
        ),
        _vector(
            "string-escapes",
            "Quotes, backslash, short escapes, other control chars and DEL as \\u00XX; '/' stays raw.",
            payload={"s": 'q"b\\ n\n t\t r\r bs\b ff\f ctl\x01\x1f del\x7f slash/'},
        ),
        _vector(
            "refs-and-artifact",
            "parent_event_id, references and artifact_ref populated.",
            event_type=EventType.TOOL_COMPLETED,
            seq=2,
            parent_event_id="01JAZ3M5Q8R2T4V6X8Z0B20001",
            references=["01JAZ3M5Q8R2T4V6X8Z0B20001"],
            artifact_ref=ArtifactRef(sha256=_SHA, size=42, content_type="application/json"),
            payload={"tool": "readGithubFile", "ok": True, "duration_ms": 87},
            source_harness_version="1.0.0+think.0.10.0",
        ),
        _vector(
            "classification-and-eligibility",
            "Non-default classification and training eligibility.",
            classification=DataClassification.SENSITIVE,
            training_eligible=TrainingEligibility.INELIGIBLE,
            payload={"text": "x"},
        ),
        _vector(
            "decision-made",
            "decision.made: integers only (basis points, ms, micro-USD), never floats.",
            event_type=EventType.DECISION_MADE,
            seq=3,
            parent_event_id="01JAZ3M5Q8R2T4V6X8Z0B20001",
            payload={
                "decision_id": "01JAZ3M5Q8R2T4V6X8Z0B20003",
                "turn_id": "01JAZ3M5Q8R2T4V6X8Z0B20002",
                "decision_type": "memory_gate",
                "decision_schema_version": 1,
                "provider": "snap",
                "model": "subq-snap-preview",
                "mode": "shadow",
                "status": "ok",
                "decision": {"needs_memory": True, "scope": "repository"},
                "confidence_bp": 8725,
                "alternatives": [{"needs_memory": True, "scope": "mixed"}],
                "latency_ms": 412,
                "input_tokens": 318,
                "cost_micro_usd": 0,
                "applied": False,
                "fallback_used": None,
                "input_context_ref": _SHA,
            },
        ),
        _vector(
            "decision-labeled",
            "decision.labeled: an annotation referencing the decision event.",
            event_type=EventType.DECISION_LABELED,
            seq=4,
            references=["01JAZ3M5Q8R2T4V6X8Z0B20003"],
            payload={
                "target_event_id": "01JAZ3M5Q8R2T4V6X8Z0B20003",
                "expected_decision": {"needs_memory": False, "scope": "none"},
                "label_source": "ui",
                "note": "trivial rename, no memory needed",
            },
        ),
        _vector(
            "memory-recalled",
            "memory.recalled: result ids and a withheld-results artifact ref.",
            event_type=EventType.MEMORY_RECALLED,
            seq=5,
            payload={
                "turn_id": "01JAZ3M5Q8R2T4V6X8Z0B20002",
                "bank_id": "repo--segfahlt--cfpairagent",
                "budget": "low",
                "status": "ok",
                "latency_ms": 131,
                "result_count": 2,
                "result_ids": ["12c398e6-f3d3-4ddc-b6fd-3fc2fa609147", "9bfc7065-0553-458a-97c5-8eed273b16d5"],
                "used": True,
            },
        ),
        _vector(
            "memory-retained",
            "memory.retained: append-mode retain keyed by the NapMem session id.",
            event_type=EventType.MEMORY_RETAINED,
            seq=6,
            payload={
                "turn_id": "01JAZ3M5Q8R2T4V6X8Z0B20002",
                "bank_id": "repo--segfahlt--cfpairagent",
                "document_id": _SESSION,
                "update_mode": "append",
                "source_event_ids": ["01JAZ3M5Q8R2T4V6X8Z0B20001"],
                "status": "submitted",
                "operation_id": None,
            },
        ),
    ]


def scrubber_vectors() -> list[dict[str, Any]]:
    """Inputs and the exact scrubbed output of the current regex scrubber."""
    cases: list[tuple[str, str, Any]] = [
        ("aws-access-key-id", "key AKIAABCDEFGHIJKLMNOP end", None),
        ("aws-sts-key-id", "ASIAABCDEFGHIJKLMNOP", None),
        ("openai-style-key", "use sk-abcdefghijklmnop1234 now", None),
        ("github-token-ghp", "token ghp_abcdefghijklmnopqrstuvwx", None),
        ("github-token-gho", "gho_abcdefghijklmnopqrstuvwxyz0123", None),
        ("bearer-token", "Authorization: Bearer abcdef0123456789abcdef", None),
        ("bearer-case-insensitive", "authorization: bearer ABCDEF0123456789abcdef==", None),
        (
            "pem-private-key",
            "-----BEGIN RSA PRIVATE KEY-----\nMIIEow\nabc\n-----END RSA PRIVATE KEY-----",
            None,
        ),
        ("aws-secret-40-char-run", "secret wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY end", None),
        (
            "KNOWN-OVER-REDACTION-git-sha",
            "commit 0123456789abcdef0123456789abcdef01234567 fixes it",
            "A 40-hex git commit SHA matches the aws_secret_access_key pattern and is redacted. "
            "Recorded as-is so ports reproduce current behaviour; see docs/privacy.md.",
        ),
        (
            "unicode-before-key-no-boundary",
            "éAKIAABCDEFGHIJKLMNOP",
            "Python's \b is Unicode-aware: a letter like U+00E9 is a word character, so there is no "
            "boundary and nothing is redacted. JavaScript's \b is ASCII-only and would redact; ports "
            "must use Unicode-aware lookarounds.",
        ),
        (
            "unicode-after-key-no-boundary",
            "AKIAABCDEFGHIJKLMNOPé",
            "Same, trailing side.",
        ),
        ("benign-text", "nothing secret here, just words and a short sk-abc", None),
        ("nested-structure", {"a": ["ghp_abcdefghijklmnopqrstuvwx", {"b": "ok"}], "n": 1, "t": True}, None),
    ]
    out: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        for name, value, note in cases:
            out.append(
                {
                    "name": name,
                    "note": note,
                    "input": value,
                    "expected": scrub_value(value, "01JAZ3M5Q8R2T4V6X8Z0B20000", home=home),
                }
            )
    return out


def _dump(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True) + "\n"


def render_fixtures() -> dict[str, str]:
    """Return ``{filename: contents}`` for every committed contract fixture."""
    return {
        "hash_vectors.json": _dump(
            {
                "contract_version": CONTRACT_VERSION,
                "envelope_schema_version": SCHEMA_VERSION,
                "recipe": (
                    "sha256(utf8(json.dumps(fields_minus_integrity_hash, sort_keys=True, "
                    "separators=(',', ':'), ensure_ascii=True)))"
                ),
                "vectors": hash_vectors(),
            }
        ),
        "scrubber_vectors.json": _dump(
            {"contract_version": CONTRACT_VERSION, "vectors": scrubber_vectors()}
        ),
    }


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: python -m napmem.contract_vectors <output-dir>", file=sys.stderr)
        return 2
    out = Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name, text in render_fixtures().items():
        (out / name).write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {out / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
