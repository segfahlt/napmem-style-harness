"""Basic regex secret scrubber.

Decided scope (see the Phase 1 plan): basic pattern-based scrubbing now,
applied to every string field in an event's ``payload`` and to
``large_payload`` bytes *before either touches disk* (segment or artifact
store). Full classification/redaction is Phase 3's job (the dataset
compiler); this is cheap, local insurance for local-first capture that will
eventually get synchronized off the device.

Matches are replaced with a fixed ``[REDACTED:<pattern-name>]`` marker.
Every redaction is itself logged (pattern name + event_id only -- never the
matched text) via :func:`napmem.config.append_capture_log`, so scrubbing
activity is auditable without the audit log itself becoming a secret leak.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from napmem.config import append_capture_log

# Each pattern is (name, compiled regex). Order matters only for overlapping
# matches within a single string, which `re.sub` resolves left-to-right.
_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("aws_access_key_id", re.compile(r"\b(AKIA|ASIA)[0-9A-Z]{16}\b")),
    (
        "aws_secret_access_key",
        re.compile(r"(?<![A-Za-z0-9/+=])[A-Za-z0-9/+=]{40}(?![A-Za-z0-9/+=])"),
    ),
    (
        "openai_style_secret_key",
        re.compile(r"\bsk-(?:(?:proj|svcacct|admin|ant-api\d+)-)?[A-Za-z0-9_-]{16,}\b"),
    ),
    (
        "github_token",
        re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
    ),
    (
        "bearer_token",
        re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]{16,}=*", re.IGNORECASE),
    ),
    (
        "pem_private_key_block",
        re.compile(
            r"-----BEGIN (?:(?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY|PGP PRIVATE KEY BLOCK)-----"
            r".*?"
            r"-----END (?:(?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY|PGP PRIVATE KEY BLOCK)-----",
            re.DOTALL,
        ),
    ),
]


def find_secret_patterns(value: Any) -> list[str]:
    """Names of scrubber patterns that still match anywhere inside ``value``.

    Pure detection: no redaction and no audit-log writes. Used by the sync
    upload gate to re-scan stored content against the *current* pattern set --
    content captured before a pattern existed, or imported without scrubbing,
    would otherwise leave the machine unchecked. Recurses into dicts/lists.
    """
    found: list[str] = []

    def _walk(v: Any) -> None:
        if isinstance(v, str):
            for name, pattern in _PATTERNS:
                if name not in found and pattern.search(v):
                    found.append(name)
        elif isinstance(v, dict):
            for k, item in v.items():
                _walk(k)
                _walk(item)
        elif isinstance(v, (list, tuple)):
            for item in v:
                _walk(item)

    _walk(value)
    return found


def redact_pure(value: Any) -> tuple[Any, list[str]]:
    """Redact every pattern match inside ``value``; returns ``(redacted, pattern names)``.

    Unlike :func:`scrub_value` this writes no audit-log entries and touches no
    files, so batch jobs (the dataset compiler) can call it freely. The markers are
    the same ``[REDACTED:<pattern>]`` text. Recurses into dicts/lists/tuples.
    """
    hits: list[str] = []

    def _walk(v: Any) -> Any:
        if isinstance(v, str):
            for name, pattern in _PATTERNS:
                v, n = pattern.subn(f"[REDACTED:{name}]", v)
                if n and name not in hits:
                    hits.append(name)
            return v
        if isinstance(v, dict):
            return {_walk(k) if isinstance(k, str) else k: _walk(x) for k, x in v.items()}
        if isinstance(v, list):
            return [_walk(x) for x in v]
        if isinstance(v, tuple):
            return tuple(_walk(x) for x in v)
        return v

    return _walk(value), hits


def _redact_string(text: str, event_id: str, home: Path | None) -> str:
    for name, pattern in _PATTERNS:
        def _replace(match: re.Match[str], _name: str = name) -> str:
            append_capture_log(
                {"type": "redaction", "pattern": _name, "event_id": event_id},
                home=home,
            )
            return f"[REDACTED:{_name}]"

        text = pattern.sub(_replace, text)
    return text


def scrub_value(value: Any, event_id: str, home: Path | None = None) -> Any:
    """Recursively scrub string fields inside dicts/lists/tuples; pass everything else through."""
    if isinstance(value, str):
        return _redact_string(value, event_id, home)
    if isinstance(value, dict):
        return {
            _redact_string(k, event_id, home) if isinstance(k, str) else k: scrub_value(v, event_id, home)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [scrub_value(v, event_id, home) for v in value]
    if isinstance(value, tuple):
        return tuple(scrub_value(v, event_id, home) for v in value)
    return value


def scrub_payload(payload: dict[str, Any], event_id: str, home: Path | None = None) -> dict[str, Any]:
    """Scrub every string field in an event payload dict."""
    return scrub_value(payload, event_id, home)


def scrub_bytes(data: bytes, event_id: str, home: Path | None = None) -> bytes:
    """Scrub a large_payload's bytes, if it decodes as UTF-8 text.

    Binary payloads (e.g. images) can't be safely scanned for text patterns
    without risking corruption, so non-UTF-8 bytes are passed through
    unscrubbed. This mirrors the Phase 1 scope decision: basic insurance for
    the common case (patches, command output, logs), not a general-purpose
    binary redactor.
    """
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        if b"\x00" in data:
            return data
        # Text with occasional non-UTF-8 bytes (e.g. terminal output): scrub
        # using surrogateescape so non-UTF-8 bytes round-trip untouched while
        # ASCII secret patterns are still redacted.
        text = data.decode("utf-8", errors="surrogateescape")
        return _redact_string(text, event_id, home).encode("utf-8", errors="surrogateescape")
    return _redact_string(text, event_id, home).encode("utf-8")
