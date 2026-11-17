from __future__ import annotations

import json
from pathlib import Path

from napmem.config import capture_errors_log
from napmem.events.scrubber import scrub_bytes, scrub_payload, scrub_value


def _log_entries(home: Path) -> list[dict]:
    path = capture_errors_log(home)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_aws_access_key_redacted(napmem_home: Path):
    text = "key is AKIAABCDEFGHIJKLMNOP end"
    result = scrub_value(text, "ev-1", home=napmem_home)
    assert "AKIAABCDEFGHIJKLMNOP" not in result
    assert "[REDACTED:aws_access_key_id]" in result


def test_openai_style_key_redacted(napmem_home: Path):
    text = "token=sk-abcdefghijklmnopqrstuvwxyz1234"
    result = scrub_value(text, "ev-1", home=napmem_home)
    assert "sk-abcdefghijklmnopqrstuvwxyz1234" not in result
    assert "[REDACTED:openai_style_secret_key]" in result


def test_github_token_redacted(napmem_home: Path):
    text = "auth ghp_1234567890abcdefghijklmnopqrstuvwx"
    result = scrub_value(text, "ev-1", home=napmem_home)
    assert "ghp_1234567890abcdefghijklmnopqrstuvwx" not in result
    assert "[REDACTED:github_token]" in result


def test_bearer_token_redacted(napmem_home: Path):
    text = "Authorization: Bearer abcdefghijklmnopqrstuvwxyz012345"
    result = scrub_value(text, "ev-1", home=napmem_home)
    assert "abcdefghijklmnopqrstuvwxyz012345" not in result
    assert "[REDACTED:bearer_token]" in result


def test_pem_private_key_block_redacted(napmem_home: Path):
    text = (
        "before\n-----BEGIN RSA PRIVATE KEY-----\n"
        "MIIEowIBAAKCAQEA1234567890abcdef\n"
        "-----END RSA PRIVATE KEY-----\nafter"
    )
    result = scrub_value(text, "ev-1", home=napmem_home)
    assert "MIIEowIBAAKCAQEA1234567890abcdef" not in result
    assert "[REDACTED:pem_private_key_block]" in result
    assert "before" in result and "after" in result


def test_nested_payload_scrubbed(napmem_home: Path):
    payload = {
        "outer": {"inner": ["safe text", "AKIAABCDEFGHIJKLMNOP"]},
        "count": 5,
        "flag": True,
    }
    result = scrub_payload(payload, "ev-1", home=napmem_home)
    assert result["count"] == 5
    assert result["flag"] is True
    assert "AKIAABCDEFGHIJKLMNOP" not in result["outer"]["inner"][1]
    assert result["outer"]["inner"][0] == "safe text"


def test_scrub_bytes_utf8(napmem_home: Path):
    data = b"secret: AKIAABCDEFGHIJKLMNOP"
    result = scrub_bytes(data, "ev-1", home=napmem_home)
    assert b"AKIAABCDEFGHIJKLMNOP" not in result
    assert b"[REDACTED:aws_access_key_id]" in result


def test_scrub_bytes_non_utf8_passed_through(napmem_home: Path):
    data = b"\xff\xfe\x00\x01binary"
    result = scrub_bytes(data, "ev-1", home=napmem_home)
    assert result == data


def test_redaction_is_audited_without_leaking_matched_text(napmem_home: Path):
    text = "secret AKIAABCDEFGHIJKLMNOP here"
    scrub_value(text, "ev-42", home=napmem_home)
    entries = _log_entries(napmem_home)
    redaction_entries = [e for e in entries if e.get("type") == "redaction"]
    assert len(redaction_entries) == 1
    entry = redaction_entries[0]
    assert entry["pattern"] == "aws_access_key_id"
    assert entry["event_id"] == "ev-42"
    assert "AKIAABCDEFGHIJKLMNOP" not in json.dumps(entry)


def test_clean_text_unmodified_and_not_logged(napmem_home: Path):
    text = "nothing sensitive here at all"
    result = scrub_value(text, "ev-1", home=napmem_home)
    assert result == text
    assert _log_entries(napmem_home) == []
