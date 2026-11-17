"""Text rendering of artifact bodies, shared by extraction and the memory index."""

from __future__ import annotations

import json

JSON_CONTENT_TYPES = {"application/json"}


def normalize_content_type(content_type: str | None) -> str:
    return (content_type or "").split(";")[0].strip().lower()


def is_textual(content_type: str | None) -> bool:
    ct = normalize_content_type(content_type)
    return ct.startswith("text/") or ct in JSON_CONTENT_TYPES


def render_artifact_text(content_type: str | None, data: bytes) -> str:
    """Text form of a textual artifact body.

    ``application/json`` is re-serialized compactly (OpenHands stores tool
    actions/observations that way); invalid JSON is shown as the raw text it is.
    """
    text = data.decode("utf-8", errors="replace")
    if normalize_content_type(content_type) in JSON_CONTENT_TYPES:
        try:
            text = json.dumps(json.loads(text), ensure_ascii=False, separators=(",", ":"))
        except ValueError:
            pass
    return text
