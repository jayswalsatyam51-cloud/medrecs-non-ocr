"""Document ID helpers."""

from __future__ import annotations

import re
import uuid
from pathlib import Path

SAFE_ID_PATTERN = re.compile(r"[^a-zA-Z0-9_\-.]")


def sanitize_document_id(name: str) -> str:
    stem = Path(name).stem[:64]
    cleaned = SAFE_ID_PATTERN.sub("_", stem).strip("_")
    if not cleaned:
        cleaned = "document"
    return f"doc_{cleaned}_{uuid.uuid4().hex[:8]}"
