"""Turn LLM structured JSON into readable markdown for JSON export."""

from __future__ import annotations

import json
from typing import Any


def structured_to_markdown(data: dict[str, Any]) -> str:
    """Render structured medical crop extraction as markdown."""
    parts: list[str] = []

    ctype = data.get("content_type")
    if ctype:
        parts.append(f"**Type:** {ctype}")

    ctx = data.get("page_context")
    if ctx:
        parts.append(f"**Context:** {ctx}")

    for sec in data.get("sections") or []:
        if not isinstance(sec, dict):
            continue
        label = sec.get("label") or "Section"
        text = (sec.get("text") or "").strip()
        if text:
            parts.append(f"### {label}\n{text}")

    for i, table in enumerate(data.get("tables") or [], start=1):
        if not isinstance(table, dict):
            continue
        title = table.get("title") or f"Table {i}"
        headers = table.get("headers") or []
        rows = table.get("rows") or []
        parts.append(f"### {title}")
        if headers:
            parts.append("| " + " | ".join(str(h) for h in headers) + " |")
            parts.append("| " + " | ".join("---" for _ in headers) + " |")
            for row in rows:
                if isinstance(row, list):
                    cells = [str(c) for c in row]
                    while len(cells) < len(headers):
                        cells.append("")
                    parts.append("| " + " | ".join(cells[: len(headers)]) + " |")
        elif rows:
            for row in rows:
                if isinstance(row, list):
                    parts.append("| " + " | ".join(str(c) for c in row) + " |")

    kvs = data.get("key_values") or []
    if kvs:
        parts.append("### Key values")
        for kv in kvs:
            if isinstance(kv, dict) and kv.get("key"):
                parts.append(f"- **{kv['key']}:** {kv.get('value', '')}")

    full = (data.get("full_text") or "").strip()
    if full and not parts:
        parts.append(full)
    elif full:
        parts.append("### Full text\n" + full)

    return "\n\n".join(parts).strip() or full or json.dumps(data, ensure_ascii=False)


def parse_structured_response(raw: str) -> dict[str, Any]:
    """Parse JSON from model; strip markdown fences if present."""
    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        lines = [ln for ln in lines if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    return json.loads(text)
