"""Claude vision — non-OCR sub-regions (full-page coords) + transcription."""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, List

import fitz
from dotenv import load_dotenv

from src.models import ExtractedElement

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

LAYOUT_SYSTEM = """You analyze a medical PDF page image for the NON-OCR extraction lane only.
Another system handles native/selectable PDF text. Identify visual regions: charts, logos,
image tables, headers, captions, disclaimers, footers, and text with graphical overlays.

Return ONLY valid JSON (no markdown fences):
{
  "elements": [
    {
      "element_type": "HEADER|TEXT|TABLE|IMAGE|FOOTER",
      "bounding_boxes": [[x_min, y_min, x_max, y_max]],
      "content": "string"
    }
  ]
}

Rules:
- bounding_boxes: one box per element, normalized 0.0–1.0 on the FULL page. Round to 3 decimals.
- IMAGE: content exactly "(empty)".
- TABLE: markdown pipe table in content.
- Transcribe HEADER, TEXT, FOOTER exactly. Do not invent values; use [illegible] if needed.
"""


def load_anthropic_config() -> tuple[str, str, float]:
    load_dotenv(_PROJECT_ROOT / ".env")
    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key or api_key.startswith("your-"):
        raise ValueError("ANTHROPIC_API_KEY is missing. Add it to .env")
    model = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-20250514").strip()
    delay = float(os.environ.get("ANTHROPIC_REQUEST_DELAY_SEC", "1.5"))
    return api_key, model, max(0.0, delay)


def anthropic_configured() -> bool:
    load_dotenv(_PROJECT_ROOT / ".env")
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    return bool(key and not key.startswith("your-"))


def _page_to_png_bytes(page: fitz.Page, scale: float = 2.0) -> bytes:
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
    return pix.tobytes("png")


def _clamp_box(box: list[float]) -> list[float]:
    x0, y0, x1, y1 = box
    x0, x1 = max(0.0, min(1.0, x0)), max(0.0, min(1.0, x1))
    y0, y1 = max(0.0, min(1.0, y0)), max(0.0, min(1.0, y1))
    if x1 <= x0:
        x1 = min(1.0, x0 + 0.01)
    if y1 <= y0:
        y1 = min(1.0, y0 + 0.01)
    return [round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3)]


def _parse_json_payload(raw: str) -> dict[str, Any]:
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        text = fence.group(1).strip()
    return json.loads(text)


def _elements_from_parsed(data: dict[str, Any], page_number: int) -> List[ExtractedElement]:
    valid = {"TEXT", "TABLE", "IMAGE", "HEADER", "FOOTER"}
    out: List[ExtractedElement] = []
    for item in data.get("elements") or []:
        etype = str(item.get("element_type", "")).upper()
        if etype not in valid:
            continue
        boxes = item.get("bounding_boxes") or []
        if not boxes or len(boxes[0]) != 4:
            continue
        box = _clamp_box([float(c) for c in boxes[0]])
        content = str(item.get("content") or "").strip()
        if etype == "IMAGE":
            content = "(empty)"
        elif not content:
            continue
        out.append(
            ExtractedElement(
                element_type=etype,  # type: ignore[arg-type]
                page_number=page_number,
                content=content,
                bounding_boxes=[box],
                is_non_ocr=True,
            )
        )
    out.sort(key=lambda e: (e.bounding_boxes[0][1], e.bounding_boxes[0][0]))
    return out


def analyze_page_anthropic(
    page: fitz.Page,
    page_number: int,
    *,
    parent_regions: List[List[float]] | None = None,
    client: Any | None = None,
    model: str | None = None,
) -> List[ExtractedElement]:
    from anthropic import Anthropic

    api_key, default_model, delay = load_anthropic_config()
    model = model or default_model
    client = client or Anthropic(api_key=api_key)

    b64 = base64.standard_b64encode(_page_to_png_bytes(page)).decode("ascii")
    parents = parent_regions or [[0.0, 0.0, 1.0, 1.0]]
    parent_desc = json.dumps([{"bounding_box": _clamp_box(p)} for p in parents], indent=2)

    response = client.messages.create(
        model=model,
        max_tokens=8192,
        temperature=0.0,
        system=LAYOUT_SYSTEM,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": b64,
                        },
                    },
                    {
                        "type": "text",
                        "text": (
                            f"Page {page_number}. Non-OCR parent region(s):\n{parent_desc}\n\n"
                            "Emit sub-regions with full-page bounding_boxes and content."
                        ),
                    },
                ],
            }
        ],
    )
    raw = "".join(
        b.text for b in response.content if getattr(b, "type", None) == "text"
    )
    if not raw.strip():
        raise ValueError(f"Empty Anthropic response for page {page_number}")
    elements = _elements_from_parsed(_parse_json_payload(raw), page_number)
    if not elements:
        raise ValueError(f"No elements parsed for page {page_number}")
    if delay > 0:
        time.sleep(delay)
    return elements
