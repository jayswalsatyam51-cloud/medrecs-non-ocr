"""Classify text lines into HEADER, FOOTER, or body TEXT."""

from __future__ import annotations

import re

ElementLabel = str  # HEADER | FOOTER | TEXT

_URL_RE = re.compile(r"https?://|www\.|portal\.|\.io/", re.I)
_PAGE_NUM_RE = re.compile(r"^\d+\s*/\s*\d+$|page\s+\d+", re.I)
_DATE_RE = re.compile(
    r"\d{1,2}/\d{1,2}/\d{2,4}|\d{1,2}:\d{2}\s*(AM|PM)?",
    re.I,
)


def _is_url(text: str) -> bool:
    return bool(_URL_RE.search(text))


def _is_footer_content(text: str) -> bool:
    t = text.strip()
    if _is_url(t):
        return True
    if _PAGE_NUM_RE.match(t):
        return True
    if _DATE_RE.search(t) and len(t) < 40:
        return True
    return False


def _is_metric_value_line(text: str) -> bool:
    """Lines like 'Head movement: 0.08 %' are data, not headers."""
    if ":" not in text:
        return False
    after = text.split(":", 1)[1].strip()
    return bool(re.search(r"\d", after))


def classify_text_line(
    content: str,
    y0_norm: float,
    y1_norm: float,
    *,
    x0_norm: float = 0.0,
    block_is_short: bool = False,
) -> ElementLabel:
    """
    Classify a single line (or short block) for layout labeling.

    Matches fine-grained medical PDF layouts (see page_13_bboxes.png).
    """
    text = content.strip()
    if not text:
        return "TEXT"

    if _is_metric_value_line(text):
        return "TEXT"
    if re.search(r"[_]{2,}", text) or (len(text) > 25 and text.count(" ") > 4):
        return "TEXT"

    # Footer band: top timestamp strip or bottom URL / page number
    if y0_norm < 0.06:
        if x0_norm < 0.35 and _is_footer_content(text):
            return "FOOTER"
        if len(text) < 50:
            return "HEADER"
    if y1_norm > 0.965 and (_is_footer_content(text) or (len(text) < 60 and _is_url(text))):
        return "FOOTER"

    # Header: short labels, field names, section titles
    word_count = len(text.split())
    if len(text) <= 100 and word_count <= 14:
        if y0_norm < 0.24:
            if ":" in text and not _is_metric_value_line(text):
                return "HEADER"
            if word_count <= 8 or (block_is_short and y0_norm < 0.22):
                return "HEADER"
        if y0_norm > 0.88 and y1_norm < 0.94 and len(text) < 50:
            return "HEADER"
        if 0.2 <= y0_norm <= 0.75 and len(text) < 40 and word_count <= 5:
            if not re.search(r"\b(the|and|were|that|of|in)\b", text.lower()):
                return "HEADER"

    return "TEXT"
