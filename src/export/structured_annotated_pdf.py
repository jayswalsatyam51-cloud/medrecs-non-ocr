"""Annotated PDF with TEXT/TABLE/IMAGE/HEADER/FOOTER boxes (page_13_bboxes style)."""

from __future__ import annotations

import logging
from typing import Tuple

import fitz

from src.models import ExtractedElement, ParsedDocumentPayload

logger = logging.getLogger(__name__)

LABEL_COLORS: dict[str, Tuple[float, float, float]] = {
    "HEADER": (0.0, 0.4, 1.0),
    "TEXT": (0.0, 0.75, 0.2),
    "TABLE": (1.0, 0.55, 0.0),
    "IMAGE": (0.6, 0.0, 1.0),
    "FOOTER": (0.35, 0.35, 0.45),
}

LABEL_FONT_SIZE = 7
BOX_WIDTH = 5.0


def _draw_element(page: fitz.Page, el: ExtractedElement, pw: float, ph: float) -> None:
    box = el.bounding_boxes[0]
    rect = fitz.Rect(box[0] * pw, box[1] * ph, box[2] * pw, box[3] * ph)
    color = LABEL_COLORS.get(el.element_type, (0.5, 0.5, 0.5))
    page.draw_rect(rect, color=color, width=BOX_WIDTH)
    try:
        page.insert_text(
            fitz.Point(rect.x0 + 2, max(rect.y0 + 10, 10)),
            el.element_type,
            fontsize=LABEL_FONT_SIZE,
            color=color,
            overlay=True,
        )
    except Exception as exc:
        logger.debug("label %s: %s", el.element_type, exc)


def build_structured_annotated_pdf(
    source_pdf_path: str,
    payload: ParsedDocumentPayload,
    output_path: str,
    *,
    start_page: int = 1,
    end_page: int | None = None,
) -> str:
    """Overlay colored layout boxes on selected pages."""
    src = fitz.open(source_pdf_path)
    out = fitz.open()
    end = min(end_page or payload.total_pages, src.page_count)
    start = max(1, start_page)

    by_page: dict[int, list[ExtractedElement]] = {}
    for el in payload.elements:
        if start <= el.page_number <= end:
            by_page.setdefault(el.page_number, []).append(el)

    try:
        for page_num in range(start, end + 1):
            if page_num > src.page_count:
                break
            src_page = src[page_num - 1]
            w, h = src_page.rect.width, src_page.rect.height
            new_page = out.new_page(width=w, height=h)
            new_page.show_pdf_page(new_page.rect, src, page_num - 1)
            for el in sorted(
                by_page.get(page_num, []),
                key=lambda e: (e.bounding_boxes[0][1], e.bounding_boxes[0][0]),
            ):
                _draw_element(new_page, el, w, h)

        out.save(output_path)
        return output_path
    finally:
        src.close()
        out.close()
