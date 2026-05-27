"""Annotated PDF highlighting only non-OCR regions (colorful boxes)."""

from __future__ import annotations

import logging

import fitz

from src.non_ocr.models import NonOcrDocument, NonOcrRegion

logger = logging.getLogger(__name__)

# Distinct colors per region type (RGB 0–1)
REGION_COLORS: dict[str, tuple[float, float, float]] = {
    "FULL_PAGE_SCAN": (1.0, 0.0, 0.0),      # red
    "IMAGE": (0.6, 0.0, 1.0),               # purple
    "FIGURE_GAP": (0.0, 0.75, 1.0),         # cyan
    "TABLE_IMAGE": (1.0, 0.55, 0.0),        # orange
}

LABEL_FONT_SIZE = 7
BOX_WIDTH = 5.0


def _draw_region(page: fitz.Page, region: NonOcrRegion, pw: float, ph: float) -> None:
    x0, y0, x1, y1 = region.bounding_box_px
    rect = fitz.Rect(x0, y0, x1, y1)
    color = REGION_COLORS.get(region.region_type, (1.0, 0.0, 0.5))
    page.draw_rect(rect, color=color, width=BOX_WIDTH)
    label = f"{region.region_type} ({region.region_id})"
    try:
        page.insert_text(
            fitz.Point(rect.x0 + 2, max(rect.y0 + 10, 10)),
            label,
            fontsize=LABEL_FONT_SIZE,
            color=color,
            overlay=True,
        )
    except Exception as exc:
        logger.debug("label failed %s: %s", region.region_id, exc)


def build_non_ocr_annotated_pdf(
    source_pdf_path: str,
    doc: NonOcrDocument,
    output_path: str,
) -> str:
    """Write PDF with source pages and colored boxes around non-OCR regions only."""
    src = fitz.open(source_pdf_path)
    out = fitz.open()

    by_page: dict[int, list[NonOcrRegion]] = {}
    for r in doc.regions:
        by_page.setdefault(r.page_number, []).append(r)

    try:
        for page_num in doc.pages_processed:
            if page_num < 1 or page_num > src.page_count:
                continue
            src_page = src[page_num - 1]
            w, h = src_page.rect.width, src_page.rect.height
            new_page = out.new_page(width=w, height=h)
            new_page.show_pdf_page(new_page.rect, src, page_num - 1)

            for region in sorted(
                by_page.get(page_num, []),
                key=lambda r: (r.bounding_box[1], r.bounding_box[0]),
            ):
                _draw_region(new_page, region, w, h)

        out.save(output_path)
        return output_path
    finally:
        src.close()
        out.close()
