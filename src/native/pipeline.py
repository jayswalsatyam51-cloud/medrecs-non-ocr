"""Native PDF extraction — text as text, only real tables as TABLE."""

from __future__ import annotations

import base64
import logging
from typing import List

import fitz
import pdfplumber

from src.models import ExtractedElement
from src.utils.bbox import normalize_box, text_block_inside_table_regions
from src.utils.markdown import table_rows_to_markdown
from src.utils.table_validate import is_real_table, rows_to_structured

logger = logging.getLogger(__name__)

# Lines-only detection — avoids treating normal paragraphs as tables
_TABLE_SETTINGS = {
    "vertical_strategy": "lines",
    "horizontal_strategy": "lines",
    "intersection_tolerance": 5,
    "snap_tolerance": 4,
    "join_tolerance": 5,
}


def _tables_from_pdfplumber(
    plumber_page: pdfplumber.page.Page,
    page_number: int,
    pw: float,
    ph: float,
) -> tuple[List[ExtractedElement], List[List[float]]]:
    """Returns table elements and their normalized bboxes (for deduping text)."""
    elements: List[ExtractedElement] = []
    table_boxes: List[List[float]] = []
    seen_boxes: list[tuple[float, float, float, float]] = []

    try:
        tables = plumber_page.find_tables(table_settings=_TABLE_SETTINGS) or []
    except Exception as exc:
        logger.debug("Table find failed page %s: %s", page_number, exc)
        return elements, table_boxes

    for table in tables:
        rows = table.extract()
        if not rows or not is_real_table(rows):
            continue

        bbox = table.bbox
        box_key = (round(bbox[0], 1), round(bbox[1], 1), round(bbox[2], 1), round(bbox[3], 1))
        if box_key in seen_boxes:
            continue
        seen_boxes.append(box_key)

        structured = rows_to_structured(rows)
        md = table_rows_to_markdown(rows)
        if not md:
            continue

        norm = normalize_box(bbox[0], bbox[1], bbox[2], bbox[3], pw, ph)
        table_boxes.append(norm)

        # Store structured JSON in content field for downstream clean export
        import json

        content = json.dumps(
            {"markdown": md, "headers": structured["headers"], "rows": structured["rows"]},
            ensure_ascii=False,
        )

        elements.append(
            ExtractedElement(
                element_type="TABLE",
                page_number=page_number,
                content=content,
                bounding_boxes=[norm],
            )
        )

    return elements, table_boxes


def _text_blocks_from_fitz(
    page: fitz.Page,
    page_number: int,
    table_boxes: List[List[float]],
) -> List[ExtractedElement]:
    pw, ph = page.rect.width, page.rect.height
    elements: List[ExtractedElement] = []

    for block in page.get_text("dict").get("blocks", []):
        if block.get("type") != 0:
            continue

        parts: List[str] = []
        for line in block.get("lines", []):
            line_text = "".join(span.get("text", "") for span in line.get("spans", []))
            if line_text.strip():
                parts.append(line_text.strip())

        content = "\n".join(parts).strip()
        if len(content) < 2:
            continue

        bbox = block.get("bbox", (0, 0, pw, ph))
        norm = normalize_box(bbox[0], bbox[1], bbox[2], bbox[3], pw, ph)

        if table_boxes and text_block_inside_table_regions(norm, table_boxes):
            continue

        elements.append(
            ExtractedElement(
                element_type="TEXT",
                page_number=page_number,
                content=content,
                bounding_boxes=[norm],
            )
        )

    return elements


def _images_from_fitz(page: fitz.Page, page_number: int) -> List[ExtractedElement]:
    pw, ph = page.rect.width, page.rect.height
    elements: List[ExtractedElement] = []

    for img_info in page.get_images(full=True):
        xref = img_info[0]
        try:
            base = page.parent.extract_image(xref)
            if not base or not base.get("image"):
                continue
            mime = f"image/{base.get('ext', 'png')}"
            b64 = base64.b64encode(base["image"]).decode("ascii")
            content = f"data:{mime};base64,{b64}"

            rects = page.get_image_rects(xref)
            if rects:
                rect = rects[0]
                norm = normalize_box(rect.x0, rect.y0, rect.x1, rect.y1, pw, ph)
            else:
                norm = [0.0, 0.0, 1.0, 1.0]

            elements.append(
                ExtractedElement(
                    element_type="IMAGE",
                    page_number=page_number,
                    content=content,
                    bounding_boxes=[norm],
                )
            )
        except Exception as exc:
            logger.debug("Skip image on page %s: %s", page_number, exc)

    return elements


def extract_page_native(
    fitz_page: fitz.Page,
    plumber_page: pdfplumber.page.Page | None,
    page_number: int,
) -> List[ExtractedElement]:
    elements: List[ExtractedElement] = []
    pw, ph = fitz_page.rect.width, fitz_page.rect.height
    table_boxes: List[List[float]] = []

    if plumber_page is not None:
        tables, table_boxes = _tables_from_pdfplumber(
            plumber_page, page_number, pw, ph
        )
        elements.extend(tables)

    elements.extend(_text_blocks_from_fitz(fitz_page, page_number, table_boxes))
    elements.extend(_images_from_fitz(fitz_page, page_number))

    elements.sort(key=lambda e: (e.bounding_boxes[0][1], e.bounding_boxes[0][0]))
    return elements
