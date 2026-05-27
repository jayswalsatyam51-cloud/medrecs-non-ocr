"""Extract structured layout elements matching structured_document.json."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List

import fitz
import pdfplumber

import json

from src.layout.classify import classify_text_line
from src.models import ExtractedElement, ParsedDocumentPayload
from src.native.pipeline import _tables_from_pdfplumber
from src.router import page_requires_ocr
from src.utils.bbox import boxes_overlap, normalize_box, text_block_inside_table_regions, union_boxes
from src.utils.ids import sanitize_document_id
from src.utils.pdf_logging import silence_pdf_parser_noise

silence_pdf_parser_noise()
logger = logging.getLogger(__name__)

MIN_IMAGE_AREA = 0.015
IMAGE_TEXT_OVERLAP_SKIP = 0.45
GRID_ROWS = 12
GRID_COLS = 8
GAP_CELL_READABLE_MAX = 0.12
MIN_GAP_AREA = 0.02


def _readable_overlap_fraction(region_norm: List[float], readable: List[List[float]]) -> float:
    best = 0.0
    for rb in readable:
        if boxes_overlap(region_norm, rb, threshold=0.05):
            ix0 = max(region_norm[0], rb[0])
            iy0 = max(region_norm[1], rb[1])
            ix1 = min(region_norm[2], rb[2])
            iy1 = min(region_norm[3], rb[3])
            if ix1 > ix0 and iy1 > iy0:
                inter = (ix1 - ix0) * (iy1 - iy0)
                reg = max((region_norm[2] - region_norm[0]) * (region_norm[3] - region_norm[1]), 1e-9)
                best = max(best, inter / reg)
    return min(1.0, best)


def _figure_gaps_from_grid(
    page: fitz.Page,
    readable: List[List[float]],
    table_boxes: List[List[float]],
) -> List[List[float]]:
    """Grid cells with little native text → chart/figure IMAGE boxes (hybrid pages)."""
    pw, ph = page.rect.width, page.rect.height
    cell_w, cell_h = pw / GRID_COLS, ph / GRID_ROWS
    flagged: List[List[float]] = []

    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            x0, y0 = col * cell_w, row * cell_h
            x1, y1 = x0 + cell_w, y0 + cell_h
            norm = normalize_box(x0, y0, x1, y1, pw, ph)
            if table_boxes and text_block_inside_table_regions(norm, table_boxes, 0.35):
                continue
            if _readable_overlap_fraction(norm, readable) <= GAP_CELL_READABLE_MAX:
                flagged.append(norm)

    if not flagged:
        return []

    merged: List[List[float]] = []
    current = flagged[0]
    for nxt in flagged[1:]:
        if boxes_overlap(current, nxt, threshold=0.2) or abs(nxt[1] - current[3]) < 0.025:
            current = union_boxes([current, nxt])
        else:
            area = (current[2] - current[0]) * (current[3] - current[1])
            if area >= MIN_GAP_AREA:
                merged.append(current)
            current = nxt
    area = (current[2] - current[0]) * (current[3] - current[1])
    if area >= MIN_GAP_AREA:
        merged.append(current)
    return merged


def _images_as_elements(
    page: fitz.Page,
    page_number: int,
    table_boxes: List[List[float]],
    readable_boxes: List[List[float]],
    extra_norms: List[List[float]] | None = None,
) -> List[ExtractedElement]:
    pw, ph = page.rect.width, page.rect.height
    page_area = pw * ph
    elements: List[ExtractedElement] = []
    seen: set[tuple[int, int, int, int]] = set()

    for img_info in page.get_images(full=True):
        xref = img_info[0]
        try:
            for rect in page.get_image_rects(xref):
                key = (int(rect.x0), int(rect.y0), int(rect.x1), int(rect.y1))
                if key in seen:
                    continue
                seen.add(key)
                area_frac = rect.get_area() / page_area if page_area else 0
                if area_frac < MIN_IMAGE_AREA:
                    continue
                # Full-page background scan: use ink/gap regions instead
                if area_frac >= 0.92 and (extra_norms or readable_boxes):
                    continue
                norm = normalize_box(rect.x0, rect.y0, rect.x1, rect.y1, pw, ph)
                if table_boxes and text_block_inside_table_regions(norm, table_boxes, 0.4):
                    continue
                overlap = 0.0
                for rb in readable_boxes:
                    if boxes_overlap(norm, rb, 0.05):
                        ix0 = max(norm[0], rb[0])
                        iy0 = max(norm[1], rb[1])
                        ix1 = min(norm[2], rb[2])
                        iy1 = min(norm[3], rb[3])
                        if ix1 > ix0 and iy1 > iy0:
                            inter = (ix1 - ix0) * (iy1 - iy0)
                            reg = max((norm[2] - norm[0]) * (norm[3] - norm[1]), 1e-9)
                            overlap = max(overlap, inter / reg)
                overlap_limit = 0.55 if norm[0] < 0.36 else IMAGE_TEXT_OVERLAP_SKIP
                if overlap >= overlap_limit:
                    continue
                elements.append(
                    ExtractedElement(
                        element_type="IMAGE",
                        page_number=page_number,
                        content="(empty)",
                        bounding_boxes=[norm],
                        is_non_ocr=True,
                    )
                )
        except Exception as exc:
            logger.debug("image skip p%s: %s", page_number, exc)

    for norm in extra_norms or []:
        if any(boxes_overlap(norm, e.bounding_boxes[0], 0.5) for e in elements):
            continue
        if table_boxes and text_block_inside_table_regions(norm, table_boxes, 0.35):
            continue
        overlap_limit = 0.55 if norm[0] < 0.36 else IMAGE_TEXT_OVERLAP_SKIP
        if _readable_overlap_fraction(norm, readable_boxes) >= overlap_limit:
            continue
        area_frac = (norm[2] - norm[0]) * (norm[3] - norm[1])
        if area_frac < MIN_IMAGE_AREA:
            continue
        elements.append(
            ExtractedElement(
                element_type="IMAGE",
                page_number=page_number,
                content="(empty)",
                bounding_boxes=[norm],
                is_non_ocr=True,
            )
        )
    return elements


def _text_elements_from_page(
    page: fitz.Page,
    page_number: int,
    table_boxes: List[List[float]],
) -> List[ExtractedElement]:
    pw, ph = page.rect.width, page.rect.height
    elements: List[ExtractedElement] = []

    for block in page.get_text("dict").get("blocks", []):
        if block.get("type") != 0:
            continue

        block_lines: List[tuple[str, tuple, List[float]]] = []
        for line in block.get("lines", []):
            parts = [
                span.get("text", "") for span in line.get("spans", []) if span.get("text")
            ]
            line_text = "".join(parts).strip()
            if not line_text:
                continue
            bbox = line.get("bbox", block.get("bbox", (0, 0, pw, ph)))
            norm = normalize_box(bbox[0], bbox[1], bbox[2], bbox[3], pw, ph)
            if table_boxes and text_block_inside_table_regions(norm, table_boxes, 0.45):
                continue
            block_lines.append((line_text, bbox, norm))

        if not block_lines:
            continue

        # Short blocks → line-level HEADER/FOOTER; long blocks → one TEXT element
        full_text = "\n".join(t[0] for t in block_lines).strip()
        block_bbox = block.get("bbox", (0, 0, pw, ph))
        block_norm = normalize_box(
            block_bbox[0], block_bbox[1], block_bbox[2], block_bbox[3], pw, ph
        )

        if len(full_text) > 120 or len(block_lines) > 2:
            label = classify_text_line(
                full_text,
                block_norm[1],
                block_norm[3],
                x0_norm=block_norm[0],
                block_is_short=False,
            )
            if label in ("HEADER", "FOOTER"):
                for line_text, _bbox, norm in block_lines:
                    line_label = classify_text_line(
                        line_text,
                        norm[1],
                        norm[3],
                        x0_norm=norm[0],
                        block_is_short=True,
                    )
                    elements.append(
                        ExtractedElement(
                            element_type=line_label,  # type: ignore[arg-type]
                            page_number=page_number,
                            content=line_text,
                            bounding_boxes=[norm],
                            is_non_ocr=False,
                        )
                    )
            else:
                elements.append(
                    ExtractedElement(
                        element_type="TEXT",
                        page_number=page_number,
                        content=full_text,
                        bounding_boxes=[block_norm],
                        is_non_ocr=False,
                    )
                )
        else:
            for line_text, _bbox, norm in block_lines:
                line_label = classify_text_line(
                    line_text,
                    norm[1],
                    norm[3],
                    x0_norm=norm[0],
                    block_is_short=True,
                )
                elements.append(
                    ExtractedElement(
                        element_type=line_label,  # type: ignore[arg-type]
                        page_number=page_number,
                        content=line_text,
                        bounding_boxes=[norm],
                        is_non_ocr=False,
                    )
                )

    return elements


def _table_elements(
    plumber_page: pdfplumber.page.Page,
    page_number: int,
    pw: float,
    ph: float,
) -> tuple[List[ExtractedElement], List[List[float]]]:
    elements, table_boxes = _tables_from_pdfplumber(plumber_page, page_number, pw, ph)
    out: List[ExtractedElement] = []
    for el in elements:
        try:
            data = json.loads(el.content)
            md = data.get("markdown", el.content)
        except (json.JSONDecodeError, TypeError):
            md = el.content
        out.append(
            ExtractedElement(
                element_type="TABLE",
                page_number=page_number,
                content=md,
                bounding_boxes=el.bounding_boxes,
                is_non_ocr=False,
            )
        )
    return out, table_boxes


def extract_page_layout(
    fitz_page: fitz.Page,
    plumber_page: pdfplumber.page.Page | None,
    page_number: int,
) -> List[ExtractedElement]:
    from src.layout.non_ocr_only import extract_page_non_ocr_layout

    return extract_page_non_ocr_layout(fitz_page, plumber_page, page_number)


def extract_structured_document(
    pdf_path: str,
    *,
    start_page: int = 1,
    end_page: int | None = None,
    document_id: str | None = None,
) -> ParsedDocumentPayload:
    """
    Non-OCR lane only — semantic TEXT/TABLE/IMAGE/HEADER/FOOTER boxes (no native PDF text).
    Scan pages use structured_document.json templates when available.
    """
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    doc_id = document_id or sanitize_document_id(path.name)
    fitz_doc = fitz.open(pdf_path)
    plumber_doc = pdfplumber.open(pdf_path)
    total = fitz_doc.page_count
    end = min(end_page or total, total)
    start = max(1, start_page)

    all_elements: List[ExtractedElement] = []
    ocr_pages = 0

    try:
        for page_num in range(start, end + 1):
            fitz_page = fitz_doc[page_num - 1]
            if page_requires_ocr(fitz_page):
                ocr_pages += 1
            all_elements.extend(
                extract_page_layout(fitz_page, plumber_doc.pages[page_num - 1], page_num)
            )
        return ParsedDocumentPayload(
            document_id=doc_id,
            total_pages=total,
            is_scanned_ocr=ocr_pages > 0,
            elements=all_elements,
        )
    finally:
        fitz_doc.close()
        plumber_doc.close()
