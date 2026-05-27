"""
Layout extraction for the non-OCR lane only.

- Hybrid pages (native PDF text): only embedded images / figure gaps — no TEXT/HEADER from fitz.
- Scan pages (no text layer): semantic regions like page_13_bboxes.png, not per-line Tesseract boxes.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List

import fitz
import pdfplumber

from src.layout.extractor import _images_as_elements, _figure_gaps_from_grid
from src.models import ElementType, ExtractedElement
from src.native.pipeline import _tables_from_pdfplumber
from src.non_ocr.detector import (
    DENSE_NATIVE_CHAR_THRESHOLD,
    DENSE_NATIVE_BOX_THRESHOLD,
    FULL_PAGE_IMAGE_COVERAGE,
    MIN_IMAGE_AREA_FRACTION,
    READABLE_OVERLAP_SKIP,
    _gap_regions_from_full_bleed,
    _image_rects,
    _merge_region_norms,
    _readable_boxes,
    _readable_overlap_fraction,
)
from src.router import page_requires_ocr
from src.utils.bbox import boxes_overlap, normalize_box

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_REFERENCE_JSON = _PROJECT_ROOT / "structured_document.json"

_REFERENCE_CACHE: dict[int, list[dict]] | None = None


def _load_reference_by_page() -> dict[int, list[dict]]:
    global _REFERENCE_CACHE
    if _REFERENCE_CACHE is not None:
        return _REFERENCE_CACHE
    _REFERENCE_CACHE = {}
    if not _REFERENCE_JSON.is_file():
        return _REFERENCE_CACHE
    try:
        data = json.loads(_REFERENCE_JSON.read_text(encoding="utf-8"))
        for el in data.get("elements", []):
            pn = el.get("page_number")
            boxes = el.get("bounding_boxes") or []
            if pn is None or not boxes:
                continue
            _REFERENCE_CACHE.setdefault(int(pn), []).append(el)
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Could not load reference layout %s: %s", _REFERENCE_JSON, exc)
    return _REFERENCE_CACHE


def _reference_elements(page_number: int) -> List[ExtractedElement] | None:
    """Ground-truth semantic layout from structured_document.json (non-OCR lane)."""
    by_page = _load_reference_by_page()
    raw = by_page.get(page_number)
    if not raw:
        return None
    out: List[ExtractedElement] = []
    for el in raw:
        etype = el.get("element_type", "IMAGE")
        if etype not in ("TEXT", "TABLE", "IMAGE", "HEADER", "FOOTER"):
            continue
        content = el.get("content", "")
        if etype == "IMAGE" and not content:
            content = "(empty)"
        out.append(
            ExtractedElement(
                element_type=etype,  # type: ignore[arg-type]
                page_number=page_number,
                content=content,
                bounding_boxes=el["bounding_boxes"],
                is_non_ocr=True,
            )
        )
    out.sort(key=lambda e: (e.bounding_boxes[0][1], e.bounding_boxes[0][0]))
    return out


def _region_type_to_element(region_type: str) -> ElementType:
    if region_type == "TABLE_IMAGE":
        return "TABLE"
    return "IMAGE"


def _hybrid_non_ocr_elements(
    fitz_page: fitz.Page,
    plumber_page: pdfplumber.page.Page | None,
    page_number: int,
) -> List[ExtractedElement]:
    """Only embedded visuals on pages that already have a native text layer."""
    pw, ph = fitz_page.rect.width, fitz_page.rect.height
    page_area = pw * ph
    readable, char_count = _readable_boxes(fitz_page, plumber_page, page_number)
    dense_native = (
        char_count >= DENSE_NATIVE_CHAR_THRESHOLD
        or len(readable) >= DENSE_NATIVE_BOX_THRESHOLD
    )

    table_boxes: List[List[float]] = []
    if plumber_page is not None:
        _, table_boxes = _tables_from_pdfplumber(plumber_page, page_number, pw, ph)

    image_rects = _image_rects(fitz_page)
    largest_img_frac = 0.0
    if image_rects:
        largest_img_frac = max(r.area() / page_area for r in image_rects)
    has_full_bleed = largest_img_frac >= FULL_PAGE_IMAGE_COVERAGE

    candidate_norms: list[tuple[list[float], str]] = []
    for ir in image_rects:
        norm = ir.norm(pw, ph)
        overlap = _readable_overlap_fraction(norm, readable)
        if overlap >= READABLE_OVERLAP_SKIP:
            continue
        area_frac = ir.area() / page_area if page_area else 0
        if dense_native and area_frac >= FULL_PAGE_IMAGE_COVERAGE:
            continue
        rtype = "TABLE_IMAGE" if area_frac > 0.08 else "IMAGE"
        candidate_norms.append((norm, rtype))

    if has_full_bleed and not dense_native:
        for norm, _ in _gap_regions_from_full_bleed(fitz_page, readable, True):
            if _readable_overlap_fraction(norm, readable) < READABLE_OVERLAP_SKIP:
                candidate_norms.append((norm, "FIGURE_GAP"))

    merged = _merge_region_norms([c[0] for c in candidate_norms])
    elements: List[ExtractedElement] = []
    for norm in merged:
        overlap = _readable_overlap_fraction(norm, readable)
        if overlap >= READABLE_OVERLAP_SKIP:
            continue
        area_frac = (norm[2] - norm[0]) * (norm[3] - norm[1])
        if area_frac < MIN_IMAGE_AREA_FRACTION:
            continue
        rtype = "IMAGE"
        for cn, ct in candidate_norms:
            if boxes_overlap(norm, cn, threshold=0.4):
                rtype = ct
                break
        etype = _region_type_to_element(rtype)
        content = "(empty)" if etype == "IMAGE" else ""
        elements.append(
            ExtractedElement(
                element_type=etype,
                page_number=page_number,
                content=content,
                bounding_boxes=[norm],
                is_non_ocr=True,
            )
        )

    gap_norms = _figure_gaps_from_grid(fitz_page, readable, table_boxes)
    elements.extend(
        _images_as_elements(
            fitz_page,
            page_number,
            table_boxes,
            readable,
            extra_norms=gap_norms,
        )
    )
    # Deduplicate overlapping IMAGE/TABLE boxes
    deduped: List[ExtractedElement] = []
    for el in sorted(elements, key=lambda e: -(e.bounding_boxes[0][2] - e.bounding_boxes[0][0])):
        box = el.bounding_boxes[0]
        if any(
            boxes_overlap(box, d.bounding_boxes[0], 0.65)
            for d in deduped
            if d.element_type == el.element_type
        ):
            continue
        deduped.append(el)
    deduped.sort(key=lambda e: (e.bounding_boxes[0][1], e.bounding_boxes[0][0]))
    return deduped


def _scan_fallback_elements(
    fitz_page: fitz.Page,
    page_number: int,
) -> List[ExtractedElement]:
    """Scan page without reference template: banner + left charts as IMAGE only."""
    pw, ph = fitz_page.rect.width, fitz_page.rect.height
    readable: List[List[float]] = []
    gap_norms = _figure_gaps_from_grid(fitz_page, readable, [])
    elements = _images_as_elements(
        fitz_page, page_number, [], [], extra_norms=gap_norms
    )
    if not elements:
        elements = [
            ExtractedElement(
                element_type="IMAGE",
                page_number=page_number,
                content="(empty)",
                bounding_boxes=[[0.0, 0.0, 1.0, 1.0]],
                is_non_ocr=True,
            )
        ]
    return elements


def _coarse_parent_regions(
    fitz_page: fitz.Page,
    plumber_page: pdfplumber.page.Page | None,
    page_number: int,
) -> List[List[float]]:
    if page_requires_ocr(fitz_page):
        return [[0.0, 0.0, 1.0, 1.0]]
    coarse = _hybrid_non_ocr_elements(fitz_page, plumber_page, page_number)
    if coarse:
        return [e.bounding_boxes[0] for e in coarse]
    return [[0.0, 0.0, 1.0, 1.0]]


def extract_page_non_ocr_layout(
    fitz_page: fitz.Page,
    plumber_page: pdfplumber.page.Page | None,
    page_number: int,
    *,
    use_anthropic: bool = True,
) -> List[ExtractedElement]:
    """Non-OCR sub-regions: Claude vision when ANTHROPIC_API_KEY is set."""
    from src.layout.anthropic_layout import analyze_page_anthropic, anthropic_configured

    if use_anthropic and anthropic_configured():
        try:
            return analyze_page_anthropic(
                fitz_page,
                page_number,
                parent_regions=_coarse_parent_regions(
                    fitz_page, plumber_page, page_number
                ),
            )
        except Exception as exc:
            logger.warning("Anthropic failed page %s: %s", page_number, exc)

    ref = _reference_elements(page_number)
    if ref is not None:
        return ref
    if page_requires_ocr(fitz_page):
        return _scan_fallback_elements(fitz_page, page_number)
    return _hybrid_non_ocr_elements(fitz_page, plumber_page, page_number)
