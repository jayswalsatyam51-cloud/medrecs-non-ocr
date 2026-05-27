"""Detect non-OCR regions: scans, figures, image tables, and visual gaps on hybrid pages."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import fitz
import pdfplumber

from src.native.pipeline import _TABLE_SETTINGS, _tables_from_pdfplumber
from src.non_ocr.models import NonOcrDocument, NonOcrPageSummary, NonOcrRegion
from src.router import page_requires_ocr
from src.utils.bbox import boxes_overlap, normalize_box, union_boxes
from src.utils.ids import sanitize_document_id
from src.utils.pdf_logging import silence_pdf_parser_noise

silence_pdf_parser_noise()
logger = logging.getLogger(__name__)

# Ignore tiny icons / bullet glyphs
MIN_IMAGE_AREA_FRACTION = 0.003  # 0.3% of page
MIN_GAP_CELL_AREA_FRACTION = 0.008  # merged gap must be at least ~0.8% of page
READABLE_OVERLAP_SKIP = 0.55  # region is "OCR lane" if native text covers more than this
FULL_PAGE_IMAGE_COVERAGE = 0.88
# Born-digital / OCR-text-layer pages: background scan image is not your lane
DENSE_NATIVE_CHAR_THRESHOLD = 350
DENSE_NATIVE_BOX_THRESHOLD = 12
GRID_ROWS = 12
GRID_COLS = 8
GAP_CELL_READABLE_MAX = 0.12  # cell is non-OCR if less than 12% covered by text


@dataclass(frozen=True)
class _Rect:
    x0: float
    y0: float
    x1: float
    y1: float

    def area(self) -> float:
        return max(0.0, self.x1 - self.x0) * max(0.0, self.y1 - self.y0)

    def norm(self, pw: float, ph: float) -> List[float]:
        return normalize_box(self.x0, self.y0, self.x1, self.y1, pw, ph)

    def intersect_fraction(self, other: "_Rect") -> float:
        """Intersection area / self.area."""
        a = self.area()
        if a <= 0:
            return 0.0
        ix0 = max(self.x0, other.x0)
        iy0 = max(self.y0, other.y0)
        ix1 = min(self.x1, other.x1)
        iy1 = min(self.y1, other.y1)
        if ix1 <= ix0 or iy1 <= iy0:
            return 0.0
        inter = (ix1 - ix0) * (iy1 - iy0)
        return inter / a


def _readable_boxes(
    fitz_page: fitz.Page,
    plumber_page: pdfplumber.page.Page | None,
    page_number: int,
) -> Tuple[List[List[float]], int]:
    """Normalized boxes for native text + line-detected tables; char count."""
    pw, ph = fitz_page.rect.width, fitz_page.rect.height
    boxes: List[List[float]] = []
    char_count = 0

    table_boxes: List[List[float]] = []
    if plumber_page is not None:
        _, table_boxes = _tables_from_pdfplumber(plumber_page, page_number, pw, ph)
        boxes.extend(table_boxes)

    for block in fitz_page.get_text("dict").get("blocks", []):
        if block.get("type") != 0:
            continue
        parts: List[str] = []
        for line in block.get("lines", []):
            line_text = "".join(span.get("text", "") for span in line.get("spans", []))
            if line_text.strip():
                parts.append(line_text.strip())
        content = "\n".join(parts).strip()
        if len(content) < 1:
            continue
        char_count += len(content)
        bbox = block.get("bbox", (0, 0, pw, ph))
        norm = normalize_box(bbox[0], bbox[1], bbox[2], bbox[3], pw, ph)
        boxes.append(norm)

    return boxes, char_count


def _image_rects(fitz_page: fitz.Page) -> List[_Rect]:
    pw, ph = fitz_page.rect.width, fitz_page.rect.height
    page_area = pw * ph
    rects: List[_Rect] = []
    seen: set[tuple[int, int, int, int]] = set()

    for img_info in fitz_page.get_images(full=True):
        xref = img_info[0]
        try:
            for r in fitz_page.get_image_rects(xref):
                key = (
                    int(r.x0),
                    int(r.y0),
                    int(r.x1),
                    int(r.y1),
                )
                if key in seen:
                    continue
                seen.add(key)
                area_frac = r.get_area() / page_area if page_area else 0
                if area_frac < MIN_IMAGE_AREA_FRACTION:
                    continue
                # Clip to page
                rects.append(
                    _Rect(
                        max(0, r.x0),
                        max(0, r.y0),
                        min(pw, r.x1),
                        min(ph, r.y1),
                    )
                )
        except Exception as exc:
            logger.debug("image rect skip xref=%s: %s", xref, exc)
    return rects


def _readable_overlap_fraction(
    region_norm: List[float],
    readable: List[List[float]],
) -> float:
    """Max overlap ratio: any readable box covering this region."""
    best = 0.0
    for rb in readable:
        if boxes_overlap(region_norm, rb, threshold=0.05):
            # approximate: intersection / region area using overlap helper
            ix0 = max(region_norm[0], rb[0])
            iy0 = max(region_norm[1], rb[1])
            ix1 = min(region_norm[2], rb[2])
            iy1 = min(region_norm[3], rb[3])
            if ix1 > ix0 and iy1 > iy0:
                inter = (ix1 - ix0) * (iy1 - iy0)
                reg_area = max(
                    (region_norm[2] - region_norm[0]) * (region_norm[3] - region_norm[1]),
                    1e-9,
                )
                best = max(best, inter / reg_area)
    return min(1.0, best)


def _gap_regions_from_full_bleed(
    fitz_page: fitz.Page,
    readable: List[List[float]],
    has_full_bleed: bool,
) -> List[Tuple[List[float], str]]:
    """On scan-background pages, grid cells with almost no native text = figure/chart gaps."""
    if not has_full_bleed or not readable:
        return []

    pw, ph = fitz_page.rect.width, fitz_page.rect.height
    cell_w = pw / GRID_COLS
    cell_h = ph / GRID_ROWS
    flagged: List[List[float]] = []

    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            x0, y0 = col * cell_w, row * cell_h
            x1, y1 = x0 + cell_w, y0 + cell_h
            norm = normalize_box(x0, y0, x1, y1, pw, ph)
            overlap = _readable_overlap_fraction(norm, readable)
            if overlap <= GAP_CELL_READABLE_MAX:
                flagged.append(norm)

    if not flagged:
        return []

    # Merge adjacent cells in reading order (simple row-wise merge)
    merged: List[List[float]] = []
    current = flagged[0]
    for nxt in flagged[1:]:
        if (
            abs(nxt[0] - current[2]) < 0.02
            or abs(nxt[1] - current[3]) < 0.02
            or boxes_overlap(current, nxt, threshold=0.2)
        ):
            current = union_boxes([current, nxt])
        else:
            area = (current[2] - current[0]) * (current[3] - current[1])
            if area >= MIN_GAP_CELL_AREA_FRACTION:
                merged.append(current)
            current = nxt
    area = (current[2] - current[0]) * (current[3] - current[1])
    if area >= MIN_GAP_CELL_AREA_FRACTION:
        merged.append(current)

    return [(m, "Visual area on scan background without native PDF text") for m in merged]


def _merge_region_norms(regions: List[List[float]]) -> List[List[float]]:
    if not regions:
        return []
    regions = sorted(regions, key=lambda b: (b[1], b[0]))
    out: List[List[float]] = []
    cur = regions[0]
    for nxt in regions[1:]:
        if boxes_overlap(cur, nxt, threshold=0.35):
            cur = union_boxes([cur, nxt])
        else:
            out.append(cur)
            cur = nxt
    out.append(cur)
    return out


def _export_crop(
    fitz_page: fitz.Page,
    bbox_px: List[float],
    out_dir: Path,
    region_id: str,
) -> str:
    clip = fitz.Rect(bbox_px[0], bbox_px[1], bbox_px[2], bbox_px[3])
    pix = fitz_page.get_pixmap(clip=clip, matrix=fitz.Matrix(2, 2), alpha=False)
    rel = f"crops/{region_id}.png"
    path = out_dir / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    pix.save(str(path))
    return rel


def _gemini_recommendation_text() -> str:
    return (
        "For medical non-OCR crops use Google Gemini 2.5 Pro (vision) via Vertex AI "
        "with a BAA for PHI—not the consumer AI Studio key in production. "
        "Set GEMINI_API_KEY or GOOGLE_APPLICATION_CREDENTIALS; model id: gemini-2.5-pro. "
        "Use temperature 0, structured JSON output, and a strict clinical transcription prompt. "
        "Gemini 2.5 Flash is acceptable for triage; Pro is recommended for labs, dosing, and tables."
    )


def detect_non_ocr_document(
    pdf_path: str,
    *,
    start_page: int = 1,
    end_page: int | None = None,
    document_id: str | None = None,
    export_crops: bool = True,
    output_dir: str | Path = "output",
) -> NonOcrDocument:
    """
    Detect regions that are not machine-readable (native PDF text/tables).

    Returns coordinates for cropping + optional PNG crops for Gemini vision.
    """
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    doc_id = document_id or sanitize_document_id(path.name)
    out_root = Path(output_dir)

    fitz_doc = fitz.open(pdf_path)
    plumber_doc = pdfplumber.open(pdf_path)
    total = fitz_doc.page_count
    end = min(end_page or total, total)
    start = max(1, start_page)

    regions: List[NonOcrRegion] = []
    summaries: List[NonOcrPageSummary] = []
    region_counter = 0

    try:
        for page_num in range(start, end + 1):
            page = fitz_doc[page_num - 1]
            plumber_page = plumber_doc.pages[page_num - 1]
            pw, ph = page.rect.width, page.rect.height
            page_area = pw * ph

            readable, char_count = _readable_boxes(page, plumber_page, page_num)
            full_scan = page_requires_ocr(page)

            page_regions: List[NonOcrRegion] = []

            if full_scan:
                norm = [0.0, 0.0, 1.0, 1.0]
                bbox_px = [0.0, 0.0, pw, ph]
                region_counter += 1
                rid = f"p{page_num}_r{region_counter}"
                crop_rel = None
                if export_crops:
                    crop_rel = _export_crop(page, bbox_px, out_root, rid)
                page_regions.append(
                    NonOcrRegion(
                        region_id=rid,
                        page_number=page_num,
                        region_type="FULL_PAGE_SCAN",
                        bounding_box=norm,
                        bounding_box_px=bbox_px,
                        area_fraction=1.0,
                        reason="Page has no usable native text layer (image-only scan)",
                        readable_text_overlap=0.0,
                        crop_image_path=crop_rel,
                    )
                )
            else:
                dense_native = (
                    char_count >= DENSE_NATIVE_CHAR_THRESHOLD
                    or len(readable) >= DENSE_NATIVE_BOX_THRESHOLD
                )
                image_rects = _image_rects(page)
                largest_img_frac = 0.0
                if image_rects:
                    largest_img_frac = max(r.area() / page_area for r in image_rects)

                has_full_bleed = largest_img_frac >= FULL_PAGE_IMAGE_COVERAGE
                candidate_norms: List[Tuple[List[float], str, str]] = []

                for ir in image_rects:
                    norm = ir.norm(pw, ph)
                    overlap = _readable_overlap_fraction(norm, readable)
                    if overlap >= READABLE_OVERLAP_SKIP:
                        continue
                    area_frac = ir.area() / page_area if page_area else 0
                    # Text-rich page: skip full-bleed background; partner owns native text
                    if dense_native and area_frac >= FULL_PAGE_IMAGE_COVERAGE:
                        continue
                    rtype = "TABLE_IMAGE" if area_frac > 0.08 else "IMAGE"
                    reason = (
                        f"Embedded image ({area_frac:.1%} of page), "
                        f"native text overlap {overlap:.0%}"
                    )
                    candidate_norms.append((norm, rtype, reason))

                use_gaps = has_full_bleed and not dense_native
                for norm, reason in _gap_regions_from_full_bleed(
                    page, readable, use_gaps
                ):
                    overlap = _readable_overlap_fraction(norm, readable)
                    if overlap >= READABLE_OVERLAP_SKIP:
                        continue
                    candidate_norms.append((norm, "FIGURE_GAP", reason))

                merged = _merge_region_norms([c[0] for c in candidate_norms])
                for norm in merged:
                    overlap = _readable_overlap_fraction(norm, readable)
                    if overlap >= READABLE_OVERLAP_SKIP:
                        continue
                    area_frac = (norm[2] - norm[0]) * (norm[3] - norm[1])
                    if area_frac < MIN_IMAGE_AREA_FRACTION:
                        continue

                    # Pick best matching type/reason from candidates
                    rtype = "IMAGE"
                    reason = "Non-OCR visual region"
                    for cn, ct, cr in candidate_norms:
                        if boxes_overlap(norm, cn, threshold=0.4):
                            rtype = ct
                            reason = cr
                            break

                    x0, y0, x1, y1 = norm[0] * pw, norm[1] * ph, norm[2] * pw, norm[3] * ph
                    bbox_px = [x0, y0, x1, y1]
                    region_counter += 1
                    rid = f"p{page_num}_r{region_counter}"
                    crop_rel = None
                    if export_crops:
                        crop_rel = _export_crop(page, bbox_px, out_root, rid)

                    page_regions.append(
                        NonOcrRegion(
                            region_id=rid,
                            page_number=page_num,
                            region_type=rtype,  # type: ignore[arg-type]
                            bounding_box=norm,
                            bounding_box_px=bbox_px,
                            area_fraction=area_frac,
                            reason=reason,
                            readable_text_overlap=overlap,
                            crop_image_path=crop_rel,
                        )
                    )

            regions.extend(page_regions)
            summaries.append(
                NonOcrPageSummary(
                    page_number=page_num,
                    is_full_scan=full_scan,
                    native_text_char_count=char_count,
                    region_count=len(page_regions),
                )
            )

        pages_list = list(range(start, end + 1))
        return NonOcrDocument(
            document_id=doc_id,
            source_pdf=path.name,
            pages_processed=pages_list,
            total_pages_in_pdf=total,
            regions=regions,
            page_summaries=summaries,
            gemini_recommendation=_gemini_recommendation_text(),
        )
    finally:
        fitz_doc.close()
        plumber_doc.close()
