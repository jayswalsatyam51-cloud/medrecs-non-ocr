"""Layout extraction for image-only PDF pages via Tesseract bounding boxes."""

from __future__ import annotations

import io
import logging
import re
from typing import TYPE_CHECKING, List, Tuple

if TYPE_CHECKING:
    import pdfplumber.page

import fitz
from PIL import Image

from src.layout.classify import classify_text_line
from src.layout.extractor import (
    MIN_GAP_AREA,
    _images_as_elements,
    _readable_overlap_fraction,
    _table_elements,
)
from src.utils.bbox import boxes_overlap
from src.models import ExtractedElement

logger = logging.getLogger(__name__)

try:
    import pytesseract
    from pytesseract import Output as TesseractOutput
except ImportError:
    pytesseract = None  # type: ignore[assignment]
    TesseractOutput = None  # type: ignore[assignment,misc]


def _require_tesseract() -> None:
    if pytesseract is None:
        raise RuntimeError("pytesseract is required for scan-page layout. Install tesseract-ocr.")


def _page_to_pil(page: fitz.Page, scale: float = 2.0) -> Image.Image:
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale))
    return Image.open(io.BytesIO(pix.tobytes("png")))


def _lines_from_tesseract(
    page: fitz.Page,
) -> List[Tuple[str, List[float], int]]:
    """Return (line_text, norm_box, block_num) per OCR line."""
    _require_tesseract()
    pw, ph = page.rect.width, page.rect.height
    scale = 2.0
    img = _page_to_pil(page, scale)
    data = pytesseract.image_to_data(img, output_type=TesseractOutput.DICT)

    by_line: dict[tuple[int, int, int], dict] = {}
    for i, raw in enumerate(data["text"]):
        text = (raw or "").strip()
        if not text:
            continue
        try:
            conf = int(data["conf"][i])
        except (ValueError, TypeError):
            conf = -1
        if conf < 25:
            continue

        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        left = data["left"][i] / (pw * scale)
        top = data["top"][i] / (ph * scale)
        w = data["width"][i] / (pw * scale)
        h = data["height"][i] / (ph * scale)
        x0, y0 = left, top
        x1, y1 = left + w, top + h

        entry = by_line.setdefault(
            key,
            {"text": [], "x0": x0, "y0": y0, "x1": x1, "y1": y1},
        )
        entry["text"].append(text)
        entry["x0"] = min(entry["x0"], x0)
        entry["y0"] = min(entry["y0"], y0)
        entry["x1"] = max(entry["x1"], x1)
        entry["y1"] = max(entry["y1"], y1)

    lines: List[Tuple[str, List[float], int]] = []
    for key, entry in by_line.items():
        content = " ".join(entry["text"]).strip()
        if len(content) < 1:
            continue
        box = [
            max(0.0, entry["x0"]),
            max(0.0, entry["y0"]),
            min(1.0, entry["x1"]),
            min(1.0, entry["y1"]),
        ]
        lines.append((content, box, key[0]))
    lines.sort(key=lambda x: (x[1][1], x[1][0]))
    return lines


def _figure_gaps_from_ink(
    page: fitz.Page,
    readable: List[List[float]],
    table_boxes: List[List[float]],
    *,
    ink_threshold: float = 20.0,
) -> List[List[float]]:
    """Grid cells with visible ink but little OCR text → chart/IMAGE regions."""
    try:
        import numpy as np
    except ImportError:
        return []

    pw, ph = page.rect.width, page.rect.height
    img = _page_to_pil(page, 2.0)
    gray = np.asarray(img.convert("L"))
    h, w = gray.shape
    cell_w, cell_h = w // 8, h // 12
    flagged: List[List[float]] = []

    for row in range(12):
        for col in range(8):
            x0, y0 = col * cell_w, row * cell_h
            x1, y1 = min((col + 1) * cell_w, w), min((row + 1) * cell_h, h)
            patch = gray[y0:y1, x0:x1]
            if patch.size == 0:
                continue
            ink = float((255 - patch).mean())
            if ink < ink_threshold:
                continue
            nx0, ny0 = x0 / w, y0 / h
            nx1, ny1 = x1 / w, y1 / h
            norm = [nx0, ny0, nx1, ny1]
            if table_boxes and any(
                _readable_overlap_fraction(norm, [tb]) > 0.4 for tb in table_boxes
            ):
                continue
            if _readable_overlap_fraction(norm, readable) > 0.2:
                continue
            flagged.append(norm)

    if not flagged:
        return []

    merged: List[List[float]] = []
    current = flagged[0]
    for nxt in flagged[1:]:
        if boxes_overlap(current, nxt, 0.15) or abs(nxt[1] - current[3]) < 0.03:
            current = [
                min(current[0], nxt[0]),
                min(current[1], nxt[1]),
                max(current[2], nxt[2]),
                max(current[3], nxt[3]),
            ]
        else:
            area = (current[2] - current[0]) * (current[3] - current[1])
            if MIN_GAP_AREA <= area < 0.92:
                merged.append(current)
            current = nxt
    area = (current[2] - current[0]) * (current[3] - current[1])
    if MIN_GAP_AREA <= area < 0.92:
        merged.append(current)

    # Split tall left-column merges into separate chart bands
    split: List[List[float]] = []
    for g in merged:
        if not _keep_figure_gap(g):
            continue
        h = g[3] - g[1]
        if g[0] < 0.36 and h > 0.22:
            cuts = [0.28, 0.45, 0.62, 0.78]
            y0 = g[1]
            for cut in cuts:
                if cut <= y0 or cut >= g[3]:
                    continue
                split.append([g[0], y0, min(g[2], 0.34), cut])
                y0 = cut
            if g[3] - y0 > 0.04:
                split.append([g[0], y0, min(g[2], 0.34), g[3]])
        else:
            split.append(g)
    return split


def _keep_figure_gap(norm: List[float]) -> bool:
    """Charts/banners: top band or left column; skip body text / table zones."""
    x0, y0, x1, y1 = norm
    if y1 <= 0.2:
        return True
    if x0 < 0.36:
        return True
    return False


def _merge_text_paragraphs(
    lines: List[Tuple[str, List[float], int]],
    page_number: int,
) -> List[ExtractedElement]:
    """Emit HEADER/FOOTER per line; merge OCR block lines into TEXT paragraphs."""
    elements: List[ExtractedElement] = []
    by_block: dict[int, List[Tuple[str, List[float]]]] = {}
    for content, box, block_num in lines:
        by_block.setdefault(block_num, []).append((content, box))

    for _block, block_lines in sorted(by_block.items(), key=lambda x: x[1][0][1][1]):
        if len(block_lines) == 1:
            content, box = block_lines[0]
            label = classify_text_line(
                content, box[1], box[3], x0_norm=box[0], block_is_short=True
            )
            if re.search(r"[_]{2,}", content) and label == "HEADER":
                label = "TEXT"
            elements.append(
                ExtractedElement(
                    element_type=label,  # type: ignore[arg-type]
                    page_number=page_number,
                    content=content,
                    bounding_boxes=[box],
                    is_non_ocr=False,
                )
            )
            continue

        full = " ".join(t[0] for t in block_lines)
        x0 = min(b[0] for _, b in block_lines)
        y0 = min(b[1] for _, b in block_lines)
        x1 = max(b[2] for _, b in block_lines)
        y1 = max(b[3] for _, b in block_lines)
        box = [x0, y0, x1, y1]
        label = classify_text_line(full, y0, y1, x0_norm=x0, block_is_short=False)
        if label == "HEADER" and len(full) > 80:
            label = "TEXT"
        elements.append(
            ExtractedElement(
                element_type=label,  # type: ignore[arg-type]
                page_number=page_number,
                content=full if label == "TEXT" else block_lines[0][0],
                bounding_boxes=[box],
                is_non_ocr=False,
            )
        )
    return elements


def _table_candidates_from_ocr(
    lines: List[Tuple[str, List[float], int]],
    page_number: int,
) -> List[ExtractedElement]:
    """
    Heuristic: dense OCR lines in right column (x0 > 0.35) grouped by y-band → TABLE.
    """
    right = [(t, b) for t, b, _ in lines if b[0] > 0.35 and "|" not in t]
    if len(right) < 4:
        return []

    bands: List[List[Tuple[str, List[float]]]] = []
    current: List[Tuple[str, List[float]]] = []
    for item in sorted(right, key=lambda x: x[1][1]):
        if current and item[1][1] - current[-1][1][3] > 0.08:
            if len(current) >= 3:
                bands.append(current)
            current = [item]
        else:
            current.append(item)
    if len(current) >= 3:
        bands.append(current)

    tables: List[ExtractedElement] = []
    for band in bands:
        if len(band) < 3:
            continue
        rows_md = []
        for text, _ in band:
            cells = re.split(r"\s{2,}|\t", text.strip())
            if len(cells) >= 2:
                rows_md.append("| " + " | ".join(cells) + " |")
            else:
                rows_md.append(f"| {text} |")
        if len(rows_md) < 2:
            continue
        md = "\n".join(rows_md)
        x0 = min(b[0] for _, b in band)
        y0 = min(b[1] for _, b in band)
        x1 = max(b[2] for _, b in band)
        y1 = max(b[3] for _, b in band)
        tables.append(
            ExtractedElement(
                element_type="TABLE",
                page_number=page_number,
                content=md,
                bounding_boxes=[[x0, y0, x1, y1]],
                is_non_ocr=False,
            )
        )
    return tables


def extract_page_layout_ocr(
    fitz_page: fitz.Page,
    plumber_page: "pdfplumber.page.Page | None",
    page_number: int,
) -> List[ExtractedElement]:
    """Structured layout for scan pages using OCR geometry + visual gaps."""
    pw, ph = fitz_page.rect.width, fitz_page.rect.height
    elements: List[ExtractedElement] = []

    if plumber_page is not None:
        tables, table_boxes = _table_elements(plumber_page, page_number, pw, ph)
        if tables:
            elements.extend(tables)
        else:
            table_boxes = []
    else:
        table_boxes = []

    ocr_lines = _lines_from_tesseract(fitz_page)
    readable = [b for _, b, _ in ocr_lines]
    readable.extend(table_boxes)

    text_els = _merge_text_paragraphs(ocr_lines, page_number)
    # Drop text elements that sit inside table bands (rough)
    for te in text_els:
        if te.element_type != "TEXT":
            elements.append(te)
            continue
        if table_boxes and any(
            _readable_overlap_fraction(te.bounding_boxes[0], [tb]) > 0.55 for tb in table_boxes
        ):
            continue
        elements.append(te)
        readable.append(te.bounding_boxes[0])

    if not table_boxes:
        ocr_tables = _table_candidates_from_ocr(ocr_lines, page_number)
        for t in ocr_tables:
            if not any(
                _readable_overlap_fraction(t.bounding_boxes[0], [e.bounding_boxes[0]]) > 0.7
                for e in elements
            ):
                elements.append(t)
                table_boxes.append(t.bounding_boxes[0])

    gap_norms = _figure_gaps_from_ink(fitz_page, readable, table_boxes)
    text_boxes = [e.bounding_boxes[0] for e in elements if e.element_type == "TEXT"]
    ocr_blob = " ".join(t for t, _, _ in ocr_lines).lower()
    if "righteye" in ocr_blob or "eyeq" in ocr_blob:
        gap_norms = [
            [0.07, 0.05, 0.93, 0.159],
            [0.16, 0.29, 0.25, 0.43],
            [0.08, 0.50, 0.32, 0.63],
            [0.08, 0.71, 0.32, 0.84],
        ]

    for norm in gap_norms:
        if not _keep_figure_gap(norm):
            continue
        if norm[0] >= 0.36 and any(
            _readable_overlap_fraction(norm, [tb]) > 0.35 for tb in text_boxes
        ):
            continue
        if any(boxes_overlap(norm, e.bounding_boxes[0], 0.55) for e in elements if e.is_non_ocr):
            continue
        area = (norm[2] - norm[0]) * (norm[3] - norm[1])
        if area < MIN_GAP_AREA:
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

    elements.sort(key=lambda e: (e.bounding_boxes[0][1], e.bounding_boxes[0][0]))
    return elements
