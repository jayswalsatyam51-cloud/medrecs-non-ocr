"""Local OCR on crop PNGs — no API key, no rate limits."""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from pathlib import Path

import pytesseract
from PIL import Image, ImageOps

from src.non_ocr.models import NonOcrDocument, NonOcrRegion
from src.tesseract_config import configure_tesseract

logger = logging.getLogger(__name__)

_TESS_CONFIG = "--oem 3 --psm 6"
_TABLE_MIN_WORDS = 6


def _prepare_image(path: Path) -> Image.Image:
    img = Image.open(path).convert("RGB")
    gray = ImageOps.grayscale(img)
    return ImageOps.autocontrast(gray)


def _words_from_data(data: dict) -> list[tuple[int, int, str]]:
    """(top, left, text) for confident words."""
    out: list[tuple[int, int, str]] = []
    for i, txt in enumerate(data.get("text", [])):
        t = (txt or "").strip()
        if not t:
            continue
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            continue
        if conf < 25:
            continue
        out.append((int(data["top"][i]), int(data["left"][i]), t))
    return out


def _words_to_markdown_table(words: list[tuple[int, int, str]]) -> str | None:
    if len(words) < _TABLE_MIN_WORDS:
        return None
    words.sort(key=lambda w: (w[0], w[1]))
    heights = [w[0] for w in words]
    row_tol = max(10, (max(heights) - min(heights)) // 20 or 10)

    rows: list[list[tuple[int, str]]] = []
    row_tops: list[int] = []
    for top, left, txt in words:
        for i, rt in enumerate(row_tops):
            if abs(rt - top) <= row_tol:
                rows[i].append((left, txt))
                break
        else:
            row_tops.append(top)
            rows.append([(left, txt)])

    if len(rows) < 2:
        return None
    grid: list[list[str]] = []
    for row in rows:
        row.sort(key=lambda x: x[0])
        grid.append([t for _, t in row])
    col_count = max(len(r) for r in grid)
    if col_count < 2:
        return None
    for r in grid:
        while len(r) < col_count:
            r.append("")
    sep = "| " + " | ".join("---" for _ in range(col_count)) + " |"
    lines = ["| " + " | ".join(grid[0]) + " |", sep]
    for r in grid[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def extract_text_from_crop(image_path: Path, *, region_type: str) -> str:
    """OCR one PNG; plain text or markdown table when layout is tabular."""
    configure_tesseract()
    img = _prepare_image(image_path)
    data = pytesseract.image_to_data(
        img, config=_TESS_CONFIG, output_type=pytesseract.Output.DICT
    )
    words = _words_from_data(data)

    if region_type in ("TABLE_IMAGE", "FULL_PAGE_SCAN") or len(words) >= _TABLE_MIN_WORDS:
        table_md = _words_to_markdown_table(words)
        if table_md:
            return table_md

    text = pytesseract.image_to_string(img, config=_TESS_CONFIG).strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    if len(text) < 2 and words:
        text = " ".join(w[2] for w in sorted(words, key=lambda x: (x[0], x[1])))
    if len(text) < 2:
        raise ValueError("Tesseract found little or no text in this crop")
    return text


def extract_document_regions_tesseract(
    doc: NonOcrDocument,
    output_dir: Path,
    *,
    limit: int | None = None,
    skip_existing: bool = True,
) -> NonOcrDocument:
    """Fill extracted_text using local Tesseract on each crop."""
    configure_tesseract()
    processed = 0
    regions_out: list[NonOcrRegion] = []

    for region in doc.regions:
        if limit is not None and processed >= limit:
            regions_out.append(region)
            continue

        if skip_existing and region.extraction_status == "success" and region.extracted_text:
            regions_out.append(region)
            continue

        if not region.crop_image_path:
            regions_out.append(
                region.model_copy(
                    update={
                        "extraction_status": "skipped",
                        "extraction_error": "No crop image path",
                    }
                )
            )
            continue

        crop_path = output_dir / region.crop_image_path
        if not crop_path.is_file():
            regions_out.append(
                region.model_copy(
                    update={
                        "extraction_status": "failed",
                        "extraction_error": f"Crop not found: {crop_path}",
                    }
                )
            )
            continue

        try:
            text = extract_text_from_crop(crop_path, region_type=region.region_type)
            regions_out.append(
                region.model_copy(
                    update={
                        "extracted_text": text,
                        "extraction_status": "success",
                        "extraction_error": None,
                    }
                )
            )
            processed += 1
            logger.info("Tesseract %s (%s chars)", region.region_id, len(text))
        except Exception as exc:
            regions_out.append(
                region.model_copy(
                    update={
                        "extraction_status": "failed",
                        "extraction_error": str(exc)[:500],
                    }
                )
            )
            processed += 1

    return doc.model_copy(
        update={
            "regions": regions_out,
            "transcription_model": "tesseract-local",
            "transcribed_at": datetime.now(timezone.utc).isoformat(),
        }
    )
