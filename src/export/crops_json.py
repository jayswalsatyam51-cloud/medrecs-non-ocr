"""Compact JSON export for non-OCR cropped regions."""

from __future__ import annotations

import json
from pathlib import Path

from src.non_ocr.models import NonOcrDocument


def regions_to_crops_json(doc: NonOcrDocument, output_dir: Path) -> dict:
    """Build JSON focused on cropped regions + optional Gemini transcription."""
    regions_out = []
    for r in doc.regions:
        entry = {
            "region_id": r.region_id,
            "page_number": r.page_number,
            "region_type": r.region_type,
            "bounding_box": r.bounding_box,
            "bounding_box_px": r.bounding_box_px,
            "area_fraction": r.area_fraction,
            "reason": r.reason,
            "crop_image_path": r.crop_image_path,
            "extracted_text": r.extracted_text,
            "structured_content": r.structured_content,
            "extraction_status": r.extraction_status,
            "extraction_error": r.extraction_error,
        }
        if r.crop_image_path:
            entry["crop_exists"] = (output_dir / r.crop_image_path).is_file()
        regions_out.append(entry)

    return {
        "document_id": doc.document_id,
        "source_pdf": doc.source_pdf,
        "pages_processed": doc.pages_processed,
        "transcription_model": doc.transcription_model,
        "transcribed_at": doc.transcribed_at,
        "region_count": len(doc.regions),
        "regions": regions_out,
    }


def write_crops_json(doc: NonOcrDocument, output_dir: Path, path: Path) -> Path:
    path.write_text(
        json.dumps(regions_to_crops_json(doc, output_dir), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path
