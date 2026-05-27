"""Unified text extraction from crops: Mistral, Gemini, or Tesseract."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

from src.non_ocr.gemini_reader import transcribe_document_regions
from src.non_ocr.mistral_reader import extract_document_regions_mistral
from src.non_ocr.models import NonOcrDocument
from src.non_ocr.tesseract_extractor import extract_document_regions_tesseract

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_VALID_ENGINES = ("mistral", "gemini", "tesseract", "auto")


def get_extraction_engine() -> str:
    load_dotenv(_PROJECT_ROOT / ".env")
    engine = os.environ.get("EXTRACTION_ENGINE", "mistral").strip().lower()
    if engine not in _VALID_ENGINES:
        return "mistral"
    if engine == "auto":
        if os.environ.get("MISTRAL_API_KEY", "").strip() and not os.environ[
            "MISTRAL_API_KEY"
        ].startswith("your-"):
            return "mistral"
        if os.environ.get("GEMINI_API_KEY", "").strip():
            return "gemini"
        return "tesseract"
    return engine


def extract_document_regions(
    doc: NonOcrDocument,
    output_dir: Path,
    *,
    engine: str | None = None,
    limit: int | None = None,
    skip_existing: bool = True,
) -> NonOcrDocument:
    """Extract structured text/tables from crop PNGs."""
    use = (engine or get_extraction_engine()).lower()
    if use == "mistral":
        return extract_document_regions_mistral(
            doc, output_dir, limit=limit, skip_existing=skip_existing
        )
    if use == "gemini":
        return transcribe_document_regions(
            doc, output_dir, limit=limit, skip_existing=skip_existing
        )
    return extract_document_regions_tesseract(
        doc, output_dir, limit=limit, skip_existing=skip_existing
    )
