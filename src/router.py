"""Document routing: detect scanned vs native PDFs (per document and per page)."""

from __future__ import annotations

import fitz

MIN_CHARS_PER_PAGE = 50
MIN_SAMPLE_PAGES = 3


def page_requires_ocr(page: fitz.Page, char_threshold: int = MIN_CHARS_PER_PAGE) -> bool:
    """True when a single page has little or no extractable text (image-only scan)."""
    text = page.get_text("text") or ""
    return len(text.strip()) < char_threshold


def requires_ocr(file_path: str, char_threshold: int = MIN_CHARS_PER_PAGE) -> bool:
    """
    Uses PyMuPDF to estimate text density across sample pages.
    Returns True if the file appears to be a scanned image PDF overall.
    """
    doc = fitz.open(file_path)
    try:
        if doc.page_count == 0:
            return True

        pages_to_check = min(doc.page_count, MIN_SAMPLE_PAGES)
        total_chars = 0
        for i in range(pages_to_check):
            text = doc[i].get_text("text") or ""
            total_chars += len(text.strip())

        avg_chars = total_chars / pages_to_check
        return avg_chars < char_threshold
    finally:
        doc.close()


def document_is_hybrid(file_path: str, sample_stride: int = 20) -> bool:
    """True when the PDF mixes native-text pages and image-only pages."""
    doc = fitz.open(file_path)
    try:
        ocr_pages = 0
        native_pages = 0
        for i in range(0, doc.page_count, sample_stride):
            if page_requires_ocr(doc[i]):
                ocr_pages += 1
            else:
                native_pages += 1
        return ocr_pages > 0 and native_pages > 0
    finally:
        doc.close()
