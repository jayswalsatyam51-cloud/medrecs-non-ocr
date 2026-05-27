"""Suppress noisy pdfminer/pdfplumber console warnings on large medical PDFs."""

from __future__ import annotations

import logging
import warnings

_CONFIGURED = False

# pdfminer logs "Could not get FontBBox from font descriptor..." for broken fonts
_PDF_LOGGERS = (
    "pdfminer",
    "pdfminer.pdffont",
    "pdfminer.pdfparser",
    "pdfminer.pdfdocument",
    "pdfminer.pdfinterp",
    "pdfminer.pdfdevice",
    "pdfminer.cmapdb",
    "pdfminer.converter",
    "pdfplumber",
)


def silence_pdf_parser_noise() -> None:
    """Call once at process startup before opening PDFs with pdfplumber."""
    global _CONFIGURED
    if _CONFIGURED:
        return

    for name in _PDF_LOGGERS:
        logging.getLogger(name).setLevel(logging.ERROR)

    # Some pdfminer builds emit via warnings
    warnings.filterwarnings(
        "ignore",
        message=".*FontBBox.*",
        category=UserWarning,
    )

    _CONFIGURED = True
