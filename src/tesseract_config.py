"""Locate Tesseract binary on macOS / Linux / Windows."""

from __future__ import annotations

import os
import shutil

TESSERACT_PATH: str | None = shutil.which("tesseract")


def configure_tesseract() -> str:
    global TESSERACT_PATH
    if TESSERACT_PATH:
        return TESSERACT_PATH
    for candidate in (
        "/opt/homebrew/bin/tesseract",
        "/usr/local/bin/tesseract",
        "/usr/bin/tesseract",
    ):
        if os.path.isfile(candidate):
            TESSERACT_PATH = candidate
            return candidate
    raise RuntimeError(
        "Tesseract is not installed. macOS: brew install tesseract\n"
        "Ubuntu: sudo apt install tesseract-ocr"
    )
