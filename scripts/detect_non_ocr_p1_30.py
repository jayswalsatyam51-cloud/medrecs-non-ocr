#!/usr/bin/env python3
"""
Detect layout on Input-Example.pdf pages 1–30.

Writes structured_document-style JSON (TEXT/TABLE/IMAGE/HEADER/FOOTER + boxes)
and an annotated PDF. IMAGE elements are the non-OCR lane (charts, banners).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.export.structured_annotated_pdf import build_structured_annotated_pdf
from src.layout import extract_structured_document
from src.utils.pdf_logging import silence_pdf_parser_noise

silence_pdf_parser_noise()

INPUT_PDF = ROOT / "Input-Example.pdf"
OUTPUT_DIR = ROOT / "output"
START = 1
END = 30


def main() -> int:
    if not INPUT_PDF.is_file():
        print(f"Missing {INPUT_PDF}", file=sys.stderr)
        return 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Extracting layout: {INPUT_PDF.name} pages {START}–{END}…")
    payload = extract_structured_document(
        str(INPUT_PDF),
        start_page=START,
        end_page=END,
    )

    json_path = OUTPUT_DIR / "Input-Example_p1-30_structured.json"
    data = json.loads(payload.model_dump_json(exclude_none=True))
    json_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    ann_path = OUTPUT_DIR / "Input-Example_p1-30_structured_annotated.pdf"
    build_structured_annotated_pdf(
        str(INPUT_PDF), payload, str(ann_path), start_page=START, end_page=END
    )

    non_ocr = sum(1 for e in payload.elements if e.is_non_ocr)
    by_type: dict[str, int] = {}
    for el in payload.elements:
        by_type[el.element_type] = by_type.get(el.element_type, 0) + 1

    print(f"Done. {len(payload.elements)} elements ({non_ocr} IMAGE / non-OCR).")
    print(f"  By type: {by_type}")
    print(f"  JSON: {json_path}")
    print(f"  Annotated PDF: {ann_path}")

    print("\n--- Per-page IMAGE (non-OCR) counts ---")
    from collections import defaultdict

    per_page: dict[int, int] = defaultdict(int)
    for el in payload.elements:
        if el.is_non_ocr:
            per_page[el.page_number] += 1
    for pn in sorted(per_page):
        print(f"  p{pn:2d}: {per_page[pn]} IMAGE box(es)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
