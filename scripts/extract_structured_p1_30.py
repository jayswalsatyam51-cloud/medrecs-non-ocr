#!/usr/bin/env python3
"""Extract fine-grained layout (TEXT/TABLE/IMAGE/HEADER/FOOTER) → structured JSON + annotated PDF."""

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

    by_type: dict[str, int] = {}
    for el in payload.elements:
        by_type[el.element_type] = by_type.get(el.element_type, 0) + 1
    non_ocr = sum(1 for el in payload.elements if el.is_non_ocr)

    print(f"Done. {len(payload.elements)} elements on pages {START}–{END}.")
    print(f"  By type: {by_type}")
    print(f"  Non-OCR (IMAGE) elements: {non_ocr}")
    print(f"  JSON: {json_path}")
    print(f"  Annotated PDF: {ann_path}")

    p13 = [e for e in payload.elements if e.page_number == 13]
    if p13:
        print(f"\n  Page 13: {len(p13)} elements (reference example has ~29)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
