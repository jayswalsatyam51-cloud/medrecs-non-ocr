#!/usr/bin/env python3
"""Detect non-OCR regions then extract text from each crop via Gemini (one command)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.export.crops_json import write_crops_json
from src.export.non_ocr_annotated_pdf import build_non_ocr_annotated_pdf
from src.non_ocr import detect_non_ocr_document
from src.non_ocr.extract_regions import extract_document_regions, get_extraction_engine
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
    stem = f"{INPUT_PDF.stem}_p{START}-{END}"

    print(f"Step 1/2: Detecting non-OCR regions (pages {START}–{END})…")
    doc = detect_non_ocr_document(
        str(INPUT_PDF),
        start_page=START,
        end_page=END,
        export_crops=True,
        output_dir=str(OUTPUT_DIR),
    )
    print(f"  Found {len(doc.regions)} region(s)")

    engine = get_extraction_engine()
    print(f"Step 2/2: Extracting text with {engine}…")
    doc = extract_document_regions(
        doc, OUTPUT_DIR, engine=engine, skip_existing=False
    )

    json_path = OUTPUT_DIR / f"{stem}_non_ocr.json"
    crops_path = OUTPUT_DIR / f"{stem}_crops.json"
    ann_path = OUTPUT_DIR / f"{stem}_non_ocr_annotated.pdf"

    json_path.write_text(doc.model_dump_json(indent=2), encoding="utf-8")
    write_crops_json(doc, OUTPUT_DIR, crops_path)
    build_non_ocr_annotated_pdf(str(INPUT_PDF), doc, str(ann_path))

    ok = sum(1 for r in doc.regions if r.extraction_status == "success")
    failed = sum(1 for r in doc.regions if r.extraction_status == "failed")
    pending = sum(1 for r in doc.regions if r.extraction_status == "pending")

    print(f"Done. text extracted: {ok}  failed: {failed}  pending: {pending}")
    print(f"  Crops JSON (with extracted_text): {crops_path}")
    print(f"  Full JSON: {json_path}")
    if failed:
        print("Re-run: python scripts/transcribe_non_ocr_gemini.py --input", crops_path)
    return 0 if pending == 0 and failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
