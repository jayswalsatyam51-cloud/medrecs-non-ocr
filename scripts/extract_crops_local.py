#!/usr/bin/env python3
"""Extract text from non-OCR crops using local Tesseract (no Gemini quota)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.export.crops_json import write_crops_json
from src.non_ocr.extract_regions import extract_document_regions
from src.non_ocr.models import NonOcrDocument

OUTPUT_DIR = ROOT / "output"
DEFAULT_INPUT = OUTPUT_DIR / "Input-Example_p1-30_non_ocr.json"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="OCR crop PNGs with Tesseract (free, local, no API)"
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if not args.input.is_file():
        print(f"Missing {args.input}. Run detect_non_ocr_p1_30.py first.", file=sys.stderr)
        return 1

    doc = NonOcrDocument.model_validate_json(args.input.read_text(encoding="utf-8"))
    stem = args.input.stem.replace("_non_ocr", "").replace("_crops", "")
    out_path = args.output or (OUTPUT_DIR / f"{stem}_crops.json")

    print(f"Extracting text from {len(doc.regions)} crop(s) with Tesseract (local)…")
    updated = extract_document_regions(
        doc,
        OUTPUT_DIR,
        engine="tesseract",
        limit=args.limit,
        skip_existing=not args.force,
    )

    full_json = OUTPUT_DIR / f"{stem}_non_ocr.json"
    full_json.write_text(updated.model_dump_json(indent=2), encoding="utf-8")
    write_crops_json(updated, OUTPUT_DIR, out_path)

    ok = sum(1 for r in updated.regions if r.extraction_status == "success")
    failed = sum(1 for r in updated.regions if r.extraction_status == "failed")
    print(f"Done. success={ok} failed={failed}")
    print(f"  Crops JSON: {out_path}")
    if failed:
        print("Tip: logos/blank areas may fail — that is normal for tiny crops.")
    return 0 if ok > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
