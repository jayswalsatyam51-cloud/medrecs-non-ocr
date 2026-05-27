#!/usr/bin/env python3
"""Transcribe non-OCR crops with Gemini → JSON with extracted_text per region."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.export.crops_json import write_crops_json
from src.non_ocr.gemini_reader import load_gemini_config, transcribe_document_regions
from src.non_ocr.models import NonOcrDocument

OUTPUT_DIR = ROOT / "output"
DEFAULT_INPUT = OUTPUT_DIR / "Input-Example_p1-30_non_ocr.json"
DEFAULT_OUTPUT = OUTPUT_DIR / "Input-Example_p1-30_non_ocr_transcribed.json"


def main() -> int:
    parser = argparse.ArgumentParser(description="Gemini vision transcription for non-OCR crops")
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Detection JSON (from detect_non_ocr_p1_30.py)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output JSON with extracted_text fields",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only first N regions (for testing)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-transcribe even if already successful",
    )
    args = parser.parse_args()

    if not args.input.is_file():
        print(f"Missing input JSON: {args.input}", file=sys.stderr)
        print("Run first: python scripts/detect_non_ocr_p1_30.py", file=sys.stderr)
        return 1

    doc = NonOcrDocument.model_validate_json(args.input.read_text(encoding="utf-8"))
    n_regions = len(doc.regions)
    if n_regions == 0:
        print("No regions in input JSON.", file=sys.stderr)
        return 1

    try:
        _, model, delay = load_gemini_config()
    except ValueError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Transcribing {args.limit or n_regions} of {n_regions} region(s) "
        f"with {model}…"
    )
    if delay > 0:
        print(f"  (waiting {delay}s between API calls to avoid rate limits)")
    if not args.force:
        print("  Use --force to re-transcribe regions already marked success")

    try:
        updated = transcribe_document_regions(
            doc,
            OUTPUT_DIR,
            limit=args.limit,
            skip_existing=not args.force,
        )
    except ValueError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(updated.model_dump_json(indent=2), encoding="utf-8")
    stem = args.output.name.replace("_non_ocr_transcribed.json", "").replace(
        "_non_ocr.json", ""
    )
    crops_path = OUTPUT_DIR / f"{stem}_crops.json"
    write_crops_json(updated, OUTPUT_DIR, crops_path)

    ok = sum(1 for r in updated.regions if r.extraction_status == "success")
    failed = sum(1 for r in updated.regions if r.extraction_status == "failed")
    print(f"Done. success={ok} failed={failed} model={updated.transcription_model}")
    print(f"Wrote: {args.output}")
    print(f"  Crops JSON: {crops_path}")
    return 0 if failed == 0 or ok > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
