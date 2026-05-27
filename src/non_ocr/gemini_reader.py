"""Transcribe non-OCR crop images with Gemini vision."""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.non_ocr.models import NonOcrDocument, NonOcrRegion

logger = logging.getLogger(__name__)

MEDICAL_TRANSCRIPTION_PROMPT = """You are transcribing a cropped region from a medical record PDF.
The region may contain handwriting, printed text, tables, charts, graphs, stamps, or mixed content.

Rules:
- Transcribe ALL visible text exactly; preserve numbers, units, dates, and medical abbreviations.
- For tables, output markdown table format.
- For charts/graphs without readable text, describe axes, labels, and key values briefly.
- If illegible, write [illegible] for that fragment only.
- Do not invent or guess clinical values.
- Output plain text or markdown only — no preamble or commentary.
"""


def load_gemini_config() -> tuple[str, str, float]:
    """Load GEMINI_API_KEY, GEMINI_MODEL, and optional delay from project .env."""
    load_dotenv(_PROJECT_ROOT / ".env")
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key or api_key.startswith("your-"):
        raise ValueError(
            "GEMINI_API_KEY is missing. Add it to .env (see .env.example)."
        )
    model = os.environ.get("GEMINI_MODEL", "gemini-2.5-pro").strip()
    delay = float(os.environ.get("GEMINI_REQUEST_DELAY_SEC", "13"))
    return api_key, model, max(0.0, delay)


def _load_config() -> tuple[str, str]:
    api_key, model, _ = load_gemini_config()
    return api_key, model


def _is_rate_limit_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "429" in msg or "resource_exhausted" in msg or "quota" in msg


def transcribe_crop(
    client: genai.Client,
    model: str,
    image_path: Path,
    *,
    region_type: str,
    max_retries: int = 4,
) -> str:
    """Send one PNG crop to Gemini and return transcribed text."""
    image_bytes = image_path.read_bytes()
    prompt = (
        f"{MEDICAL_TRANSCRIPTION_PROMPT}\n"
        f"Region type from detector: {region_type}."
    )
    last_exc: BaseException | None = None
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=model,
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
                    prompt,
                ],
                config=types.GenerateContentConfig(temperature=0),
            )
            text = (response.text or "").strip()
            if not text:
                raise ValueError("Gemini returned empty transcription")
            return text
        except Exception as exc:
            last_exc = exc
            if _is_rate_limit_error(exc) and attempt < max_retries - 1:
                wait = 15 * (attempt + 1)
                logger.warning("Rate limit, retry in %ss (%s)", wait, image_path.name)
                time.sleep(wait)
                continue
            raise
    if last_exc:
        raise last_exc
    raise RuntimeError("transcribe_crop failed without exception")


def transcribe_document_regions(
    doc: NonOcrDocument,
    output_dir: Path,
    *,
    limit: int | None = None,
    skip_existing: bool = True,
) -> NonOcrDocument:
    """
    Fill extracted_text on each region using Gemini vision on crop PNGs.

    Args:
        doc: Detection result (with crop_image_path set).
        output_dir: Base dir for relative crop paths (usually project output/).
        limit: Max regions to process (None = all).
        skip_existing: Skip regions that already have extraction_status success.
    """
    api_key, model, request_delay = load_gemini_config()
    client = genai.Client(api_key=api_key)
    logger.info("Gemini model: %s (delay between requests: %ss)", model, request_delay)

    processed = 0
    regions_out: list[NonOcrRegion] = []

    for region in doc.regions:
        if limit is not None and processed >= limit:
            regions_out.append(region)
            continue

        if skip_existing and region.extraction_status == "success" and region.extracted_text:
            regions_out.append(region)
            continue

        if not region.crop_image_path:
            regions_out.append(
                region.model_copy(
                    update={
                        "extraction_status": "skipped",
                        "extraction_error": "No crop image path",
                    }
                )
            )
            continue

        crop_path = output_dir / region.crop_image_path
        if not crop_path.is_file():
            regions_out.append(
                region.model_copy(
                    update={
                        "extraction_status": "failed",
                        "extraction_error": f"Crop not found: {crop_path}",
                    }
                )
            )
            continue

        try:
            if request_delay > 0 and processed > 0:
                time.sleep(request_delay)
            text = transcribe_crop(
                client, model, crop_path, region_type=region.region_type
            )
            regions_out.append(
                region.model_copy(
                    update={
                        "extracted_text": text,
                        "extraction_status": "success",
                        "extraction_error": None,
                    }
                )
            )
            processed += 1
            logger.info("Transcribed %s (%s chars)", region.region_id, len(text))
        except Exception as exc:
            logger.warning("Failed %s: %s", region.region_id, exc)
            regions_out.append(
                region.model_copy(
                    update={
                        "extraction_status": "failed",
                        "extraction_error": str(exc)[:500],
                    }
                )
            )
            processed += 1

    return doc.model_copy(
        update={
            "regions": regions_out,
            "transcription_model": model,
            "transcribed_at": datetime.now(timezone.utc).isoformat(),
        }
    )
