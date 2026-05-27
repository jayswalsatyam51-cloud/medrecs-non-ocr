"""Mistral Pixtral vision — structured text/table extraction from crop PNGs."""

from __future__ import annotations

import base64
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.non_ocr.models import NonOcrDocument, NonOcrRegion
from src.non_ocr.structured_output import parse_structured_response, structured_to_markdown

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

STRUCTURED_SYSTEM = """You extract content from a cropped region of a medical record PDF.
Return ONLY valid JSON (no markdown fences) with this exact schema:
{
  "content_type": "text|table|chart|form|handwriting|mixed",
  "page_context": "short description or null",
  "sections": [{"label": "string", "text": "string"}],
  "tables": [{"title": "string or null", "headers": ["col1"], "rows": [["a","b"]]}],
  "key_values": [{"key": "string", "value": "string"}],
  "full_text": "complete plain transcription"
}
Rules:
- Transcribe ALL visible text exactly; preserve numbers, units, dates, dosing.
- Put tabular data in tables[] with headers and rows.
- Put label:value pairs in key_values[].
- Use empty arrays when none. Use null only where schema allows.
- Do not invent clinical values. Mark illegible fragments as [illegible] in text.
"""


def load_mistral_config() -> tuple[str, str, float]:
    load_dotenv(_PROJECT_ROOT / ".env")
    api_key = os.environ.get("MISTRAL_API_KEY", "").strip()
    if not api_key or api_key.startswith("your-"):
        raise ValueError(
            "MISTRAL_API_KEY is missing. Get a key at https://console.mistral.ai/ "
            "and add it to .env"
        )
    model = os.environ.get("MISTRAL_MODEL", "pixtral-12b-2409").strip()
    delay = float(os.environ.get("MISTRAL_REQUEST_DELAY_SEC", "2"))
    return api_key, model, max(0.0, delay)


def _is_rate_limit(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "429" in msg or "rate" in msg or "quota" in msg


def extract_crop_mistral(
    client: Any,
    model: str,
    image_path: Path,
    *,
    region_type: str,
) -> tuple[dict[str, Any], str]:
    """Returns (structured dict, markdown summary)."""
    image_b64 = base64.standard_b64encode(image_path.read_bytes()).decode("ascii")
    messages = [
        {"role": "system", "content": STRUCTURED_SYSTEM},
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": f"Region type from detector: {region_type}. Extract structured content.",
                },
                {
                    "type": "image_url",
                    "image_url": f"data:image/png;base64,{image_b64}",
                },
            ],
        },
    ]

    response = client.chat.complete(
        model=model,
        messages=messages,
        temperature=0.0,
        response_format={"type": "json_object"},
    )
    raw = response.choices[0].message.content
    if not raw:
        raise ValueError("Mistral returned empty response")
    data = parse_structured_response(raw)
    markdown = structured_to_markdown(data)
    if not markdown:
        raise ValueError("Mistral JSON had no extractable content")
    return data, markdown


def extract_document_regions_mistral(
    doc: NonOcrDocument,
    output_dir: Path,
    *,
    limit: int | None = None,
    skip_existing: bool = True,
) -> NonOcrDocument:
    """Fill extracted_text + structured_content using Mistral Pixtral on each crop."""
    from mistralai.client import Mistral

    api_key, model, request_delay = load_mistral_config()
    client = Mistral(api_key=api_key)
    logger.info("Mistral model: %s (delay %ss)", model, request_delay)

    processed = 0
    regions_out: list[NonOcrRegion] = []

    for region in doc.regions:
        if limit is not None and processed >= limit:
            regions_out.append(region)
            continue

        if skip_existing and region.extraction_status == "success" and region.structured_content:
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

        last_exc: BaseException | None = None
        for attempt in range(4):
            try:
                if request_delay > 0 and processed > 0:
                    time.sleep(request_delay)
                structured, markdown = extract_crop_mistral(
                    client, model, crop_path, region_type=region.region_type
                )
                regions_out.append(
                    region.model_copy(
                        update={
                            "structured_content": structured,
                            "extracted_text": markdown,
                            "extraction_status": "success",
                            "extraction_error": None,
                        }
                    )
                )
                processed += 1
                logger.info("Mistral %s (%s chars)", region.region_id, len(markdown))
                break
            except Exception as exc:
                last_exc = exc
                if _is_rate_limit(exc) and attempt < 3:
                    time.sleep(15 * (attempt + 1))
                    continue
                regions_out.append(
                    region.model_copy(
                        update={
                            "extraction_status": "failed",
                            "extraction_error": str(exc)[:500],
                        }
                    )
                )
                processed += 1
                break
        else:
            if last_exc:
                regions_out.append(
                    region.model_copy(
                        update={
                            "extraction_status": "failed",
                            "extraction_error": str(last_exc)[:500],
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
