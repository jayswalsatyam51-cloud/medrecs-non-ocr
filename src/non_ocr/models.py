"""Schema for non-OCR region detection output."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

RegionType = Literal[
    "FULL_PAGE_SCAN",
    "IMAGE",
    "FIGURE_GAP",
    "TABLE_IMAGE",
]


class NonOcrRegion(BaseModel):
    """A single region that requires vision/OCR (your lane), not native PDF text."""

    region_id: str = Field(description="Stable id, e.g. p3_r2")
    page_number: int = Field(ge=1)
    region_type: RegionType
    bounding_box: List[float] = Field(
        description="Normalized [x_min, y_min, x_max, y_max] in 0.0–1.0"
    )
    bounding_box_px: List[float] = Field(
        description="Page coordinates [x0, y0, x1, y1] in PDF points"
    )
    area_fraction: float = Field(
        ge=0.0,
        le=1.0,
        description="Region area / page area",
    )
    reason: str = Field(description="Why this region was flagged as non-OCR")
    readable_text_overlap: float = Field(
        ge=0.0,
        le=1.0,
        description="Fraction of region covered by native PDF text/table boxes",
    )
    crop_image_path: str | None = Field(
        default=None,
        description="Relative path to PNG crop under output dir, if exported",
    )
    extracted_text: str | None = Field(
        default=None,
        description="Human-readable markdown summary of crop content",
    )
    structured_content: Dict[str, Any] | None = Field(
        default=None,
        description="Structured JSON from LLM (tables, key_values, sections)",
    )
    extraction_status: Literal["pending", "success", "failed", "skipped"] = Field(
        default="pending",
        description="Gemini transcription status for this region",
    )
    extraction_error: str | None = Field(
        default=None,
        description="Error message when extraction_status is failed",
    )

    @field_validator("bounding_box")
    @classmethod
    def validate_norm_box(cls, box: List[float]) -> List[float]:
        if len(box) != 4:
            raise ValueError("bounding_box must have 4 coordinates")
        for c in box:
            if not 0.0 <= c <= 1.0:
                raise ValueError("bounding_box coordinates must be in [0, 1]")
        return box


class NonOcrPageSummary(BaseModel):
    page_number: int = Field(ge=1)
    is_full_scan: bool
    native_text_char_count: int = Field(ge=0)
    region_count: int = Field(ge=0)


class NonOcrDocument(BaseModel):
    document_id: str
    source_pdf: str
    pages_processed: List[int]
    total_pages_in_pdf: int = Field(ge=1)
    regions: List[NonOcrRegion]
    page_summaries: List[NonOcrPageSummary]
    gemini_recommendation: str = Field(
        description="Which Gemini model/API to use for reading crops (guidance only)"
    )
    transcription_model: Optional[str] = Field(
        default=None,
        description="Gemini model id used when regions were transcribed",
    )
    transcribed_at: Optional[str] = Field(
        default=None,
        description="ISO timestamp when Gemini transcription completed",
    )
