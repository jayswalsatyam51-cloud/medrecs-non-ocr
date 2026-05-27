"""Unified raw extraction payload schema."""

from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

ElementType = Literal["TEXT", "TABLE", "IMAGE", "HEADER", "FOOTER"]


class ExtractedElement(BaseModel):
    element_type: ElementType = Field(
        description="TEXT, TABLE, IMAGE, HEADER, or FOOTER"
    )
    page_number: int = Field(description="The 1-indexed page number", ge=1)
    content: str = Field(
        description=(
            "TEXT/HEADER/FOOTER: raw string. TABLE: Markdown table. "
            "IMAGE: '(empty)' for non-OCR graphics"
        )
    )
    bounding_boxes: List[List[float]] = Field(
        description="Normalized [[x_min, y_min, x_max, y_max]] in 0.0–1.0"
    )
    is_non_ocr: Optional[bool] = Field(
        default=None,
        description="True for IMAGE / full-page scan regions (vision lane)",
    )

    @field_validator("bounding_boxes")
    @classmethod
    def validate_boxes(cls, boxes: List[List[float]]) -> List[List[float]]:
        for box in boxes:
            if len(box) != 4:
                raise ValueError("Each bounding box must have exactly 4 coordinates")
            for coord in box:
                if not 0.0 <= coord <= 1.0:
                    raise ValueError("Bounding box coordinates must be between 0.0 and 1.0")
        return boxes


class ParsedDocumentPayload(BaseModel):
    document_id: str
    total_pages: int = Field(ge=1)
    is_scanned_ocr: bool = Field(
        description="True when processed by the OCR pipeline"
    )
    elements: List[ExtractedElement] = Field(
        description="Chronological list of extracted items"
    )
