"""Detect non-OCR (non-machine-readable) regions for split human/LLM workflows."""

from src.non_ocr.detector import detect_non_ocr_document
from src.non_ocr.extract_regions import extract_document_regions, get_extraction_engine
from src.non_ocr.gemini_reader import load_gemini_config, transcribe_document_regions
from src.non_ocr.mistral_reader import extract_document_regions_mistral, load_mistral_config
from src.non_ocr.tesseract_extractor import extract_document_regions_tesseract
from src.non_ocr.models import NonOcrDocument, NonOcrRegion

__all__ = [
    "NonOcrDocument",
    "NonOcrRegion",
    "detect_non_ocr_document",
    "extract_document_regions",
    "extract_document_regions_tesseract",
    "extract_document_regions_mistral",
    "get_extraction_engine",
    "load_gemini_config",
    "load_mistral_config",
    "transcribe_document_regions",
]
