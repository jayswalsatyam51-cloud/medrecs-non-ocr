"""
MedRecs Streamlit — structured layout (TEXT/TABLE/IMAGE/HEADER/FOOTER) or legacy non-OCR crops.
"""

from __future__ import annotations

import json
import tempfile
from collections import Counter
from pathlib import Path

import fitz
import streamlit as st
from dotenv import load_dotenv

from src.export.crops_json import regions_to_crops_json, write_crops_json
from src.export.non_ocr_annotated_pdf import build_non_ocr_annotated_pdf
from src.export.structured_annotated_pdf import build_structured_annotated_pdf
from src.layout import extract_structured_document
from src.models import ExtractedElement, ParsedDocumentPayload
from src.non_ocr import detect_non_ocr_document
from src.non_ocr.extract_regions import extract_document_regions, get_extraction_engine
from src.non_ocr.gemini_reader import load_gemini_config
from src.non_ocr.mistral_reader import load_mistral_config
from src.non_ocr.tesseract_extractor import configure_tesseract
from src.non_ocr.models import NonOcrDocument, NonOcrRegion
from src.utils.pdf_logging import silence_pdf_parser_noise

silence_pdf_parser_noise()

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "output"
DEFAULT_PDF = ROOT / "Input-Example.pdf"
MAX_UPLOAD_MB = 50

load_dotenv(ROOT / ".env")


def _gemini_configured() -> tuple[bool, str, str]:
    try:
        _, model, delay = load_gemini_config()
        return True, model, f"{delay}s between requests"
    except ValueError as exc:
        return False, "", str(exc)


def _mistral_configured() -> tuple[bool, str, str]:
    try:
        _, model, delay = load_mistral_config()
        return True, model, f"{delay}s between requests"
    except ValueError as exc:
        return False, "", str(exc)


def _text_stats(doc: NonOcrDocument) -> tuple[int, int, int, int]:
    success = sum(
        1
        for r in doc.regions
        if r.extraction_status == "success" and r.extracted_text
    )
    failed = sum(1 for r in doc.regions if r.extraction_status == "failed")
    pending = sum(
        1
        for r in doc.regions
        if r.extraction_status not in ("success", "failed")
        or (r.extraction_status == "success" and not r.extracted_text)
    )
    return success, failed, pending, len(doc.regions)


def _save_outputs(
    doc: NonOcrDocument,
    pdf_path: str,
    stem: str,
    *,
    write_annotated: bool = True,
) -> tuple[Path, Path, Path]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    full_json = OUTPUT_DIR / f"{stem}_non_ocr.json"
    crops_json = OUTPUT_DIR / f"{stem}_crops.json"
    ann_pdf = OUTPUT_DIR / f"{stem}_non_ocr_annotated.pdf"

    full_json.write_text(doc.model_dump_json(indent=2), encoding="utf-8")
    write_crops_json(doc, OUTPUT_DIR, crops_json)
    if write_annotated:
        build_non_ocr_annotated_pdf(pdf_path, doc, str(ann_pdf))
    return full_json, crops_json, ann_pdf


def _save_structured_outputs(
    payload: ParsedDocumentPayload,
    pdf_path: str,
    stem: str,
    start_page: int,
    end_page: int,
) -> tuple[Path, Path]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUTPUT_DIR / f"{stem}_structured.json"
    ann_path = OUTPUT_DIR / f"{stem}_structured_annotated.pdf"
    data = json.loads(payload.model_dump_json(exclude_none=True))
    json_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    build_structured_annotated_pdf(
        pdf_path, payload, str(ann_path), start_page=start_page, end_page=end_page
    )
    return json_path, ann_path


def _run_structured_layout(
    pdf_path: str,
    start_page: int,
    end_page: int,
    stem: str,
) -> ParsedDocumentPayload:
    payload = extract_structured_document(
        pdf_path,
        start_page=start_page,
        end_page=end_page,
    )
    _save_structured_outputs(payload, pdf_path, stem, start_page, end_page)
    return payload


def _run_detection(
    pdf_path: str,
    start_page: int,
    end_page: int,
    stem: str,
) -> NonOcrDocument:
    doc = detect_non_ocr_document(
        pdf_path,
        start_page=start_page,
        end_page=end_page,
        export_crops=True,
        output_dir=str(OUTPUT_DIR),
    )
    _save_outputs(doc, pdf_path, stem)
    return doc


def _extract_one_region(
    doc: NonOcrDocument,
    region_id: str,
    engine: str,
) -> NonOcrDocument:
    """Run selected engine on a single region."""
    sub = NonOcrDocument(
        document_id=doc.document_id,
        source_pdf=doc.source_pdf,
        pages_processed=doc.pages_processed,
        total_pages_in_pdf=doc.total_pages_in_pdf,
        regions=[r for r in doc.regions if r.region_id == region_id],
        page_summaries=doc.page_summaries,
        gemini_recommendation=doc.gemini_recommendation,
    )
    updated = extract_document_regions(
        sub, OUTPUT_DIR, engine=engine, limit=1, skip_existing=False
    )
    if not updated.regions:
        return doc
    new_r = updated.regions[0]
    regions = [
        new_r if r.region_id == region_id else r for r in doc.regions
    ]
    return doc.model_copy(
        update={
            "regions": regions,
            "transcription_model": updated.transcription_model,
            "transcribed_at": updated.transcribed_at,
        }
    )


st.set_page_config(
    page_title="MedRecs Non-OCR Tester",
    page_icon="📋",
    layout="wide",
)

st.title("MedRecs — PDF layout tester")
st.caption(
    "**Structured layout:** non-OCR regions only (charts, tables-as-image, eye-tracking text, "
    "headers on scan pages) — not native PDF text. **Legacy:** coarse crops + Mistral/Gemini."
)

if "doc" not in st.session_state:
    st.session_state.doc = None
if "structured" not in st.session_state:
    st.session_state.structured = None
if "pdf_path" not in st.session_state:
    st.session_state.pdf_path = None
if "stem" not in st.session_state:
    st.session_state.stem = "document"
if "layout_mode" not in st.session_state:
    st.session_state.layout_mode = "structured"

# --- Sidebar ---
with st.sidebar:
    st.header("Input")
    use_default = DEFAULT_PDF.is_file() and st.checkbox(
        f"Use `{DEFAULT_PDF.name}`",
        value=DEFAULT_PDF.is_file(),
    )
    uploaded = None if use_default else st.file_uploader("Upload PDF", type=["pdf"])

    page_count = 1
    if use_default and DEFAULT_PDF.is_file():
        with fitz.open(str(DEFAULT_PDF)) as d:
            page_count = d.page_count
        st.caption(f"{page_count} pages in default PDF")
    elif uploaded:
        st.caption(f"Uploaded: {uploaded.name}")

    start_page = st.number_input("Start page", min_value=1, value=1, step=1)
    end_page = st.number_input("End page", min_value=1, value=min(30, page_count), step=1)

    st.divider()
    layout_mode = st.radio(
        "Pipeline",
        ["structured", "legacy"],
        format_func=lambda x: (
            "Non-OCR layout only (like page_13_bboxes)"
            if x == "structured"
            else "Legacy non-OCR crops + LLM"
        ),
        index=0 if st.session_state.layout_mode == "structured" else 1,
    )
    st.session_state.layout_mode = layout_mode

    st.divider()
    st.header("LLM keys (.env)")
    m_ok, m_model, m_extra = _mistral_configured()
    g_ok, g_model, g_extra = _gemini_configured()
    if m_ok:
        st.success(f"Mistral: `{m_model}`")
        st.caption(m_extra)
    else:
        st.caption(f"Mistral: {m_extra}")
    if g_ok:
        st.success(f"Gemini: `{g_model}`")
    else:
        st.caption(f"Gemini: {g_extra}")

    engines = ["mistral", "gemini", "tesseract"]
    default_engine = get_extraction_engine()
    engine = st.radio(
        "Text extraction engine",
        engines,
        index=engines.index(default_engine) if default_engine in engines else 0,
        help="Mistral Pixtral = structured tables/text (recommended).",
    )
    st.session_state.extraction_engine = engine
    transcribe_after = st.checkbox(
        "Extract text from crops after detection",
        value=True,
    )
    st.session_state.transcribe_after_detect = transcribe_after

    run_label = (
        "Run layout extraction"
        if layout_mode == "structured"
        else "Run detection"
    )
    if st.button(run_label, type="primary", width="stretch"):
        st.session_state.run_detect = True

    if layout_mode == "legacy" and st.session_state.doc:
        if st.button(
            f"Extract text ({engine})",
            type="primary",
            use_container_width=True,
        ):
            st.session_state.run_transcribe_all = True
        force = st.checkbox("Force re-extract successes", value=False)
        st.session_state.transcribe_force = force
    if engine == "mistral" and not m_ok:
        st.warning("Set MISTRAL_API_KEY in .env")
    if engine == "gemini" and not g_ok:
        st.warning("Set GEMINI_API_KEY in .env")
    if engine == "tesseract":
        try:
            configure_tesseract()
            st.caption("Tesseract: installed (unstructured)")
        except RuntimeError as exc:
            st.error(str(exc))

# --- Run detection ---
if st.session_state.get("run_detect"):
    st.session_state.run_detect = False
    pdf_path: str | None = None
    stem = "document"
    cleanup: Path | None = None

    try:
        if use_default and DEFAULT_PDF.is_file():
            pdf_path = str(DEFAULT_PDF)
            stem = DEFAULT_PDF.stem[:40].replace(" ", "_")
        elif uploaded:
            suffix = Path(uploaded.name).suffix or ".pdf"
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            tmp.write(uploaded.getvalue())
            tmp.close()
            cleanup = Path(tmp.name)
            if len(uploaded.getvalue()) > MAX_UPLOAD_MB * 1024 * 1024:
                st.error(f"PDF must be under {MAX_UPLOAD_MB} MB")
                st.stop()
            pdf_path = tmp.name
            stem = Path(uploaded.name).stem[:40].replace(" ", "_")
        else:
            st.error("Provide a PDF (upload or enable default file).")
            st.stop()

        mode = st.session_state.get("layout_mode", "structured")
        if mode == "structured":
            with st.spinner(
                f"Extracting layout (pages {start_page}–{end_page})…"
            ):
                payload = _run_structured_layout(
                    pdf_path, int(start_page), int(end_page), stem
                )
            st.session_state.structured = payload
            st.session_state.doc = None
            st.session_state.pdf_path = pdf_path
            st.session_state.stem = stem
            by_type = Counter(e.element_type for e in payload.elements)
            st.success(
                f"{len(payload.elements)} non-OCR elements · {dict(by_type)}"
            )
            st.stop()
        with st.spinner(f"Detecting non-OCR regions (pages {start_page}–{end_page})…"):
            doc = _run_detection(pdf_path, int(start_page), int(end_page), stem)
        st.session_state.doc = doc
        st.session_state.structured = None
        st.session_state.pdf_path = pdf_path
        st.session_state.stem = stem
        st.success(f"Found {len(doc.regions)} region(s). Crops saved under `output/crops/`.")
        if st.session_state.get("transcribe_after_detect") and len(doc.regions) > 0:
            eng = st.session_state.get("extraction_engine", "mistral")
            if eng == "mistral" and not m_ok:
                st.warning("Set MISTRAL_API_KEY in .env or pick another engine.")
            elif eng == "gemini" and not g_ok:
                st.warning("Set GEMINI_API_KEY in .env or pick Mistral.")
            else:
                st.session_state.run_transcribe_all = True
        elif len(doc.regions) > 0:
            st.info("Crops ready. Click **Extract text** in the sidebar.")
    finally:
        if cleanup and cleanup.is_file() and not (use_default and DEFAULT_PDF.is_file()):
            pass  # keep temp file for session if uploaded

# --- Extract text from all crops ---
if st.session_state.get("run_transcribe_all") and st.session_state.doc:
    st.session_state.run_transcribe_all = False
    doc = st.session_state.doc
    force = st.session_state.get("transcribe_force", False)
    engine = st.session_state.get("extraction_engine", "mistral")
    progress = st.progress(0, text=f"Starting {engine}…")
    try:
        progress.progress(0.2, text=f"Extracting with {engine} (see terminal for details)…")
        doc = extract_document_regions(
            doc,
            OUTPUT_DIR,
            engine=engine,
            skip_existing=not force,
        )
        st.session_state.doc = doc
        if st.session_state.pdf_path:
            _save_outputs(doc, st.session_state.pdf_path, st.session_state.stem)
        progress.progress(1.0, text="Done")
        s, f, p, n = _text_stats(doc)
        st.success(f"Extraction done ({engine}): {s}/{n} success, {f} failed, {p} pending.")
    except (ValueError, RuntimeError) as exc:
        st.error(str(exc))

# --- Load existing JSON ---
st.sidebar.divider()
existing = (
    sorted(OUTPUT_DIR.glob("*_structured.json"))
    + sorted(OUTPUT_DIR.glob("*_non_ocr.json"))
    + sorted(OUTPUT_DIR.glob("*_crops.json"))
)
if existing:
    pick = st.sidebar.selectbox(
        "Load saved JSON",
        ["—"] + [p.name for p in existing],
    )
    if pick != "—" and st.sidebar.button("Load"):
        path = OUTPUT_DIR / pick
        if pick.endswith("_structured.json"):
            st.session_state.structured = ParsedDocumentPayload.model_validate_json(
                path.read_text(encoding="utf-8")
            )
            st.session_state.doc = None
            st.session_state.stem = path.name.replace("_structured.json", "")
            st.rerun()
        elif pick.endswith("_crops.json"):
            raw = json.loads(path.read_text(encoding="utf-8"))
            st.session_state.doc = NonOcrDocument.model_validate(
                {
                    "document_id": raw.get("document_id", "loaded"),
                    "source_pdf": raw.get("source_pdf", ""),
                    "pages_processed": raw.get("pages_processed", []),
                    "total_pages_in_pdf": max(raw.get("pages_processed") or [1]),
                    "regions": raw["regions"],
                    "page_summaries": [],
                    "gemini_recommendation": "",
                    "transcription_model": raw.get("transcription_model"),
                    "transcribed_at": raw.get("transcribed_at"),
                }
            )
        else:
            st.session_state.doc = NonOcrDocument.model_validate_json(
                path.read_text(encoding="utf-8")
            )
            st.session_state.structured = None
        st.session_state.stem = path.name.split("_non_ocr")[0].split("_crops")[0]
        st.rerun()

structured: ParsedDocumentPayload | None = st.session_state.structured
doc: NonOcrDocument | None = st.session_state.doc

if structured is not None:
    by_type = Counter(e.element_type for e in structured.elements)
    non_ocr = sum(1 for e in structured.elements if e.is_non_ocr)
    st.success(
        f"**{len(structured.elements)}** non-OCR elements · {dict(by_type)}"
    )
    tab_el, tab_json, tab_pdf = st.tabs(["Elements", "JSON export", "Annotated PDF"])
    with tab_el:
        filter_page = st.selectbox(
            "Page",
            ["All"] + sorted({e.page_number for e in structured.elements}),
            key="struct_page",
        )
        filter_type = st.selectbox(
            "Type",
            ["All", "IMAGE", "HEADER", "TEXT", "TABLE", "FOOTER"],
            key="struct_type",
        )
        elements: list[ExtractedElement] = structured.elements
        if filter_page != "All":
            elements = [e for e in elements if e.page_number == filter_page]
        if filter_type != "All":
            elements = [e for e in elements if e.element_type == filter_type]
        for el in elements[:80]:
            with st.expander(
                f"p{el.page_number} · {el.element_type} · {el.content[:60]}…"
                if len(el.content) > 60
                else f"p{el.page_number} · {el.element_type} · {el.content}",
                expanded=el.element_type == "IMAGE",
            ):
                st.json(
                    {
                        "element_type": el.element_type,
                        "page_number": el.page_number,
                        "content": el.content,
                        "bounding_boxes": el.bounding_boxes,
                        "is_non_ocr": el.is_non_ocr,
                    }
                )
        if len(elements) > 80:
            st.caption(f"Showing first 80 of {len(elements)} elements.")
    with tab_json:
        payload_str = json.dumps(
            json.loads(structured.model_dump_json(exclude_none=True)),
            indent=2,
            ensure_ascii=False,
        )
        st.download_button(
            "Download structured JSON",
            payload_str,
            file_name=f"{st.session_state.stem}_structured.json",
            mime="application/json",
        )
        st.json(json.loads(payload_str))
    with tab_pdf:
        ann = OUTPUT_DIR / f"{st.session_state.stem}_structured_annotated.pdf"
        if ann.is_file():
            st.download_button(
                "Download annotated PDF",
                ann.read_bytes(),
                file_name=ann.name,
                mime="application/pdf",
            )
            try:
                import base64

                b64 = base64.standard_b64encode(ann.read_bytes()).decode()
                st.markdown(
                    f'<iframe src="data:application/pdf;base64,{b64}" '
                    f'width="100%" height="800"></iframe>',
                    unsafe_allow_html=True,
                )
            except Exception:
                st.info(f"File: `{ann}`")
        else:
            st.warning("Re-run layout extraction to build the annotated PDF.")
    st.stop()

if doc is None:
    st.info(
        "Sidebar → choose **Structured layout**, set page range, click **Run layout extraction**. "
        "Or **Load saved JSON** from `output/` (e.g. `Input-Example_p1-30_structured.json`)."
    )
    st.stop()

success_n, failed_n, pending_n, total_n = _text_stats(doc)
if pending_n > 0 and success_n == 0:
    st.warning(
        f"**No text extracted yet** ({pending_n} region(s) still `pending`). "
        "Use **Mistral** in the sidebar (structured LLM), or run:\n\n"
        "`python scripts/extract_crops_mistral.py --force`"
    )
elif pending_n > 0 or failed_n > 0:
    st.info(
        f"Text status: **{success_n}** success, **{failed_n}** failed, "
        f"**{pending_n}** pending (of {total_n}). "
        "Use **Extract text (Gemini)** to finish."
    )
else:
    st.success(f"Text extracted for all **{success_n}** region(s).")

# --- Main tabs ---
tab_regions, tab_json, tab_pdf = st.tabs(["Crops & regions", "JSON export", "Annotated PDF"])

with tab_regions:
    st.subheader(f"{len(doc.regions)} non-OCR region(s)")
    filter_page = st.selectbox(
        "Filter by page",
        ["All"] + sorted({r.page_number for r in doc.regions}),
    )
    regions = doc.regions
    if filter_page != "All":
        regions = [r for r in regions if r.page_number == filter_page]

    for r in regions:
        with st.expander(
            f"{r.region_id} · page {r.page_number} · {r.region_type} · {r.extraction_status}",
            expanded=False,
        ):
            c1, c2 = st.columns([1, 1])
            with c1:
                if r.crop_image_path:
                    crop = OUTPUT_DIR / r.crop_image_path
                    if crop.is_file():
                        st.image(str(crop), caption=r.region_id, width="stretch")
                    else:
                        st.warning(f"Missing crop: {crop}")
                st.json(
                    {
                        "bounding_box": r.bounding_box,
                        "bounding_box_px": r.bounding_box_px,
                        "area_fraction": r.area_fraction,
                        "reason": r.reason,
                    }
                )
            with c2:
                if r.structured_content:
                    st.markdown("**Structured JSON (Mistral/LLM)**")
                    st.json(r.structured_content)
                if r.extracted_text:
                    st.markdown("**Markdown summary**")
                    st.text_area(
                        "extracted_text",
                        r.extracted_text,
                        height=180,
                        label_visibility="collapsed",
                        key=f"text_{r.region_id}",
                    )
                elif r.extraction_error:
                    st.error(r.extraction_error)
                else:
                    st.caption("No extraction yet — use sidebar **Extract text**.")
                eng = st.session_state.get("extraction_engine", "mistral")
                if st.button(f"Extract {r.region_id}", key=f"btn_{r.region_id}"):
                    with st.spinner(f"Calling {eng}…"):
                        doc = _extract_one_region(doc, r.region_id, eng)
                        st.session_state.doc = doc
                        if st.session_state.pdf_path:
                            _save_outputs(
                                doc,
                                st.session_state.pdf_path,
                                st.session_state.stem,
                            )
                        st.rerun()

with tab_json:
    crops_payload = regions_to_crops_json(doc, OUTPUT_DIR)
    st.markdown(
        "**Crops JSON** — `structured_content` (tables, key_values) + `extracted_text` (markdown)"
    )
    st.download_button(
        "Download crops JSON",
        json.dumps(crops_payload, indent=2, ensure_ascii=False),
        file_name=f"{st.session_state.stem}_crops.json",
        mime="application/json",
    )
    st.json(crops_payload)

    st.divider()
    st.markdown("**Full document JSON**")
    full_json_str = doc.model_dump_json(indent=2)
    st.download_button(
        "Download full JSON",
        full_json_str,
        file_name=f"{st.session_state.stem}_non_ocr.json",
        mime="application/json",
    )
    with st.expander("Preview full JSON"):
        st.code(full_json_str[:120000] + ("…" if len(full_json_str) > 120000 else ""))

with tab_pdf:
    ann = OUTPUT_DIR / f"{st.session_state.stem}_non_ocr_annotated.pdf"
    if ann.is_file():
        st.download_button(
            "Download annotated PDF",
            ann.read_bytes(),
            file_name=ann.name,
            mime="application/pdf",
        )
        try:
            import base64

            b64 = base64.standard_b64encode(ann.read_bytes()).decode()
            st.markdown(
                f'<iframe src="data:application/pdf;base64,{b64}" '
                f'width="100%" height="800" type="application/pdf"></iframe>',
                unsafe_allow_html=True,
            )
        except Exception:
            st.info(f"Annotated PDF path: `{ann}`")
    else:
        st.warning("Run detection to generate the annotated PDF.")
