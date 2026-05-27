# medrecs-non-ocr

Detect and extract **non-OCR** regions from medical PDFs: charts, scan pages, image tables, and visual report layouts. Native/selectable PDF text is left for a partner pipeline.

Uses **Anthropic Claude** (vision) for sub-region layout (HEADER, TEXT, TABLE, IMAGE, FOOTER) with **full-page normalized coordinates** and transcribed content.

## Quick start

```bash
git clone https://github.com/jayswalsatyam51-cloud/medrecs-non-ocr.git
cd medrecs-non-ocr
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # add your ANTHROPIC_API_KEY
```

Place your PDF in the project root (e.g. `Input-Example.pdf`). PDFs are gitignored.

### Streamlit

```bash
streamlit run app.py
```

1. **Non-OCR layout only** → set page range → **Run layout extraction**
2. Download structured JSON and annotated PDF from the tabs

### CLI

```bash
python scripts/extract_structured_p1_30.py
```

Writes `output/{stem}_structured.json` and `output/{stem}_structured_annotated.pdf`.

## Environment (`.env`)

| Variable | Description |
|----------|-------------|
| `ANTHROPIC_API_KEY` | Required for layout + reading ([Console](https://console.anthropic.com/)) |
| `ANTHROPIC_MODEL` | Default `claude-sonnet-4-20250514` |
| `ANTHROPIC_REQUEST_DELAY_SEC` | Pause between pages (default `1.5`) |
| `EXTRACTION_ENGINE` | `anthropic` (default), `mistral`, `gemini`, or `tesseract` for legacy crops |

See `.env.example`.

## JSON output (per element)

```json
{
  "element_type": "TABLE",
  "page_number": 13,
  "content": "| READING RESULTS | METRICS |\n|---|---|\n...",
  "bounding_boxes": [[0.38, 0.53, 0.91, 0.61]],
  "is_non_ocr": true
}
```

Coordinates are **normalized to the full page** (0.0–1.0).

## Project layout

```
medrecs-non-ocr/
├── app.py                 # Streamlit UI
├── scripts/               # CLI entrypoints
├── src/
│   ├── layout/            # Anthropic layout + non-OCR segmentation
│   ├── non_ocr/           # Region detector + crop extraction
│   ├── export/            # Annotated PDF writers
│   └── models.py          # Pydantic schema
├── requirements.txt
└── output/                # generated (gitignored)
```

## Security

- **Never commit** `.env`, API keys, PDFs, crops, or `output/`.
- Treat all medical PDFs and JSON exports as **PHI**.
- Rotate keys if they were ever shared or committed by mistake.

## Optional: legacy crop pipeline

```bash
python scripts/detect_non_ocr_p1_30.py
python scripts/extract_crops_mistral.py   # or set EXTRACTION_ENGINE
```

## Requirements

- Python 3.11+
- [Tesseract](https://github.com/tesseract-ocr/tesseract) optional (fallback only)
- Anthropic API key for primary workflow
