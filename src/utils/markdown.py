"""Convert table row data to Markdown for LLM consumption."""

from __future__ import annotations

from typing import Any, List, Optional, Sequence


def _clean_cell(cell: Any) -> str:
    if cell is None:
        return ""
    text = str(cell).replace("\n", " ").strip()
    if text.lower() in {"", "null", "none", "n/a"}:
        return ""
    return text


def table_rows_to_markdown(rows: Sequence[Sequence[Any]]) -> str:
    """Convert a 2D table (list of rows) into a Markdown table string."""
    if not rows:
        return ""

    cleaned: List[List[str]] = []
    for row in rows:
        if not isinstance(row, (list, tuple)):
            continue
        cleaned.append([_clean_cell(c) for c in row])

    cleaned = [r for r in cleaned if any(c for c in r)]
    if not cleaned:
        return ""

    max_cols = max(len(r) for r in cleaned)
    normalized: List[List[str]] = []
    for row in cleaned:
        padded = row + [""] * (max_cols - len(row))
        normalized.append(padded[:max_cols])

    header = normalized[0]
    if not any(header):
        header = [f"Col {i + 1}" for i in range(max_cols)]
        body = normalized
    else:
        body = normalized[1:] if len(normalized) > 1 else []

    def escape(cell: str) -> str:
        return cell.replace("|", "\\|")

    lines = [
        "| " + " | ".join(escape(c) for c in header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in body:
        lines.append("| " + " | ".join(escape(c) for c in row) + " |")

    return "\n".join(lines)


def azure_cells_to_markdown(cells: List[dict]) -> str:
    """Build Markdown from Azure Document Intelligence table cell objects."""
    if not cells:
        return ""

    max_row = max(c.get("row_index", 0) for c in cells)
    max_col = max(c.get("column_index", 0) for c in cells)
    grid: List[List[str]] = [
        ["" for _ in range(max_col + 1)] for _ in range(max_row + 1)
    ]

    for cell in cells:
        r = cell.get("row_index", 0)
        c = cell.get("column_index", 0)
        content = cell.get("content", "") or ""
        row_span = cell.get("row_span", 1) or 1
        col_span = cell.get("column_span", 1) or 1
        grid[r][c] = content.strip()
        for dr in range(row_span):
            for dc in range(col_span):
                if dr == 0 and dc == 0:
                    continue
                rr, cc = r + dr, c + dc
                if rr <= max_row and cc <= max_col:
                    grid[rr][cc] = ""

    return table_rows_to_markdown(grid)
