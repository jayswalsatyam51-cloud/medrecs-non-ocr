"""Decide whether extracted grid data is a real table vs plain text layout."""

from __future__ import annotations

from typing import Any, List, Sequence


def _clean(cell: Any) -> str:
    if cell is None:
        return ""
    return str(cell).replace("\n", " ").strip()


def normalize_rows(rows: Sequence[Sequence[Any]]) -> List[List[str]]:
    out: List[List[str]] = []
    for row in rows:
        if not isinstance(row, (list, tuple)):
            continue
        cleaned = [_clean(c) for c in row]
        if any(cleaned):
            out.append(cleaned)
    return out


def is_real_table(rows: Sequence[Sequence[Any]]) -> bool:
    """
    True only for structured grids (vitals, labs, billing).
    Rejects single rows, single columns, prose, and layout false positives.
    """
    grid = normalize_rows(rows)
    if len(grid) < 2:
        return False

    max_cols = max(len(r) for r in grid)
    if max_cols < 2:
        return False

    # Pad rows for analysis
    padded = [r + [""] * (max_cols - len(r)) for r in grid]
    filled_cells = sum(1 for r in padded for c in r if c)
    if filled_cells < 4:
        return False

    # Reject one huge cell (paragraph stuffed in a "table")
    cell_lengths = [len(c) for r in padded for c in r if c]
    if cell_lengths and max(cell_lengths) > 280:
        return False

    # Need at least 2 rows with 2+ non-empty cells
    rows_with_2plus = sum(
        1 for r in padded if sum(1 for c in r if c) >= 2
    )
    if rows_with_2plus < 2:
        return False

    # Reject mostly single-column content masquerading as multi-col
    single_col_rows = sum(
        1 for r in padded if sum(1 for c in r if c) == 1
    )
    if single_col_rows > len(padded) * 0.7:
        return False

    # Average cell length — prose lines in 2-col layout are often long
    avg_len = sum(cell_lengths) / len(cell_lengths)
    if max_cols == 2 and avg_len > 90 and len(padded) < 4:
        return False

    return True


def rows_to_structured(rows: Sequence[Sequence[Any]]) -> dict:
    """Convert validated rows to headers + rows for clean JSON."""
    grid = normalize_rows(rows)
    if not grid:
        return {"headers": [], "rows": []}

    max_cols = max(len(r) for r in grid)
    padded = [r + [""] * (max_cols - len(r)) for r in grid]

    header = padded[0]
    if sum(1 for c in header if c) >= max_cols // 2 + 1:
        headers = header
        body = padded[1:]
    else:
        headers = [f"Column {i + 1}" for i in range(max_cols)]
        body = padded

    return {
        "headers": headers,
        "rows": body,
    }
