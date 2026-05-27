"""Bounding-box helpers (pixel ↔ normalized coordinates)."""

from __future__ import annotations

from typing import List


def normalize_box(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    page_width: float,
    page_height: float,
) -> List[float]:
    """Convert pixel coordinates to normalized [x_min, y_min, x_max, y_max]."""
    if page_width <= 0 or page_height <= 0:
        return [0.0, 0.0, 1.0, 1.0]

    return [
        max(0.0, min(1.0, x0 / page_width)),
        max(0.0, min(1.0, y0 / page_height)),
        max(0.0, min(1.0, x1 / page_width)),
        max(0.0, min(1.0, y1 / page_height)),
    ]


def union_boxes(boxes: List[List[float]]) -> List[float]:
    if not boxes:
        return [0.0, 0.0, 1.0, 1.0]
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes)
    y1 = max(b[3] for b in boxes)
    return [x0, y0, x1, y1]


def boxes_overlap(a: List[float], b: List[float], threshold: float = 0.3) -> bool:
    """Return True if intersection area / min(area) exceeds threshold."""
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return False

    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max((a[2] - a[0]) * (a[3] - a[1]), 1e-9)
    area_b = max((b[2] - b[0]) * (b[3] - b[1]), 1e-9)
    return inter / min(area_a, area_b) >= threshold


def point_in_box(y_norm: float, x_norm: float, box: List[float]) -> bool:
    return box[0] <= x_norm <= box[2] and box[1] <= y_norm <= box[3]


def text_block_inside_table_regions(
    text_box: List[float],
    table_boxes: List[List[float]],
    threshold: float = 0.5,
) -> bool:
    """Skip text blocks that mostly overlap an extracted table region."""
    for tb in table_boxes:
        if boxes_overlap(text_box, tb, threshold=threshold):
            return True
    return False
