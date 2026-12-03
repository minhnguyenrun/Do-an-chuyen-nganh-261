"""Single-page Typography Grid, OCR Line-Cluster Proposals, and Cell-Snapping utilities.

100% single-page (no book-context). Operates strictly on the current page's `pdf_cells` / OCR boxes.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
import torch


def build_typography_grid(
    text_bboxes: Sequence[Sequence[float]],
    texts: Sequence[str],
    img_size: Tuple[int, int] = (1025, 1025),
    grid_size: Tuple[int, int] = (128, 128),
) -> torch.Tensor:
    """Render an 8-channel single-page Typography & Geometric Grid `[8, Gh, Gw]`.

    Channels:
      0: cell occupancy mask (1 where any text cell lies)
      1: relative font height = clip(cell_h / median_h, 0, 4) / 4
      2: normalized char density = clip(len(text) / max(area_norm, 1e-4), 0, 1)
      3: aspect ratio = clip(cell_w / max(cell_h, 1.0), 0, 20) / 20
      4: normalized y-center (vertical page position: 0=top, 1=bottom)
      5: normalized left margin (x1 / W)
      6: centeredness = 1 - 2 * |cx/W - 0.5|
      7: vertical gap to nearest neighbor line (clipped to [0, 1])
    """
    gh, gw = grid_size
    grid = np.zeros((8, gh, gw), dtype=np.float32)
    if not text_bboxes:
        return torch.from_numpy(grid)

    img_h, img_w = float(img_size[0]), float(img_size[1])
    boxes = np.asarray(text_bboxes, dtype=np.float32)
    if boxes.ndim != 2 or boxes.shape[0] == 0:
        return torch.from_numpy(grid)

    widths = np.clip(boxes[:, 2] - boxes[:, 0], 1.0, img_w)
    heights = np.clip(boxes[:, 3] - boxes[:, 1], 1.0, img_h)
    median_h = float(np.median(heights)) if len(heights) > 0 else 12.0
    median_h = max(median_h, 1.0)

    y_centers = 0.5 * (boxes[:, 1] + boxes[:, 3])
    order = np.argsort(y_centers)
    gaps = np.full(len(boxes), median_h * 2.0, dtype=np.float32)
    if len(boxes) > 1:
        sorted_y = y_centers[order]
        diffs = np.diff(sorted_y)
        for k, idx in enumerate(order):
            above = diffs[k - 1] if k > 0 else median_h * 2.0
            below = diffs[k] if k < len(diffs) else median_h * 2.0
            gaps[idx] = min(above, below)

    sx = gw / img_w
    sy = gh / img_h

    for i in range(len(boxes)):
        x1, y1, x2, y2 = boxes[i]
        gx1 = int(np.clip(np.floor(x1 * sx), 0, gw - 1))
        gy1 = int(np.clip(np.floor(y1 * sy), 0, gh - 1))
        gx2 = int(np.clip(np.ceil(x2 * sx), gx1 + 1, gw))
        gy2 = int(np.clip(np.ceil(y2 * sy), gy1 + 1, gh))

        txt = texts[i] if i < len(texts) else ""
        w = float(widths[i])
        h = float(heights[i])
        cx = 0.5 * (x1 + x2) / img_w
        cy = 0.5 * (y1 + y2) / img_h

        rel_h = min(h / median_h, 4.0) / 4.0
        char_dens = min(len(txt) / max((w * h) / (median_h * median_h + 1e-6), 1.0), 4.0) / 4.0
        aspect = min(w / max(h, 1.0), 20.0) / 20.0
        left_margin = float(np.clip(x1 / img_w, 0.0, 1.0))
        centered = float(np.clip(1.0 - 2.0 * abs(cx - 0.5), 0.0, 1.0))
        vgap = float(np.clip(gaps[i] / (median_h * 4.0), 0.0, 1.0))

        grid[0, gy1:gy2, gx1:gx2] = 1.0
        grid[1, gy1:gy2, gx1:gx2] = np.maximum(grid[1, gy1:gy2, gx1:gx2], rel_h)
        grid[2, gy1:gy2, gx1:gx2] = np.maximum(grid[2, gy1:gy2, gx1:gx2], char_dens)
        grid[3, gy1:gy2, gx1:gx2] = np.maximum(grid[3, gy1:gy2, gx1:gx2], aspect)
        grid[4, gy1:gy2, gx1:gx2] = cy
        grid[5, gy1:gy2, gx1:gx2] = left_margin
        grid[6, gy1:gy2, gx1:gx2] = centered
        grid[7, gy1:gy2, gx1:gx2] = vgap

    return torch.from_numpy(grid)


def cluster_ocr_cells_to_proposals(
    text_bboxes: Sequence[Sequence[float]],
    img_size: Tuple[int, int] = (1025, 1025),
    max_proposals: int = 64,
    v_gap_factor: float = 1.35,
    h_overlap_min: float = 0.2,
) -> torch.Tensor:
    """Cluster single-page OCR/PDF cells into normalized `(cx, cy, w, h)` candidate proposals.

    Returns tensor of shape `[K, 4]` in `[0, 1]` (K <= max_proposals).
    """
    if not text_bboxes:
        return torch.zeros((0, 4), dtype=torch.float32)

    img_h, img_w = float(img_size[0]), float(img_size[1])
    boxes = np.asarray(text_bboxes, dtype=np.float32)
    if boxes.ndim != 2 or boxes.shape[0] == 0:
        return torch.zeros((0, 4), dtype=torch.float32)

    heights = np.clip(boxes[:, 3] - boxes[:, 1], 1.0, img_h)
    med_h = max(float(np.median(heights)), 4.0)

    # Sort top-to-bottom, left-to-right
    order = np.lexsort((boxes[:, 0], boxes[:, 1]))
    clusters: List[List[float]] = []

    for idx in order:
        x1, y1, x2, y2 = [float(v) for v in boxes[idx]]
        merged = False
        for c in reversed(clusters[-16:]):
            v_gap = y1 - c[3]
            if v_gap > med_h * v_gap_factor or y2 < c[1] - med_h * 0.5:
                continue
            inter_x = max(0.0, min(x2, c[2]) - max(x1, c[0]))
            min_w = max(min(x2 - x1, c[2] - c[0]), 1.0)
            if inter_x / min_w >= h_overlap_min:
                c[0] = min(c[0], x1)
                c[1] = min(c[1], y1)
                c[2] = max(c[2], x2)
                c[3] = max(c[3], y2)
                merged = True
                break
        if not merged:
            clusters.append([x1, y1, x2, y2])

    # Include individual extreme top/bottom/small cells (Page-header, Page-footer, Footnote, Title)
    proposals = list(clusters)
    if len(proposals) < max_proposals:
        for idx in order:
            if len(proposals) >= max_proposals:
                break
            b = [float(v) for v in boxes[idx]]
            cy = 0.5 * (b[1] + b[3]) / img_h
            h = b[3] - b[1]
            if cy < 0.12 or cy > 0.88 or h > med_h * 1.4 or h < med_h * 0.78:
                proposals.append(b)

    proposals = proposals[:max_proposals]
    arr = np.asarray(proposals, dtype=np.float32)
    cx = np.clip(0.5 * (arr[:, 0] + arr[:, 2]) / img_w, 1e-4, 1.0 - 1e-4)
    cy = np.clip(0.5 * (arr[:, 1] + arr[:, 3]) / img_h, 1e-4, 1.0 - 1e-4)
    w = np.clip((arr[:, 2] - arr[:, 0]) / img_w, 1e-3, 1.0)
    h = np.clip((arr[:, 3] - arr[:, 1]) / img_h, 1e-3, 1.0)
    return torch.from_numpy(np.stack([cx, cy, w, h], axis=-1))


def snap_box_to_cells(
    pred_box_xyxy: np.ndarray,
    text_bboxes_xyxy: np.ndarray,
    contain_thresh: float = 0.55,
    max_shift_ratio: float = 0.15,
) -> np.ndarray:
    """Softly snap a predicted text-bearing bbox to the enclosing hull of contained OCR cells."""
    if text_bboxes_xyxy.shape[0] == 0:
        return pred_box_xyxy

    px1, py1, px2, py2 = pred_box_xyxy
    pw = max(px2 - px1, 1.0)
    ph = max(py2 - py1, 1.0)

    ix1 = np.maximum(text_bboxes_xyxy[:, 0], px1)
    iy1 = np.maximum(text_bboxes_xyxy[:, 1], py1)
    ix2 = np.minimum(text_bboxes_xyxy[:, 2], px2)
    iy2 = np.minimum(text_bboxes_xyxy[:, 3], py2)
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    cell_area = np.maximum(
        (text_bboxes_xyxy[:, 2] - text_bboxes_xyxy[:, 0])
        * (text_bboxes_xyxy[:, 3] - text_bboxes_xyxy[:, 1]),
        1.0,
    )
    inside = (inter / cell_area) >= contain_thresh
    if not np.any(inside):
        return pred_box_xyxy

    hull_x1 = float(text_bboxes_xyxy[inside, 0].min())
    hull_y1 = float(text_bboxes_xyxy[inside, 1].min())
    hull_x2 = float(text_bboxes_xyxy[inside, 2].max())
    hull_y2 = float(text_bboxes_xyxy[inside, 3].max())

    if (
        abs(hull_x1 - px1) <= pw * max_shift_ratio
        and abs(hull_x2 - px2) <= pw * max_shift_ratio
        and abs(hull_y1 - py1) <= ph * max_shift_ratio
        and abs(hull_y2 - py2) <= ph * max_shift_ratio
    ):
        return np.array([hull_x1, hull_y1, hull_x2, hull_y2], dtype=np.float32)
    return pred_box_xyxy
