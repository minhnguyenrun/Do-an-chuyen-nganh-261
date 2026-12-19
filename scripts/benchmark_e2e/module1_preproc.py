"""Module 1 -- conditional OpenCV pre-processing shared by every pipeline (report ch.4 sec. data quality).

Rules (report ch4 "chiến lược tiền xử lý OpenCV có điều kiện"):
  1. never deskew/denoise a clean digital page by default;
  2. check page orientation (0/90/180/270) before small-angle skew estimation;
  3. deskew only if the page is mostly text (ink ratio below the dark-page level, light background) and
     |theta| >= SKEW_MIN_DEG (projection profile, eq. skew);
     denoise (edge-preserving bilateral) only if the Immerkaer sigma (eq. noise) exceeds the clean-page level;
  4. keep each detector's own resize/normalisation (done later, not here).

Every page pays for the measurements; the corrections run only on the pages that trigger them.
`apply()` returns the corrected image plus the 2x3 affine that maps ORIGINAL -> corrected coordinates, so the
text-layer cells can be moved into the corrected frame and the predicted boxes moved back.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import cv2
import numpy as np

COARSE = np.arange(-5.0, 5.0001, 0.25)
LAPLACE = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)

SKEW_MIN_DEG = 0.5          # test: 99th pct |theta| = 0.40 deg, 0.87 % of pages >= 0.5 deg
TEXT_PAGE_MAX_INK = 0.35    # above this the page is a photo / dark page (skew estimator false alarms)
LIGHT_BG_MIN = 200.0        # median background grey level of a normal page
NOISE_SIGMA_MAX = 6.0       # test: 99th pct sigma = 6.01 -> only the noisiest ~1 % of pages
ORIENT_MIN_INK = 0.01
VERTICAL_TEXT_MIN = 0.6     # share of vertical multi-char text cells that marks a 90-deg turned page


def _profile_score(ink: np.ndarray, angle: float) -> float:
    h, w = ink.shape
    if angle == 0.0:
        rot = ink
    else:
        m = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, 1.0)
        rot = cv2.warpAffine(ink, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    prof = rot.sum(axis=1, dtype=np.float64)
    return float(np.sum(np.diff(prof) ** 2))


def estimate_skew(ink: np.ndarray) -> float:
    """Same estimator as eda/data_quality_stats.py (coarse 0.25 deg then fine 0.05 deg, ties -> closest to 0)."""
    def pick(angles):
        scores = [_profile_score(ink, a) for a in angles]
        return float(max(zip(scores, -np.abs(angles), angles))[2])

    best = pick(COARSE)
    return round(pick(np.round(np.arange(best - 0.25, best + 0.2501, 0.05), 2)), 2)


def noise_sigma(gray: np.ndarray) -> float:
    h, w = gray.shape
    conv = cv2.filter2D(gray.astype(np.float32), -1, LAPLACE, borderType=cv2.BORDER_REFLECT)
    return float(math.sqrt(math.pi / 2) * np.abs(conv[1:-1, 1:-1]).sum() / (6.0 * (w - 2) * (h - 2)))


def _upright_score(ink: np.ndarray) -> float:
    """Signed position of the ink centroid inside each text line, relative to the line centre
    (in line heights, averaged over lines). Ascenders/capitals vs descenders make it asymmetric, so its sign
    flips when the page is upside down; the upright sign is calibrated on VALID pages (UPRIGHT_SIGN)."""
    prof = ink.sum(axis=1).astype(np.float64)
    on = prof > 0.15 * (prof.max() + 1e-9)
    score, n = 0.0, 0
    y = 0
    H = len(prof)
    while y < H:
        if not on[y]:
            y += 1
            continue
        y0 = y
        while y < H and on[y]:
            y += 1
        y1 = y
        if y1 - y0 < 3:
            continue
        seg = prof[y0:y1]
        c = float((np.arange(y0, y1) * seg).sum() / (seg.sum() + 1e-9))
        score += (c - 0.5 * (y0 + y1 - 1)) / (y1 - y0)
        n += 1
    return score / max(n, 1)


@dataclass
class Module1Result:
    rotate90: int = 0                 # number of 90-deg clockwise turns applied (0..3)
    skew_deg: Optional[float] = None
    deskewed: bool = False
    denoised: bool = False
    ink_ratio: float = 0.0
    bg_median: float = 255.0
    sigma: float = 0.0
    vert_frac: float = 0.0
    affine: Optional[np.ndarray] = None   # 2x3 original -> corrected (None = identity)
    out_size: tuple = field(default_factory=tuple)  # (w, h) of the corrected image

    def as_dict(self) -> dict:
        return {"rotate90": self.rotate90, "skew_deg": self.skew_deg, "deskewed": self.deskewed,
                "denoised": self.denoised, "ink_ratio": round(self.ink_ratio, 4),
                "bg_median": round(self.bg_median, 1), "noise_sigma": round(self.sigma, 3),
                "vertical_text_frac": round(self.vert_frac, 3)}


def vertical_text_fraction(cells_xyxy: Optional[Sequence[Sequence[float]]], texts: Optional[Sequence[str]]) -> float:
    """Share of multi-character text cells that are taller than wide (text running vertically)."""
    if not cells_xyxy:
        return 0.0
    n = v = 0
    for b, t in zip(cells_xyxy, texts or [""] * len(cells_xyxy)):
        if len(str(t).strip()) < 3:
            continue
        w, h = b[2] - b[0], b[3] - b[1]
        n += 1
        v += int(h > 1.5 * w)
    return v / n if n >= 5 else 0.0


def analyse(img_bgr: np.ndarray, cells_xyxy=None, texts=None) -> Module1Result:
    """Measurements + decisions (no image modification).

    Orientation uses the page text layer when there is one (most multi-character cells vertical -> the page
    content is turned by 90 deg); the image projection profile is NOT used for this because charts, chemical
    structures and photos trigger it (checked on VALID). The turn direction is chosen with the line-ink
    asymmetry score. 180-deg pages cannot be told apart from the text-cell geometry and are left as is.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, binv = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    r = Module1Result()
    r.ink_ratio = float(binv.mean())
    small_gray = cv2.resize(gray, (512, 512), interpolation=cv2.INTER_AREA)
    small = cv2.resize(binv, (512, 512), interpolation=cv2.INTER_AREA)
    _, sbin = cv2.threshold(small_gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    bg = small_gray[sbin == 0]
    r.bg_median = float(np.median(bg)) if bg.size else 255.0
    r.sigma = noise_sigma(gray)
    text_page = (ORIENT_MIN_INK <= r.ink_ratio <= TEXT_PAGE_MAX_INK) and r.bg_median >= LIGHT_BG_MIN

    # 1) orientation (0 / 90 / 270) from the text layer
    r.vert_frac = vertical_text_fraction(cells_xyxy, texts)
    light_page = r.ink_ratio <= TEXT_PAGE_MAX_INK and r.bg_median >= LIGHT_BG_MIN
    if light_page and r.vert_frac >= VERTICAL_TEXT_MIN:
        cw = _upright_score(np.ascontiguousarray(np.rot90(small, k=-1)))
        ccw = _upright_score(np.ascontiguousarray(np.rot90(small, k=1)))
        r.rotate90 = 1 if cw >= ccw else 3
    # 2) small-angle skew on the (re-oriented) text page
    if text_page:
        oriented = np.ascontiguousarray(np.rot90(small, k=-r.rotate90)) if r.rotate90 else small
        r.skew_deg = estimate_skew(oriented)
        r.deskewed = abs(r.skew_deg) >= SKEW_MIN_DEG
    # 3) denoise only noisy text pages
    r.denoised = text_page and r.sigma >= NOISE_SIGMA_MAX
    return r


def apply(img_bgr: np.ndarray, r: Module1Result) -> np.ndarray:
    """Apply the decided corrections; fills r.affine (original -> corrected) and r.out_size."""
    h, w = img_bgr.shape[:2]
    A = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    out = img_bgr
    if r.rotate90:
        out = np.ascontiguousarray(np.rot90(out, k=-r.rotate90))
        A = _rot90_affine(w, h, r.rotate90)
    if r.deskewed:
        oh, ow = out.shape[:2]
        m = cv2.getRotationMatrix2D(((ow - 1) / 2, (oh - 1) / 2), r.skew_deg, 1.0)
        out = cv2.warpAffine(out, m, (ow, oh), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
        A = np.vstack([m, [0, 0, 1]]) @ A
    if r.denoised:
        out = cv2.bilateralFilter(out, 5, 40, 5)
    identity = np.allclose(A, np.eye(3))
    r.affine = None if identity else A[:2]
    r.out_size = (out.shape[1], out.shape[0])
    return out


def _rot90_affine(w: int, h: int, k: int) -> np.ndarray:
    A = np.eye(3)
    cw, ch = w, h
    for _ in range(k % 4):
        # clockwise: new_x = ch - y, new_y = x  (continuous coords, image of size cw x ch -> ch x cw)
        step = np.array([[0.0, -1.0, ch], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        A = step @ A
        cw, ch = ch, cw
    return A


def transform_boxes(boxes: Sequence[Sequence[float]], affine: Optional[np.ndarray]) -> List[List[float]]:
    """xyxy boxes through a 2x3 affine -> axis-aligned envelope of the 4 transformed corners."""
    if affine is None or len(boxes) == 0:
        return [list(map(float, b)) for b in boxes]
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    xs = b[:, [0, 2, 2, 0]]
    ys = b[:, [1, 1, 3, 3]]
    nx = affine[0, 0] * xs + affine[0, 1] * ys + affine[0, 2]
    ny = affine[1, 0] * xs + affine[1, 1] * ys + affine[1, 2]
    return np.stack([nx.min(1), ny.min(1), nx.max(1), ny.max(1)], axis=1).tolist()


def inverse(affine: Optional[np.ndarray]) -> Optional[np.ndarray]:
    return None if affine is None else cv2.invertAffineTransform(affine)
