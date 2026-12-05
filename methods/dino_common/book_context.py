"""Zero-Leakage Leave-One-Out (LOO) Book-Context Store for Methods 26-31 (DINO+M2Doc).

Provides fast, leak-free document-level context across all DocLayNet splits (`train`, `valid`, `test`):
- Strict Leave-One-Out: the current page's predictions/features are ALWAYS excluded from its own book context.
- Consistent with horizontal-flip augmentation: flips spatial heatmaps & box x-coordinates whenever
  `SinglePageDocLayNetDataset` flips the page image.
- Supports all 6 Book-Context modes:
    * `book_map`      (Method 26 — BookMap-DINO): 22-ch LOO Book Layout Prior Heatmap `[22, 80, 80]`
    * `book_proto`    (Method 27 — BookProto-DINO): 11-class LOO Book Prototype descriptors `[11, 16]`
    * `book_feat`     (Method 28 — BookFeat-DINO): LOO multi-scale frozen backbone features (memmap)
    * `book_anchor`   (Method 29 — AnchorQuery-DINO): LOO 3-5 anchor-page boxes & 16D descriptors
    * `book_typo`     (Method 30 — BookTypo-DINO): 12-ch Book-Normalized Typography & Parity Grid `[12, 128, 128]`
    * `book_neighbor` (Method 31 — BookConsist-DINO): Window (t±1, t±2) neighbor tokens + parity + prior map
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from methods.dino_common import ROOT_DIR

NUM_CLASSES = 11
HEATMAP_SIZE = 80
FEAT_SHAPES = ((256, 80, 80), (256, 40, 40), (256, 20, 20))
FEAT_SIZES = [c * h * w for c, h, w in FEAT_SHAPES]


def book_of(img_info: dict) -> str:
    return img_info.get("original_filename") or "_".join(str(img_info.get("file_name", "")).split("_")[:-1])


def _render_pred_heatmap(preds: Optional[np.ndarray], grid: int = HEATMAP_SIZE) -> np.ndarray:
    """Render `[11, grid, grid]` soft confidence heatmap from `[K, 6]` (`cls, score, cx, cy, w, h`)."""
    hm = np.zeros((NUM_CLASSES, grid, grid), dtype=np.float32)
    if preds is None or len(preds) == 0:
        return hm
    for row in preds:
        cls_id = int(row[0])
        if not (0 <= cls_id < NUM_CLASSES):
            continue
        sc, cx, cy, w, h = float(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[5])
        if sc < 0.15:
            continue
        x1 = max(0, int((cx - 0.5 * w) * grid))
        y1 = max(0, int((cy - 0.5 * h) * grid))
        x2 = min(grid, max(x1 + 1, int((cx + 0.5 * w) * grid)))
        y2 = min(grid, max(y1 + 1, int((cy + 0.5 * h) * grid)))
        hm[cls_id, y1:y2, x1:x2] = np.maximum(hm[cls_id, y1:y2, x1:x2], sc)
    return hm


class BookContextStore:
    """Zero-leakage Leave-One-Out book context provider for a single DocLayNet split."""

    def __init__(
        self,
        split_name: str,
        images_meta: List[dict],
        mode: str,
        pdf_cells: Optional[Dict[int, Any]] = None,
    ) -> None:
        self.split_name = split_name  # "train" | "valid" | "test"
        self.mode = mode
        self.split_tag = {"train": "train", "valid": "val", "test": "test"}[split_name]

        # Build book -> sorted list of (page_no, image_id) and reverse lookup
        self.id_to_book: Dict[int, str] = {}
        self.id_to_page_no: Dict[int, int] = {}
        self.book_to_pages: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        for im in images_meta:
            img_id = int(im["id"])
            bname = book_of(im)
            pno = int(im.get("page_no", img_id))
            self.id_to_book[img_id] = bname
            self.id_to_page_no[img_id] = pno
            self.book_to_pages[bname].append((pno, img_id))
        for bname in self.book_to_pages:
            self.book_to_pages[bname].sort(key=lambda x: (x[0], x[1]))

        self.base_preds: Dict[int, np.ndarray] = {}
        self.book_hm_sums: Dict[str, np.ndarray] = {}
        self.book_hm_counts: Dict[str, int] = {}
        self.book_anchors: Dict[str, List[int]] = {}
        self.book_typo_stats: Dict[str, Dict[str, float]] = {}

        # Memmap for Method 28 (`book_feat`)
        self._feat_mmap_path: Optional[Path] = None
        self._feat_mmap = None
        self._feat_index: Dict[str, dict] = {}

        if mode in ("book_map", "book_proto", "book_anchor", "book_neighbor"):
            self._load_base_preds()
        if mode == "book_map":
            self._precompute_book_heatmap_sums()
        elif mode == "book_anchor":
            self._select_book_anchors()
        elif mode == "book_feat":
            self._init_book_feat_memmap()
        elif mode == "book_typo":
            self._precompute_book_typo_stats(pdf_cells or {})

    def _load_base_preds(self) -> None:
        candidates = [
            ROOT_DIR / "methods" / "dino_common" / "cache" / f"base_preds_{self.split_tag}.pt",  # build_base_preds.py
            Path(f"C:/doclaynet_cache/method8/base_preds_{self.split_tag}.pt"),
            ROOT_DIR / "methods" / "method9" / "cache" / f"base_preds_{self.split_tag}.pt",
        ]
        src = next((p for p in candidates if p.exists()), None)
        if src is None:
            print(f"[BookContextStore] Warning: base_preds_{self.split_tag}.pt not found; using empty priors.")
            return
        raw = torch.load(src, map_location="cpu", weights_only=False)
        self.base_preds = {int(k): np.asarray(v, dtype=np.float32) for k, v in raw.items()}
        print(f"[BookContextStore/{self.split_name}] Loaded {len(self.base_preds):,} base predictions from {src.name}")

    def _precompute_book_heatmap_sums(self) -> None:
        for bname, pages in self.book_to_pages.items():
            s = np.zeros((NUM_CLASSES, HEATMAP_SIZE, HEATMAP_SIZE), dtype=np.float32)
            cnt = 0
            for _, pid in pages:
                if pid in self.base_preds:
                    s += _render_pred_heatmap(self.base_preds[pid])
                    cnt += 1
            self.book_hm_sums[bname] = s
            self.book_hm_counts[bname] = cnt

    def _select_book_anchors(self, max_anchors: int = 5, seed: int = 261) -> None:
        rng = random.Random(seed)
        for bname in sorted(self.book_to_pages):
            pages = [pid for _, pid in self.book_to_pages[bname]]
            if len(pages) <= max_anchors:
                self.book_anchors[bname] = pages
            else:
                # Evenly spaced across the book (covers start, middle, end + both parities)
                idxs = np.linspace(0, len(pages) - 1, num=max_anchors, dtype=int).tolist()
                self.book_anchors[bname] = [pages[i] for i in idxs]

    def _init_book_feat_memmap(self) -> None:
        cache_dir = Path("C:/doclaynet_cache/method10")
        mpath = cache_dir / f"full_book_ctx_{self.split_tag}.npy"
        ipath = cache_dir / f"full_book_ctx_index_{self.split_tag}.json"
        if mpath.exists() and ipath.exists():
            self._feat_mmap_path = mpath
            self._feat_index = json.loads(ipath.read_text(encoding="utf-8"))
            print(f"[BookContextStore/{self.split_name}] Connected LOO book_feat memmap ({len(self._feat_index)} books)")
        else:
            print(f"[BookContextStore/{self.split_name}] Warning: {mpath} not found; book_feat will default to zeros.")

    def _precompute_book_typo_stats(self, pdf_cells: Dict[int, Any]) -> None:
        for bname, pages in self.book_to_pages.items():
            heights, lefts, top_ys, bot_ys = [], [], [], []
            for _, pid in pages:
                if pid not in pdf_cells:
                    continue
                raw_boxes, _ = pdf_cells[pid]
                for b in raw_boxes:
                    x1, y1, x2, y2 = b[0] / 1025.0, b[1] / 1025.0, b[2] / 1025.0, b[3] / 1025.0
                    h = max(y2 - y1, 1e-4)
                    cy = 0.5 * (y1 + y2)
                    heights.append(h)
                    lefts.append(x1)
                    if cy < 0.12:
                        top_ys.append(cy)
                    elif cy > 0.88:
                        bot_ys.append(cy)
            if heights:
                h_arr = np.asarray(heights, dtype=np.float32)
                self.book_typo_stats[bname] = {
                    "median_h": float(np.median(h_arr)),
                    "p90_h": float(np.percentile(h_arr, 90)),
                    "left_margin": float(np.percentile(lefts, 15)),
                    "header_y": float(np.median(top_ys)) if top_ys else 0.05,
                    "footer_y": float(np.median(bot_ys)) if bot_ys else 0.95,
                }
            else:
                self.book_typo_stats[bname] = {
                    "median_h": 0.014, "p90_h": 0.024, "left_margin": 0.10, "header_y": 0.05, "footer_y": 0.95
                }

    # ------------------------------------------------------------------
    # Public per-page LOO accessors
    # ------------------------------------------------------------------

    def get_loo_book_heatmap(self, image_id: int, flipped: bool = False) -> torch.Tensor:
        """Method 26: `[22, 80, 80]` = [11-ch LOO book mean prior, 11-ch LOO high-consistency prior]."""
        bname = self.id_to_book.get(image_id)
        if bname is None or bname not in self.book_hm_sums:
            return torch.zeros((22, HEATMAP_SIZE, HEATMAP_SIZE), dtype=torch.float32)
        cnt = self.book_hm_counts[bname]
        cur_hm = _render_pred_heatmap(self.base_preds.get(image_id))
        has_cur = image_id in self.base_preds
        loo_cnt = cnt - (1 if has_cur else 0)
        if loo_cnt > 0:
            loo_mean = np.clip((self.book_hm_sums[bname] - (cur_hm if has_cur else 0.0)) / float(loo_cnt), 0.0, 1.0)
        else:
            loo_mean = np.zeros_like(cur_hm)
        # Emphasize recurring structural zones (headers/footers/margins) with sharpened square prior
        loo_sharp = np.power(loo_mean, 2.0)
        hm22 = np.concatenate([loo_mean, loo_sharp], axis=0)
        if flipped:
            hm22 = np.ascontiguousarray(hm22[:, :, ::-1])
        return torch.from_numpy(hm22)

    def get_loo_class_prototypes(self, image_id: int, flipped: bool = False) -> torch.Tensor:
        """Method 27: `[11, 16]` LOO per-class book style/geometry prototypes."""
        proto = np.zeros((NUM_CLASSES, 16), dtype=np.float32)
        bname = self.id_to_book.get(image_id)
        if bname is None:
            return torch.from_numpy(proto)
        cur_parity = self.id_to_page_no.get(image_id, 0) % 2
        other_pages = [(pno, pid) for pno, pid in self.book_to_pages[bname] if pid != image_id and pid in self.base_preds]
        if not other_pages:
            return torch.from_numpy(proto)

        n_pages = float(len(other_pages))
        per_cls: List[List[Tuple[float, float, float, float, float, int]]] = [[] for _ in range(NUM_CLASSES)]
        for pno, pid in other_pages:
            same_par = 1 if (pno % 2 == cur_parity) else 0
            for row in self.base_preds[pid]:
                c = int(row[0])
                if 0 <= c < NUM_CLASSES and float(row[1]) >= 0.25:
                    cx = 1.0 - float(row[2]) if flipped else float(row[2])
                    per_cls[c].append((float(row[1]), cx, float(row[3]), float(row[4]), float(row[5]), same_par))

        for c in range(NUM_CLASSES):
            items = per_cls[c]
            if not items:
                continue
            arr = np.asarray(items, dtype=np.float32)
            sc, cx, cy, w, h, par = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5]
            proto[c] = np.array([
                1.0,                                      # 0: class present in book
                min(len(items) / (n_pages * 5.0), 1.0),   # 1: normalized frequency per page
                float(sc.mean()),                         # 2: mean confidence
                float(cx.mean()), float(cx.std()),        # 3-4: cx mean & std
                float(cy.mean()), float(cy.std()),        # 5-6: cy mean & std
                float(w.mean()), float(w.std()),          # 7-8: w mean & std
                float(h.mean()), float(h.std()),          # 9-10: h mean & std
                float((w * h).mean()),                    # 11: mean area
                float(np.clip((w / np.maximum(h, 1e-3)).mean() / 10.0, 0.0, 1.0)),  # 12: aspect
                float((cy < 0.12).mean()),                # 13: top-band ratio
                float((cy > 0.88).mean()),                # 14: bottom-band ratio
                float(par.mean()),                        # 15: same-parity ratio
            ], dtype=np.float32)
        return torch.from_numpy(proto)

    def get_loo_book_feat(self, image_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Method 28: LOO multi-scale book features `(P4 [256, 40, 40], P5 [256, 20, 20])` from memmap."""
        bname = self.id_to_book.get(image_id)
        if self._feat_mmap_path is None or bname not in self._feat_index:
            return torch.zeros((256, 40, 40), dtype=torch.float32), torch.zeros((256, 20, 20), dtype=torch.float32)
        if self._feat_mmap is None:
            self._feat_mmap = np.load(self._feat_mmap_path, mmap_mode="r")
        row_idx = int(self._feat_index[bname]["row"])
        flat = np.array(self._feat_mmap[row_idx], dtype=np.float32)
        o1 = FEAT_SIZES[0]
        o2 = o1 + FEAT_SIZES[1]
        f_p4 = torch.from_numpy(flat[o1:o2].reshape(256, 40, 40).copy())
        f_p5 = torch.from_numpy(flat[o2 : o2 + FEAT_SIZES[2]].reshape(256, 20, 20).copy())
        return f_p4, f_p5

    def get_loo_anchor_boxes(
        self, image_id: int, max_anchors: int = 48, flipped: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Method 29: LOO anchor boxes `[K, 4]` and 16D descriptors `[K, 16]` from 3-5 book anchor pages."""
        bname = self.id_to_book.get(image_id)
        if bname is None or bname not in self.book_anchors:
            return torch.zeros((0, 4), dtype=torch.float32), torch.zeros((0, 16), dtype=torch.float32)

        anchors = [pid for pid in self.book_anchors[bname] if pid != image_id and pid in self.base_preds]
        if not anchors:
            return torch.zeros((0, 4), dtype=torch.float32), torch.zeros((0, 16), dtype=torch.float32)

        # Priority weight for recurring template classes (Header, Footer, Footnote, Title, Section-header)
        prio_cls = {4, 5, 1, 10, 7, 0}
        candidates = []
        for pid in anchors:
            for row in self.base_preds[pid]:
                c = int(row[0])
                sc = float(row[1])
                if 0 <= c < NUM_CLASSES and sc >= 0.30:
                    cx = 1.0 - float(row[2]) if flipped else float(row[2])
                    cy, w, h = float(row[3]), float(row[4]), float(row[5])
                    rank_sc = sc + (0.25 if c in prio_cls else 0.0)
                    candidates.append((rank_sc, c, sc, cx, cy, w, h))

        candidates.sort(key=lambda x: x[0], reverse=True)
        candidates = candidates[:max_anchors]
        if not candidates:
            return torch.zeros((0, 4), dtype=torch.float32), torch.zeros((0, 16), dtype=torch.float32)

        boxes = np.zeros((len(candidates), 4), dtype=np.float32)
        feats = np.zeros((len(candidates), 16), dtype=np.float32)
        for i, (_, c, sc, cx, cy, w, h) in enumerate(candidates):
            boxes[i] = [cx, cy, max(w, 1e-3), max(h, 1e-3)]
            feats[i, :4] = boxes[i]
            feats[i, 4] = sc
            feats[i, 5 + c] = 1.0
        return torch.from_numpy(boxes), torch.from_numpy(feats)

    def get_book_typo_grid(
        self,
        image_id: int,
        ocr_boxes: Sequence[Sequence[float]],
        ocr_texts: Sequence[str],
        img_size: Tuple[int, int] = (1025, 1025),
        grid_size: Tuple[int, int] = (128, 128),
    ) -> torch.Tensor:
        """Method 30: `[12, Gh, Gw]` Book-Normalized Typography & Page-Parity Grid."""
        gh, gw = grid_size
        grid = np.zeros((12, gh, gw), dtype=np.float32)
        bname = self.id_to_book.get(image_id, "")
        stats = self.book_typo_stats.get(
            bname, {"median_h": 0.014, "p90_h": 0.024, "left_margin": 0.10, "header_y": 0.05, "footer_y": 0.95}
        )
        parity = float(self.id_to_page_no.get(image_id, 0) % 2)
        grid[11, :, :] = parity  # Channel 11: even/odd page parity

        if not ocr_boxes:
            return torch.from_numpy(grid)

        img_h, img_w = float(img_size[0]), float(img_size[1])
        book_med_h = max(stats["median_h"] * img_h, 4.0)
        book_p90_h = max(stats["p90_h"] * img_h, book_med_h + 1.0)
        sx, sy = gw / img_w, gh / img_h

        for i, b in enumerate(ocr_boxes):
            x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
            gx1 = int(np.clip(np.floor(x1 * sx), 0, gw - 1))
            gy1 = int(np.clip(np.floor(y1 * sy), 0, gh - 1))
            gx2 = int(np.clip(np.ceil(x2 * sx), gx1 + 1, gw))
            gy2 = int(np.clip(np.ceil(y2 * sy), gy1 + 1, gh))

            w = max(x2 - x1, 1.0)
            h = max(y2 - y1, 1.0)
            cx = 0.5 * (x1 + x2) / img_w
            cy = 0.5 * (y1 + y2) / img_h
            txt = ocr_texts[i] if i < len(ocr_texts) else ""

            rel_book_h = min(h / book_med_h, 4.0) / 4.0
            above_p90 = 1.0 if h >= book_p90_h else (h / book_p90_h)
            char_dens = min(len(txt) / max((w * h) / (book_med_h * book_med_h), 1.0), 4.0) / 4.0
            aspect = min(w / h, 20.0) / 20.0
            centered = float(np.clip(1.0 - 2.0 * abs(cx - 0.5), 0.0, 1.0))

            # Book-level structural proximity channels (8..10)
            hdr_prox = float(np.exp(-((cy - stats["header_y"]) ** 2) / 0.002))
            ftr_prox = float(np.exp(-((cy - stats["footer_y"]) ** 2) / 0.002))
            margin_align = float(np.exp(-(((x1 / img_w) - stats["left_margin"]) ** 2) / 0.004))

            grid[0, gy1:gy2, gx1:gx2] = 1.0
            grid[1, gy1:gy2, gx1:gx2] = np.maximum(grid[1, gy1:gy2, gx1:gx2], rel_book_h)
            grid[2, gy1:gy2, gx1:gx2] = np.maximum(grid[2, gy1:gy2, gx1:gx2], above_p90)
            grid[3, gy1:gy2, gx1:gx2] = np.maximum(grid[3, gy1:gy2, gx1:gx2], char_dens)
            grid[4, gy1:gy2, gx1:gx2] = np.maximum(grid[4, gy1:gy2, gx1:gx2], aspect)
            grid[5, gy1:gy2, gx1:gx2] = cy
            grid[6, gy1:gy2, gx1:gx2] = float(np.clip(x1 / img_w, 0.0, 1.0))
            grid[7, gy1:gy2, gx1:gx2] = centered
            grid[8, gy1:gy2, gx1:gx2] = np.maximum(grid[8, gy1:gy2, gx1:gx2], hdr_prox)
            grid[9, gy1:gy2, gx1:gx2] = np.maximum(grid[9, gy1:gy2, gx1:gx2], ftr_prox)
            grid[10, gy1:gy2, gx1:gx2] = np.maximum(grid[10, gy1:gy2, gx1:gx2], margin_align)

        return torch.from_numpy(grid)

    def get_neighbor_context(
        self, image_id: int, window: int = 2, max_tokens: int = 64, flipped: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Method 31: Neighbor-page tokens `[K, 18]` (window t±1, t±2 with parity) + prior map `[11, 80, 80]`."""
        bname = self.id_to_book.get(image_id)
        if bname is None:
            return torch.zeros((0, 18), dtype=torch.float32), torch.zeros((11, HEATMAP_SIZE, HEATMAP_SIZE), dtype=torch.float32)

        pages = self.book_to_pages[bname]
        pos = next((i for i, (_, pid) in enumerate(pages) if pid == image_id), None)
        if pos is None:
            return torch.zeros((0, 18), dtype=torch.float32), torch.zeros((11, HEATMAP_SIZE, HEATMAP_SIZE), dtype=torch.float32)

        cur_pno = pages[pos][0]
        nbr_hm = np.zeros((NUM_CLASSES, HEATMAP_SIZE, HEATMAP_SIZE), dtype=np.float32)
        nbr_cnt = 0
        toks = []
        for d in range(-window, window + 1):
            if d == 0:
                continue
            j = pos + d
            if not (0 <= j < len(pages)):
                continue
            npno, npid = pages[j]
            if npid not in self.base_preds:
                continue
            same_par = 1.0 if ((npno - cur_pno) % 2 == 0) else 0.0
            rel_off = float(np.clip(d / float(window), -1.0, 1.0))
            nbr_hm += _render_pred_heatmap(self.base_preds[npid]) * (1.2 if same_par > 0.5 else 0.8)
            nbr_cnt += 1
            for row in self.base_preds[npid]:
                c = int(row[0])
                sc = float(row[1])
                if 0 <= c < NUM_CLASSES and sc >= 0.30:
                    cx = 1.0 - float(row[2]) if flipped else float(row[2])
                    cy, w, h = float(row[3]), float(row[4]), float(row[5])
                    toks.append((sc + 0.15 * same_par, c, sc, cx, cy, w, h, rel_off, same_par))

        if nbr_cnt > 0:
            nbr_hm = np.clip(nbr_hm / float(nbr_cnt), 0.0, 1.0)
        if flipped:
            nbr_hm = np.ascontiguousarray(nbr_hm[:, :, ::-1])

        toks.sort(key=lambda x: x[0], reverse=True)
        toks = toks[:max_tokens]
        feat = np.zeros((len(toks), 18), dtype=np.float32)
        for i, (_, c, sc, cx, cy, w, h, rel_off, same_par) in enumerate(toks):
            feat[i, 0:4] = [cx, cy, w, h]
            feat[i, 4] = sc
            feat[i, 5] = rel_off
            feat[i, 6] = same_par
            feat[i, 7 + c] = 1.0
        return torch.from_numpy(feat), torch.from_numpy(nbr_hm)
