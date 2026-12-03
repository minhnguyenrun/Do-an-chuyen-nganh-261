"""Stage 03.1 & Stage 04: DINO + M2Doc Anchor Runner (3-5 pages/book)."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from tqdm.auto import tqdm

from methods.method12.common import ROOT_DIR, book_of, select_anchor_pages

DINO_DIR = ROOT_DIR / "methods" / "dino_m2doc"
if str(DINO_DIR / "src") not in sys.path:
    sys.path.insert(0, str(DINO_DIR / "src"))


def load_dino_m2doc_from_cached_json(
    coco: dict,
    anchors_by_book: Dict[str, List[int]],
    pred_dir: Path,
    score_thresh: float = 0.35,
) -> Dict[str, List[Tuple[List[List[float]], List[int], List[float]]]]:
    """Load DINO+M2Doc anchor predictions from existing JSON files (e.g., doclaynet_test)."""
    img_by_id = {im["id"]: im for im in coco["images"]}
    book_anchors: Dict[str, List[Tuple[List[List[float]], List[int], List[float]]]] = {}

    for bname, page_ids in anchors_by_book.items():
        pages_data = []
        for pid in page_ids:
            im = img_by_id.get(pid)
            if im is None:
                continue
            h = float(im.get("height", 1025))
            w = float(im.get("width", 1025))
            jf = pred_dir / f"{pid}.json"
            boxes, classes, scores = [], [], []
            if jf.exists():
                with open(jf, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                preds = raw.get("detections", []) if isinstance(raw, dict) else raw
                for p in preds:
                    sc = float(p.get("score", 0.0))
                    if sc < score_thresh:
                        continue
                    bx, by, bw, bh = p["bbox"]
                    if bw <= 0 or bh <= 0:
                        continue
                    cx = max(0.0, min(1.0, (bx + bw / 2.0) / w))
                    cy = max(0.0, min(1.0, (by + bh / 2.0) / h))
                    nw = max(1e-4, min(1.0, bw / w))
                    nh = max(1e-4, min(1.0, bh / h))
                    boxes.append([cx, cy, nw, nh])
                    classes.append(int(p["category_id"]) - 1)
                    scores.append(sc)
            pages_data.append((boxes, classes, scores))
        book_anchors[bname] = pages_data
    return book_anchors


def _load_dino_inference_module():
    """Import methods/dino_m2doc/src/run_inference.py by file path.

    A plain ``import run_inference`` is ambiguous: methods/m2doc/src (put on sys.path by
    setup_m2doc_environment) has its own run_inference.py / ocr_provider.py.
    """
    import importlib.util

    if "dino_m2doc_run_inference" in sys.modules:
        return sys.modules["dino_m2doc_run_inference"]
    spec = importlib.util.spec_from_file_location("dino_m2doc_run_inference", DINO_DIR / "src" / "run_inference.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["dino_m2doc_run_inference"] = mod
    spec.loader.exec_module(mod)
    return mod


class _CachedOCR:
    """OCRProvider-compatible adapter over a precomputed {image_id: (boxes_xyxy_orig_px, texts)} dict."""

    def __init__(self, ocr_cache, fallback=None):
        self.ocr_cache = ocr_cache
        self.fallback = fallback

    def get_ocr_for_image(self, image_path, image_id=None, target_size=(1025, 1025), orig_size=None):
        if image_id in self.ocr_cache and orig_size:
            boxes, texts = self.ocr_cache[image_id]
            sx, sy = target_size[0] / max(orig_size[0], 1), target_size[1] / max(orig_size[1], 1)
            return [[b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy] for b in boxes], list(texts)
        if self.fallback is not None:
            return self.fallback.get_ocr_for_image(image_path, image_id=image_id, target_size=target_size, orig_size=orig_size)
        return [], []


def run_dino_m2doc_on_anchors(
    coco: dict,
    anchors_by_book: Dict[str, List[int]],
    dataset_name: str,
    img_raw_dir: Path,
    img_640_dir: Path,
    device: str = "cuda",
    score_thresh: float = 0.35,
    ocr_cache: Optional[Dict[int, Tuple[List[List[float]], List[str]]]] = None,
    save_cache_path: Optional[Path] = None,
    pred_dir: Optional[Path] = None,
) -> Tuple[Dict[str, List[Tuple[List[List[float]], List[int], List[float]]]], List[dict]]:
    """Run DINO + M2Doc live on selected anchor pages (3-5 pages/book).

    Uses the standalone DINO+M2Doc pipeline (methods/dino_m2doc/src/run_inference.py):
    1025x1025 input, PDF-cell text from the DocLayNet parquet (OCRProvider) or ``ocr_cache``.
    Per-page predictions are written to ``pred_dir`` (default
    outputs/predictions/dino_m2doc/<dataset>_anchors/<image_id>.json) so an interrupted run resumes.

    Returns:
      - book_anchors: normalized [cx, cy, w, h] anchors, 0-based class idx, scores per page, per book
      - raw_coco_dets: COCO detections (original pixels) for those anchor pages
    """
    rinf = _load_dino_inference_module()

    pred_dir = Path(pred_dir) if pred_dir else ROOT_DIR / "outputs" / "predictions" / "dino_m2doc" / f"{dataset_name}_anchors"
    pred_dir.mkdir(parents=True, exist_ok=True)

    img_by_id = {im["id"]: im for im in coco["images"]}
    all_tasks = [(bname, pid) for bname, pids in anchors_by_book.items() for pid in pids if pid in img_by_id]
    todo = [pid for _, pid in all_tasks if not (pred_dir / f"{pid}.json").exists()]
    print(f"[DINO+M2Doc] {len(all_tasks):,} anchor pages, {len(all_tasks) - len(todo):,} already predicted in {pred_dir}")

    if todo:
        model = rinf.load_dino_m2doc_model(device=device)
        provider = rinf.OCRProvider(dataset=dataset_name)
        ocr = _CachedOCR(ocr_cache, fallback=provider) if ocr_cache is not None else provider
        failed = []
        for pid in tqdm(todo, desc=f"DINO+M2Doc Anchors ({dataset_name})"):
            im = img_by_id[pid]
            stem = Path(im["file_name"]).stem
            # raw PNG -> full-res viewer JPEG (prepare_stage03_train_data.py) -> 640px JPEG
            candidates = [Path(img_raw_dir) / im["file_name"], Path(img_raw_dir) / f"{stem}.jpg", Path(img_640_dir) / f"{stem}.jpg"]
            img_path = next((c for c in candidates if c.exists()), candidates[0])
            if not img_path.exists():
                failed.append(pid)
                continue
            # run_on_image keys OCR lookups on the file stem, which is the DocLayNet image_id
            pred = rinf.run_on_image(model, ocr, img_path, threshold=min(score_thresh, 0.3), device=device, use_ocr=True)
            pred["image_id"] = int(pid)
            with open(pred_dir / f"{pid}.json", "w", encoding="utf-8") as f:
                json.dump(pred, f, ensure_ascii=False)
        if failed:
            print(f"[DINO+M2Doc] WARNING: {len(failed)} anchor images not found, e.g. {failed[:5]}")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    per_book_pages: Dict[str, List[Tuple[List[List[float]], List[int], List[float]]]] = defaultdict(list)
    raw_coco_dets: List[dict] = []
    for bname, pid in all_tasks:
        jf = pred_dir / f"{pid}.json"
        if not jf.exists():
            continue
        im = img_by_id[pid]
        orig_w, orig_h = float(im.get("width", 1025)), float(im.get("height", 1025))
        with open(jf, "r", encoding="utf-8") as f:
            dets = json.load(f).get("detections", [])
        p_boxes, p_classes, p_scores = [], [], []
        for d in dets:
            sc = float(d["score"])
            bx, by, bw, bh = d["bbox"]
            if sc < score_thresh or bw <= 0 or bh <= 0:
                continue
            raw_coco_dets.append({"image_id": int(pid), "category_id": int(d["category_id"]),
                                  "bbox": [bx, by, bw, bh], "score": sc})
            p_boxes.append([
                max(0.0, min(1.0, (bx + bw / 2.0) / orig_w)),
                max(0.0, min(1.0, (by + bh / 2.0) / orig_h)),
                max(1e-4, min(1.0, bw / orig_w)),
                max(1e-4, min(1.0, bh / orig_h)),
            ])
            p_classes.append(int(d["category_id"]) - 1)
            p_scores.append(sc)
        per_book_pages[bname].append((p_boxes, p_classes, p_scores))

    book_anchors = dict(per_book_pages)
    if save_cache_path is not None:
        save_cache_path = Path(save_cache_path)
        save_cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"book_anchors": book_anchors, "raw_coco_dets": raw_coco_dets,
                    "anchors_by_book": anchors_by_book, "score_thresh": score_thresh}, save_cache_path)
        print(f"[DINO+M2Doc] Saved anchor cache to {save_cache_path}")

    return book_anchors, raw_coco_dets
