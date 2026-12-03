"""Datasets, memmap OCR cache, and COCO + F1 evaluators for Method 13 (RT-DETRv2)."""

from __future__ import annotations

import gc
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from methods.method13.common import (
    HEATMAP_SIZE,
    NUM_DLN_CLASSES,
    book_of,
    coco_eval,
    compute_strict_loose_f1,
    load_image_640_tensor,
    resolve_cache_path,
    to_coco_dets,
    topk_detections,
)
from methods.method13.ocr_utils import build_book_anchor_heatmap, pack_anchor_memory, render_ocr_grid


def _extract_detr_target(anns: list[dict], image_id: int, w: float, h: float) -> dict[str, torch.Tensor]:
    boxes, classes = [], []
    for a in anns:
        bx, by, bw, bh = a["bbox"]
        if bw <= 0 or bh <= 0:
            continue
        cx = max(0.0, min(1.0, (bx + bw / 2.0) / w))
        cy = max(0.0, min(1.0, (by + bh / 2.0) / h))
        nw = max(1e-4, min(1.0, bw / w))
        nh = max(1e-4, min(1.0, bh / h))
        boxes.append([cx, cy, nw, nh])
        classes.append(int(a["category_id"]) - 1)
    return {
        "boxes": torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32),
        "class_labels": torch.tensor(classes, dtype=torch.long) if classes else torch.zeros((0,), dtype=torch.long),
        "image_id": torch.tensor([int(image_id)], dtype=torch.long),
        "orig_size": torch.tensor([int(h), int(w)], dtype=torch.long),
    }


class Method13RTDetrDataset(Dataset):
    """Single-page RT-DETRv2 dataset for Stage 01 fine-tuning & evaluation."""

    def __init__(
        self,
        coco: dict,
        img_640_dir: Path,
        img_raw_dir: Optional[Path] = None,
        max_samples: Optional[int] = None,
    ):
        self.img_640_dir = Path(img_640_dir)
        self.img_raw_dir = Path(img_raw_dir) if img_raw_dir is not None else None
        anns_by_img = defaultdict(list)
        for a in coco.get("annotations", []):
            anns_by_img[a["image_id"]].append(a)

        self.items = []
        for im in coco["images"]:
            self.items.append((im, anns_by_img.get(im["id"], [])))
            if max_samples is not None and len(self.items) >= max_samples:
                break

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        im, anns = self.items[idx]
        stem = Path(im["file_name"]).stem
        pix = load_image_640_tensor(
            self.img_640_dir / f"{stem}.jpg",
            (self.img_raw_dir / im["file_name"]) if self.img_raw_dir else None,
            augment=False,
        )
        h = float(im.get("height", 1025))
        w = float(im.get("width", 1025))
        target = _extract_detr_target(anns, im["id"], w, h)
        meta = (int(im["id"]), int(h), int(w))
        return pix, target, meta


def collate_fn_rtdetr(batch):
    pixs = torch.stack([b[0] for b in batch], dim=0)
    targets = [b[1] for b in batch]
    metas = [b[2] for b in batch]
    return pixs, targets, metas


def extract_gt_anchors_by_book(
    coco: dict,
    anchors_by_book: Dict[str, List[int]],
) -> Dict[str, List[Tuple[List[List[float]], List[int], List[float]]]]:
    """Extract Ground-Truth boxes from selected anchor pages (used in Stage 02)."""
    img_by_id = {im["id"]: im for im in coco["images"]}
    anns_by_img = defaultdict(list)
    for a in coco.get("annotations", []):
        anns_by_img[a["image_id"]].append(a)

    book_anchors: Dict[str, List[Tuple[List[List[float]], List[int], List[float]]]] = {}
    for bname, page_ids in anchors_by_book.items():
        pages_data = []
        for pid in page_ids:
            im = img_by_id.get(pid)
            if im is None:
                continue
            h = float(im.get("height", 1025))
            w = float(im.get("width", 1025))
            boxes, classes, scores = [], [], []
            for a in anns_by_img.get(pid, []):
                bx, by, bw, bh = a["bbox"]
                if bw <= 0 or bh <= 0:
                    continue
                boxes.append([
                    max(0.0, min(1.0, (bx + bw / 2.0) / w)),
                    max(0.0, min(1.0, (by + bh / 2.0) / h)),
                    max(1e-4, min(1.0, bw / w)),
                    max(1e-4, min(1.0, bh / h)),
                ])
                classes.append(int(a["category_id"]) - 1)
                scores.append(1.0)
            pages_data.append((boxes, classes, scores))
        book_anchors[bname] = pages_data
    return book_anchors


class OcrGridMemmapStore:
    """Memory-mapped OCR grid store (~0 MB RAM, safe for Windows DataLoader spawn workers)."""

    def __init__(self, npy_path: Path, id_to_row: Dict[int, int]):
        self.npy_path = Path(npy_path)
        self.id_to_row = id_to_row
        self._mmap = None

    def _get_mmap(self):
        if self._mmap is None:
            self._mmap = np.load(self.npy_path, mmap_mode="r")
        return self._mmap

    def get(self, image_id: int) -> Optional[np.ndarray]:
        row = self.id_to_row.get(int(image_id))
        if row is None:
            return None
        return np.array(self._get_mmap()[row], copy=True)

    def __len__(self) -> int:
        return len(self.id_to_row)


def precompute_ocr_grids(
    coco: dict,
    dataset_name: str,
    img_raw_dir: Path,
    img_640_dir: Path,
    cache_path: Path,
    max_samples: Optional[int] = None,
) -> OcrGridMemmapStore:
    """Precompute or reuse 8-ch M2Doc-style OCR grids [8, 80, 80] as float16 memmap."""
    npy_name = cache_path.with_suffix(".npy").name
    idx_name = cache_path.with_suffix(".idx.json").name

    npy_path = resolve_cache_path(npy_name)
    idx_path = resolve_cache_path(idx_name)

    if npy_path.exists() and idx_path.exists():
        with open(idx_path, "r", encoding="utf-8") as f:
            raw_idx = json.load(f)
        id_to_row = {int(k): int(v) for k, v in raw_idx.items()}
        print(f"[OCR Cache] Loaded {len(id_to_row)} OCR grids (memmap) from {npy_path}")
        return OcrGridMemmapStore(npy_path, id_to_row)

    from methods.dino_m2doc.src.ocr_provider import OCRProvider

    ocr = OCRProvider(dataset=dataset_name)
    images = coco["images"][:max_samples] if max_samples is not None else coco["images"]
    n_imgs = len(images)

    npy_path = cache_path.with_suffix(".npy")
    idx_path = cache_path.with_suffix(".idx.json")
    npy_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npy = npy_path.with_suffix(".tmp.npy")
    mmap = np.lib.format.open_memmap(
        tmp_npy,
        mode="w+",
        dtype=np.float16,
        shape=(n_imgs, 8, HEATMAP_SIZE, HEATMAP_SIZE),
    )

    id_to_row: Dict[int, int] = {}
    for row_idx, im in enumerate(tqdm(images, desc=f"Precompute OCR grids ({dataset_name})")):
        iid = int(im["id"])
        h = float(im.get("height", 1025))
        w = float(im.get("width", 1025))
        praw = img_raw_dir / im["file_name"]
        p640 = img_640_dir / f"{Path(im['file_name']).stem}.jpg"
        img_path = str(praw if praw.exists() else p640)

        boxes, texts = ocr.get_ocr_for_image(image_path=img_path, image_id=iid, target_size=(w, h), orig_size=(w, h))
        mmap[row_idx] = render_ocr_grid(boxes, texts, src_size=(w, h), grid=HEATMAP_SIZE).astype(np.float16)
        id_to_row[iid] = row_idx

    mmap.flush()
    del mmap
    del ocr
    gc.collect()

    if npy_path.exists():
        npy_path.unlink()
    tmp_npy.rename(npy_path)
    with open(idx_path, "w", encoding="utf-8") as f:
        json.dump(id_to_row, f)

    print(f"[OCR Cache] Saved {len(id_to_row)} OCR grids (memmap) to {npy_path}")
    return OcrGridMemmapStore(npy_path, id_to_row)


class Method13RTDetrFusionDataset(Dataset):
    """Dataset providing 640x640 image + 19ch [Book Heatmap, OCR Grid] + Anchor Memory."""

    def __init__(
        self,
        coco: dict,
        img_640_dir: Path,
        img_raw_dir: Optional[Path],
        book_anchors: Dict[str, List[Tuple[List[List[float]], List[int], List[float]]]],
        exclude_image_ids: Optional[Set[int]] = None,
        ocr_grids: Optional[object] = None,
        max_anchors: int = 64,
        max_samples: Optional[int] = None,
    ):
        self.img_640_dir = Path(img_640_dir)
        self.img_raw_dir = Path(img_raw_dir) if img_raw_dir is not None else None
        self.ocr_grids = ocr_grids or {}
        self.max_anchors = max_anchors

        self.book_heatmaps: Dict[str, np.ndarray] = {}
        self.book_memories: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for bname, anchor_pages in book_anchors.items():
            self.book_heatmaps[bname] = build_book_anchor_heatmap(anchor_pages, grid=HEATMAP_SIZE)
            self.book_memories[bname] = pack_anchor_memory(anchor_pages, max_anchors=max_anchors)

        anns_by_img = defaultdict(list)
        for a in coco.get("annotations", []):
            anns_by_img[a["image_id"]].append(a)

        self.items = []
        for im in coco["images"]:
            if exclude_image_ids is not None and im["id"] in exclude_image_ids:
                continue
            self.items.append((im, anns_by_img.get(im["id"], [])))
            if max_samples is not None and len(self.items) >= max_samples:
                break

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        im, anns = self.items[idx]
        iid = im["id"]
        bname = book_of(im)
        stem = Path(im["file_name"]).stem
        pix = load_image_640_tensor(
            self.img_640_dir / f"{stem}.jpg",
            (self.img_raw_dir / im["file_name"]) if self.img_raw_dir else None,
            augment=False,
        )

        book_hm = self.book_heatmaps.get(bname, np.zeros((NUM_DLN_CLASSES, HEATMAP_SIZE, HEATMAP_SIZE), dtype=np.float32))
        ocr_g = self.ocr_grids.get(iid) if self.ocr_grids else None
        ocr_g = np.zeros((8, HEATMAP_SIZE, HEATMAP_SIZE), dtype=np.float32) if ocr_g is None else np.asarray(ocr_g, dtype=np.float32)
        early_19 = torch.from_numpy(np.concatenate([book_hm, ocr_g], axis=0))

        mem, mask = self.book_memories.get(
            bname,
            (np.zeros((self.max_anchors, 4 + NUM_DLN_CLASSES + 1), dtype=np.float32), np.zeros((self.max_anchors,), dtype=bool)),
        )
        h = float(im.get("height", 1025))
        w = float(im.get("width", 1025))
        target = _extract_detr_target(anns, iid, w, h)
        meta = (int(iid), int(h), int(w))
        return pix, early_19, torch.from_numpy(mem), torch.from_numpy(mask), target, meta


def collate_fn_rtdetr_fusion(batch):
    return (
        torch.stack([b[0] for b in batch], dim=0),
        torch.stack([b[1] for b in batch], dim=0),
        torch.stack([b[2] for b in batch], dim=0),
        torch.stack([b[3] for b in batch], dim=0),
        [b[4] for b in batch],
        [b[5] for b in batch],
    )


@torch.no_grad()
def evaluate_rtdetr_model(
    model,
    data_loader,
    coco_gt: dict,
    device: torch.device,
    is_fusion: bool = False,
    use_amp: bool = True,
    score_thresh_f1: float = 0.35,
    desc: str = "RT-DETR Eval",
) -> dict:
    """Evaluate RT-DETRv2 (Stage 01 or Fusion) -> COCO mAP + Strict/Loose F1 + FPS."""
    model.eval()
    all_dets = []
    t0 = time.time()
    n_imgs = 0

    for batch in tqdm(data_loader, desc=desc, leave=False):
        if is_fusion:
            pixs, early_19, anchor_mem, anchor_mask, _, metas = batch
            pixs = pixs.to(device, non_blocking=True)
            early_19 = early_19.to(device, non_blocking=True)
            anchor_mem = anchor_mem.to(device, non_blocking=True)
            anchor_mask = anchor_mask.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(use_amp and device.type == "cuda")):
                out = model(pixs, early_19, anchor_mem, anchor_mask)
        else:
            pixs, _, metas = batch
            pixs = pixs.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(use_amp and device.type == "cuda")):
                out = model(pixs)

        probs = out["logits"].float().sigmoid()
        boxes = out["pred_boxes"].float()
        for i in range(pixs.shape[0]):
            img_id, orig_h, orig_w = metas[i]
            cls_ids, scores, det_boxes = topk_detections(probs[i], boxes[i], k=100)
            all_dets.extend(to_coco_dets(img_id, cls_ids, scores, det_boxes, orig_h, orig_w))
        n_imgs += pixs.shape[0]

    infer_sec = max(time.time() - t0, 1e-6)
    coco_m = coco_eval(all_dets, coco_gt)
    f1_m = compute_strict_loose_f1(all_dets, coco_gt, score_thresh=score_thresh_f1, iou_thresh=0.50)

    return {
        "mAP": coco_m.get("map", 0.0),
        "AP50": coco_m.get("map50", 0.0),
        "AP75": coco_m.get("map75", 0.0),
        "AP_small": coco_m.get("map_small", 0.0),
        "AP_medium": coco_m.get("map_medium", 0.0),
        "AP_large": coco_m.get("map_large", 0.0),
        "per_category": coco_m.get("per_category", {}),
        "f1": f1_m,
        "infer_time_sec": round(infer_sec, 2),
        "fps": round(n_imgs / infer_sec, 2),
        "ms_per_page": round(1000.0 * infer_sec / max(n_imgs, 1), 2),
        "num_images": n_imgs,
        "detections": all_dets,
    }
