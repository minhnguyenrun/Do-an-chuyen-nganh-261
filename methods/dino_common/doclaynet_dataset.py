"""Single-page DocLayNet Dataset for Methods 15-19 (Local + HuggingFace Colab).

Zero book-context: every sample is strictly a single document page with its image,
COCO layout annotations, and single-page `pdf_cells`/OCR boxes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from methods.dino_common import CAT_ID_TO_LABEL_IDX, DOCLAYNET_CLASSES, ROOT_DIR
from methods.dino_common.dino_loader import setup_dino_env
from methods.dino_common.typography_utils import (
    build_typography_grid,
    cluster_ocr_cells_to_proposals,
)

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.common.splits import resolve as resolve_split


class LazyPdfCells:
    """Read-only {image_id: (boxes, texts)} backed by `<cache>.store.bin` + `<cache>.store.idx.npy`.

    The train pickle is ~2.5 GB in RAM and Windows DataLoader workers (spawn) each get their own copy,
    so a full-train run (69,375 pages, 2 workers) would need ~7.5 GB for page text alone. Here only the
    offset index (a few MB) is held; each page is unpickled from disk on access. Same values as the pickle.
    Build once with `python -m methods.dino_common.doclaynet_dataset --build-store train`.
    """

    def __init__(self, bin_path: Path, idx_path: Path, keep=None) -> None:
        idx = np.load(str(idx_path))  # int64 [N, 3] = image_id, offset, length
        if keep is not None:
            idx = idx[np.isin(idx[:, 0], np.fromiter(keep, dtype=np.int64))]
        self._idx = idx
        self._pos = {int(i): r for r, i in enumerate(idx[:, 0])}
        self._bin = str(bin_path)
        self._idx_path = str(idx_path)
        self._fh = None

    def restrict(self, keep) -> "LazyPdfCells":
        return LazyPdfCells(Path(self._bin), Path(self._idx_path), keep=set(keep))

    def __contains__(self, k) -> bool:
        return k in self._pos

    def __len__(self) -> int:
        return len(self._pos)

    def __getitem__(self, k):
        import pickle

        _, off, ln = self._idx[self._pos[k]]
        if self._fh is None:
            self._fh = open(self._bin, "rb")
        self._fh.seek(int(off))
        return pickle.loads(self._fh.read(int(ln)))

    def __getstate__(self):
        st = self.__dict__.copy()
        st["_fh"] = None  # file handles don't cross process boundaries
        return st


def _store_paths(cache_file: Path) -> Tuple[Path, Path]:
    return cache_file.with_name(cache_file.name + ".store.bin"), cache_file.with_name(cache_file.name + ".store.idx.npy")


def build_pdf_cells_store(cache_file: Path) -> None:
    import pickle

    bin_path, idx_path = _store_paths(cache_file)
    with open(cache_file, "rb") as f:
        cache = pickle.load(f)["cache"]
    rows = []
    tmp = bin_path.with_suffix(".tmp")
    with open(tmp, "wb") as out:
        for k, v in cache.items():
            if not isinstance(k, int):  # ~2.6k filename-keyed extras; datasets look pages up by image_id
                continue
            blob = pickle.dumps(v, protocol=pickle.HIGHEST_PROTOCOL)
            rows.append((int(k), out.tell(), len(blob)))
            out.write(blob)
    tmp.replace(bin_path)
    np.save(str(idx_path), np.asarray(rows, dtype=np.int64))
    print(f"[pdf_cells store] {len(rows)} pages -> {bin_path} ({bin_path.stat().st_size / 1e9:.2f} GB)")


class SinglePageDocLayNetDataset(Dataset):
    """Single-page DocLayNet dataset returning `(img_tensor, DetDataSample)`.

    Supports:
      - `source="local"`: reads `datasets/<dataset>/processed/images` and `annotations/<ann>.json`.
      - `source="hf"`: reads `docling-project/DocLayNet-v1.2` via HuggingFace `datasets` (Colab).
    """

    def __init__(
        self,
        split: str = "train",
        source: str = "local",
        img_size: Tuple[int, int] = (1025, 1025),
        max_samples: Optional[int] = None,
        use_ocr: bool = True,
        compute_typo_grid: bool = False,
        compute_ocr_proposals: bool = False,
        typo_grid_size: Tuple[int, int] = (128, 128),
        max_ocr_proposals: int = 64,
        hf_dataset_id: str = "docling-project/DocLayNet-v1.2",
        augment: bool = False,
        ocr_fallback: bool = False,
        book_context_mode: Optional[str] = None,
    ) -> None:
        super().__init__()
        setup_dino_env()
        self.ocr_fallback = ocr_fallback
        self.book_context_mode = book_context_mode
        self.book_store = None

        self.split_info = resolve_split(split)
        self.source = source
        self.img_size = img_size  # (H, W)
        self.use_ocr = use_ocr
        self.compute_typo_grid = compute_typo_grid
        self.compute_ocr_proposals = compute_ocr_proposals
        self.typo_grid_size = typo_grid_size
        self.max_ocr_proposals = max_ocr_proposals
        self.augment = augment and (self.split_info.name == "train")

        self.ocr_provider = None
        self.pdf_cells: Dict[int, Any] = {}
        self.hf_ds = None
        self.samples: List[Dict[str, Any]] = []

        if source == "local":
            self._init_local(max_samples)
        elif source == "hf":
            self._init_hf(hf_dataset_id, max_samples)
        else:
            raise ValueError(f"Unsupported source: {source}. Use 'local' or 'hf'.")

    def _init_local(self, max_samples: Optional[int]) -> None:
        dataset_dir = ROOT_DIR / "datasets" / self.split_info.dataset
        img_dir = dataset_dir / "processed" / "images"
        ann_file = dataset_dir / "processed" / "annotations" / f"{self.split_info.annotation}.json"

        if not ann_file.exists():
            raise FileNotFoundError(
                f"Local annotation not found: {ann_file}. "
                f"Download with scripts/download_datasets/download_doclaynet.py or use --source hf."
            )

        with open(ann_file, "r", encoding="utf-8") as f:
            coco = json.load(f)

        anns_by_img: Dict[int, List[Dict[str, Any]]] = {}
        for ann in coco.get("annotations", []):
            anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)

        images = coco.get("images", [])
        if max_samples is not None:
            images = images[:max_samples]

        missing_imgs = 0
        for img_info in images:
            img_id = int(img_info["id"])
            img_path = img_dir / img_info["file_name"]
            if not img_path.exists():
                missing_imgs += 1
                continue
            self.samples.append(
                {
                    "image_id": img_id,
                    "img_path": img_path,
                    "width": int(img_info.get("width", 1025)),
                    "height": int(img_info.get("height", 1025)),
                    "doc_category": img_info.get("doc_category", ""),
                    "annotations": anns_by_img.get(img_id, []),
                }
            )
        if missing_imgs > 0:
            raise FileNotFoundError(
                f"[{self.split_info.name}] Thiếu {missing_imgs}/{len(images)} ảnh trong {img_dir}. "
                f"Không bỏ qua mẫu thiếu để đảm bảo đánh giá đúng 100% tập {self.split_info.name}."
            )
        print(f"[DocLayNet/{self.split_info.name}] Loaded FULL {len(self.samples)}/{len(images)} local pages.")

        if self.use_ocr:
            # Read the page text layer (`pdf_cells`) straight from the per-split cache.
            # NOT via `from ocr_provider import OCRProvider`: setup_m2doc_environment() puts
            # methods/m2doc/src first on sys.path, and that OCRProvider only trusts the cache when the
            # split's parquet shards are present -- train has none locally, so every train page
            # silently got EMPTY text (and could fall back to RapidOCR / dummy text).
            split_tag = {"train": "train", "valid": "validation", "test": "test"}[self.split_info.name]
            cache_file = ROOT_DIR / "datasets" / "doclaynet" / "raw" / "data" / f".pdf_cells_cache_{split_tag}.pkl"
            if not cache_file.exists():
                raise FileNotFoundError(
                    f"{cache_file} missing; run scripts/download_datasets/complete_doclaynet.py")
            import pickle

            ids = {s["image_id"] for s in self.samples}
            bin_path, idx_path = _store_paths(cache_file)
            if (split_tag == "train" and idx_path.exists()
                    and idx_path.stat().st_mtime >= cache_file.stat().st_mtime):
                self.pdf_cells = LazyPdfCells(bin_path, idx_path, keep=ids)
            else:
                with open(cache_file, "rb") as f:
                    cache = pickle.load(f)["cache"]
                self.pdf_cells = {k: v for k, v in cache.items() if k in ids}
                del cache
            if not self.pdf_cells:
                raise RuntimeError(f"pdf_cells cache {cache_file} has no entry for {self.split_info.name} pages")
            print(f"[DocLayNet/{self.split_info.name}] pdf_cells text for {len(self.pdf_cells)}/{len(self.samples)} pages.")

        if self.book_context_mode is not None:
            from methods.dino_common.book_context import BookContextStore

            images_meta = coco.get("images", [])
            book_meta_file = ann_file.with_name(f"{self.split_info.annotation}_book_meta.json")
            if images_meta and "original_filename" not in images_meta[0] and book_meta_file.exists():
                # Local test.json has no book fields; methods/dino_common/build_base_preds.py writes them from the
                # raw parquet. Without this the whole split would be treated as ONE book.
                bm = json.loads(book_meta_file.read_text(encoding="utf-8"))
                images_meta = [dict(im, **bm.get(str(im["id"]), {})) for im in images_meta]
            elif images_meta and "original_filename" not in images_meta[0]:
                print(f"[DocLayNet/{self.split_info.name}] Warning: no book info ({book_meta_file.name} missing); "
                      f"all pages share one book.")
            self.book_store = BookContextStore(
                split_name=self.split_info.name,
                images_meta=images_meta,
                mode=self.book_context_mode,
                pdf_cells=self.pdf_cells if self.book_context_mode == "book_typo" else None,
            )

    def _init_hf(self, hf_dataset_id: str, max_samples: Optional[int]) -> None:
        from datasets import load_dataset

        hf_split = "val" if self.split_info.name == "valid" else self.split_info.name
        ds = load_dataset(hf_dataset_id, split=hf_split)
        if max_samples is not None:
            ds = ds.select(range(min(max_samples, len(ds))))
        self.hf_ds = ds

    def __len__(self) -> int:
        if self.source == "hf":
            return len(self.hf_ds)
        return len(self.samples)

    def _has_pdf_cells(self, image_id: int) -> bool:
        """DocLayNet's `pdf_cells` are the page's text layer. A page without cells (33 of 6,489
        valid pages, none in train/test) has no text: return empty OCR instead of letting
        OCRProvider fall back to RapidOCR (GPU model inside DataLoader workers) or dummy text."""
        return image_id in self.pdf_cells

    def restrict_pdf_cells(self, image_ids) -> None:
        """Keep only these pages' text (smaller pickles for DataLoader workers)."""
        keep = set(image_ids)
        if isinstance(self.pdf_cells, LazyPdfCells):
            self.pdf_cells = self.pdf_cells.restrict(keep)
            return
        self.pdf_cells = {k: v for k, v in self.pdf_cells.items() if k in keep}

    def _read_local_item(self, idx: int) -> Tuple[np.ndarray, int, str, List[List[float]], List[int], List[List[float]], List[str]]:
        item = self.samples[idx]
        data = np.fromfile(str(item["img_path"]), dtype=np.uint8)
        img_bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError(f"Cannot read image: {item['img_path']}")

        orig_h, orig_w = img_bgr.shape[:2]
        tgt_h, tgt_w = self.img_size
        sw, sh = tgt_w / orig_w, tgt_h / orig_h

        gt_boxes: List[List[float]] = []
        gt_labels: List[int] = []
        for ann in item["annotations"]:
            cat_id = int(ann["category_id"])
            if cat_id not in CAT_ID_TO_LABEL_IDX:
                continue
            x, y, w, h = ann["bbox"]
            if w <= 1 or h <= 1:
                continue
            gt_boxes.append([x * sw, y * sh, (x + w) * sw, (y + h) * sh])
            gt_labels.append(CAT_ID_TO_LABEL_IDX[cat_id])

        ocr_boxes: List[List[float]] = []
        ocr_texts: List[str] = []
        if self.use_ocr and self._has_pdf_cells(item["image_id"]):
            # cache boxes are xyxy in the 1025-px coco image frame (= the stored PNG size)
            raw_boxes, raw_texts = self.pdf_cells[item["image_id"]]
            # rounded to 2 decimals exactly like m2doc/src/ocr_provider.py (used for the baseline numbers)
            ocr_boxes = [[round(b[0] * sw, 2), round(b[1] * sh, 2), round(b[2] * sw, 2), round(b[3] * sh, 2)] for b in raw_boxes]
            ocr_texts = [str(t) for t in raw_texts]

        return img_bgr, item["image_id"], str(item["img_path"]), gt_boxes, gt_labels, ocr_boxes, ocr_texts

    def _read_hf_item(self, idx: int) -> Tuple[np.ndarray, int, str, List[List[float]], List[int], List[List[float]], List[str]]:
        row = self.hf_ds[idx]
        pil_img = row["image"].convert("RGB")
        img_rgb = np.array(pil_img)
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        orig_h, orig_w = img_bgr.shape[:2]
        tgt_h, tgt_w = self.img_size
        sw, sh = tgt_w / orig_w, tgt_h / orig_h

        gt_boxes: List[List[float]] = []
        gt_labels: List[int] = []
        bboxes = row.get("bboxes", []) or []
        cat_ids = row.get("category_id", []) or []
        for bbox, cid in zip(bboxes, cat_ids):
            cid_int = int(cid)
            label_idx = CAT_ID_TO_LABEL_IDX.get(cid_int, cid_int if 0 <= cid_int < len(DOCLAYNET_CLASSES) else -1)
            if label_idx < 0:
                continue
            x, y, w, h = bbox
            if w <= 1 or h <= 1:
                continue
            gt_boxes.append([x * sw, y * sh, (x + w) * sw, (y + h) * sh])
            gt_labels.append(label_idx)

        ocr_boxes: List[List[float]] = []
        ocr_texts: List[str] = []
        if self.use_ocr:
            cells = row.get("pdf_cells", []) or []
            for cell in cells:
                cb = cell.get("bbox")
                txt = str(cell.get("text", "")).strip()
                if not cb or len(cb) < 4:
                    continue
                cx, cy, cw, ch = cb[:4]
                if cw <= 0 or ch <= 0:
                    continue
                ocr_boxes.append([cx * sw, cy * sh, (cx + cw) * sw, (cy + ch) * sh])
                ocr_texts.append(txt if txt else " ")

        return img_bgr, idx, f"hf://{self.split_info.name}/{idx}", gt_boxes, gt_labels, ocr_boxes, ocr_texts

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        # DataLoader workers on Windows are spawned fresh: install the mmcv shim there too,
        # otherwise `import mmdet` asserts on the mmcv version (no-op once initialised).
        setup_dino_env()
        from mmengine.structures import InstanceData
        from mmdet.structures import DetDataSample

        if self.source == "local":
            img_bgr, img_id, img_path, gt_boxes, gt_labels, ocr_boxes, ocr_texts = self._read_local_item(idx)
        else:
            img_bgr, img_id, img_path, gt_boxes, gt_labels, ocr_boxes, ocr_texts = self._read_hf_item(idx)

        orig_h, orig_w = img_bgr.shape[:2]
        tgt_h, tgt_w = self.img_size
        resized = cv2.resize(img_bgr, (tgt_w, tgt_h)) if (orig_h, orig_w) != (tgt_h, tgt_w) else img_bgr

        # Simple horizontal flip augmentation for training (updates boxes & OCR boxes consistently)
        flipped = False
        if self.augment and np.random.rand() < 0.5:
            flipped = True
            resized = np.ascontiguousarray(resized[:, ::-1, :])
            gt_boxes = [[tgt_w - b[2], b[1], tgt_w - b[0], b[3]] for b in gt_boxes]
            ocr_boxes = [[tgt_w - b[2], b[1], tgt_w - b[0], b[3]] for b in ocr_boxes]

        img_tensor = torch.from_numpy(resized).permute(2, 0, 1).float()

        data_sample = DetDataSample()
        data_sample.set_metainfo(
            {
                "img_id": img_id,
                "img_path": img_path,
                "ori_shape": (orig_h, orig_w),
                "img_shape": (tgt_h, tgt_w),
                "scale_factor": (tgt_w / orig_w, tgt_h / orig_h),
            }
        )

        gt_instances = InstanceData()
        if gt_boxes:
            gt_instances.bboxes = torch.tensor(gt_boxes, dtype=torch.float32)
            gt_instances.labels = torch.tensor(gt_labels, dtype=torch.long)
        else:
            gt_instances.bboxes = torch.zeros((0, 4), dtype=torch.float32)
            gt_instances.labels = torch.zeros((0,), dtype=torch.long)
        data_sample.gt_instances = gt_instances

        text_instances = InstanceData()
        if ocr_boxes:
            text_instances["text_bboxes"] = torch.tensor(ocr_boxes, dtype=torch.float32)
            text_instances["texts"] = ocr_texts
        else:
            text_instances["text_bboxes"] = torch.zeros((0, 4), dtype=torch.float32)
            text_instances["texts"] = []
        data_sample.text_instances = text_instances

        if self.compute_typo_grid:
            data_sample.typo_grid = build_typography_grid(
                ocr_boxes, ocr_texts, img_size=(tgt_h, tgt_w), grid_size=self.typo_grid_size
            )
        if self.compute_ocr_proposals:
            data_sample.ocr_proposals = cluster_ocr_cells_to_proposals(
                ocr_boxes, img_size=(tgt_h, tgt_w), max_proposals=self.max_ocr_proposals
            )

        if self.book_store is not None:
            mode = self.book_context_mode
            if mode == "book_map":
                data_sample.book_heatmap = self.book_store.get_loo_book_heatmap(img_id, flipped=flipped)
            elif mode == "book_proto":
                data_sample.book_proto = self.book_store.get_loo_class_prototypes(img_id, flipped=flipped)
            elif mode == "book_feat":
                f4, f5 = self.book_store.get_loo_book_feat(img_id)
                data_sample.book_feat_p4 = f4
                data_sample.book_feat_p5 = f5
            elif mode == "book_anchor":
                ab, af = self.book_store.get_loo_anchor_boxes(img_id, max_anchors=48, flipped=flipped)
                data_sample.book_anchor_boxes = ab
                data_sample.book_anchor_feats = af
            elif mode == "book_typo":
                data_sample.book_typo_grid = self.book_store.get_book_typo_grid(
                    img_id, ocr_boxes, ocr_texts, img_size=(tgt_h, tgt_w), grid_size=self.typo_grid_size
                )
            elif mode == "book_neighbor":
                nf, nhm = self.book_store.get_neighbor_context(img_id, window=2, max_tokens=64, flipped=flipped)
                data_sample.neighbor_feats = nf
                data_sample.neighbor_heatmap = nhm

        return {"input": img_tensor, "data_sample": data_sample}


def dino_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "inputs": [b["input"] for b in batch],
        "data_samples": [b["data_sample"] for b in batch],
    }


if __name__ == "__main__":
    import argparse

    _ap = argparse.ArgumentParser()
    _ap.add_argument("--build-store", choices=["train", "validation", "test"], required=True)
    _a = _ap.parse_args()
    build_pdf_cells_store(ROOT_DIR / "datasets" / "doclaynet" / "raw" / "data" / f".pdf_cells_cache_{_a.build_store}.pkl")
