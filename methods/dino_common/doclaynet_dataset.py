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
    ) -> None:
        super().__init__()
        setup_dino_env()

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
            dino_src = ROOT_DIR / "methods" / "dino_m2doc" / "src"
            if str(dino_src) not in sys.path:
                sys.path.insert(0, str(dino_src))
            from ocr_provider import OCRProvider

            self.ocr_provider = OCRProvider(dataset=self.split_info.dataset)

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
        if self.use_ocr and self.ocr_provider is not None:
            ocr_boxes, ocr_texts = self.ocr_provider.get_ocr_for_image(
                str(item["img_path"]),
                image_id=item["image_id"],
                target_size=(tgt_w, tgt_h),
                orig_size=(orig_w, orig_h),
            )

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
        if self.augment and np.random.rand() < 0.5:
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

        return {"input": img_tensor, "data_sample": data_sample}


def dino_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "inputs": [b["input"] for b in batch],
        "data_samples": [b["data_sample"] for b in batch],
    }
