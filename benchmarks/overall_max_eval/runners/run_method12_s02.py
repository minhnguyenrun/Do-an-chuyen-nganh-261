"""Max-setting TEST runner for Method 12 Stage 02 (YOLO26 + Early 19ch Heatmap+OCR + Late Anchor Cross-Attn)."""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[3]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.overall_max_eval.eval_engine import evaluate_and_save
from methods.method12.common import (
    CACHE_DIR,
    TEST_ANNO,
    TEST_IMG_640,
    TEST_IMG_SRC,
    WEIGHTS_DIR,
    load_coco,
    select_anchor_pages,
)
from methods.method12.models.stage02_yolo_fusion import Stage02YOLOFusionDetector
from methods.method12.yolo_dataset import (
    Method12YOLOFusionDataset,
    _decode_yolo_preds_to_coco,
    collate_fn_yolo_fusion,
    extract_gt_anchors_by_book,
    precompute_ocr_grids,
)


@torch.no_grad()
def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_coco = load_coco(TEST_ANNO)

    ocr_store = precompute_ocr_grids(
        test_coco, dataset_name="doclaynet_test",
        img_raw_dir=TEST_IMG_SRC, img_640_dir=TEST_IMG_640,
        cache_path=CACHE_DIR / "ocr_grids_test",
    )
    anchor_ids = select_anchor_pages(test_coco["images"], seed=42)
    book_anchors = extract_gt_anchors_by_book(test_coco, anchor_ids)

    test_ds = Method12YOLOFusionDataset(
        test_coco, img_640_dir=TEST_IMG_640, img_raw_dir=TEST_IMG_SRC,
        book_anchors=book_anchors, exclude_image_ids=None, ocr_grids=ocr_store,
    )
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=2, collate_fn=collate_fn_yolo_fusion, pin_memory=True)

    model = Stage02YOLOFusionDetector(freeze_backbone=True).to(device)
    ckpt = torch.load(WEIGHTS_DIR / "best_stage02.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()

    full_preds: dict[int, list[dict]] = defaultdict(list)
    for pixs, early_19, anchor_mem, anchor_mask, _, metas in tqdm(test_loader, desc="Method 12 Stage 02 max-setting TEST"):
        pixs = pixs.to(device, non_blocking=True)
        early_19 = early_19.to(device, non_blocking=True)
        anchor_mem = anchor_mem.to(device, non_blocking=True)
        anchor_mask = anchor_mask.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(pixs, early_19, anchor_mem, anchor_mask)
        raw = out["preds"][0] if isinstance(out["preds"], (tuple, list)) else out["preds"]
        for d in _decode_yolo_preds_to_coco(raw, metas, conf_thres=0.001, iou_thres=0.65):
            full_preds[d["image_id"]].append(
                {"category_id": d["category_id"], "bbox": d["bbox"], "score": d["score"]}
            )

    evaluate_and_save(
        model_key="method12_s02",
        full_preds_by_image=full_preds,
        f1_score_thr=0.30,
        setting_note="best_stage02.pt (YOLO26 + 19ch Early + Late Anchor), conf>=0.001 NMS 0.65 top-100 / F1>=0.30",
    )


if __name__ == "__main__":
    main()
