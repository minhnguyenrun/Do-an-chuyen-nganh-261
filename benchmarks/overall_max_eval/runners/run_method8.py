"""Max-setting TEST runner for Method 8 (RT-DETRv2 + 22ch Spatial Sidecar, method8_best.pth).

Max setting:
- Checkpoint: `methods/method8/weights/method8_best.pth` (15 epochs)
- Input: full 4,999 test pages + precomputed 22-ch book heatmaps (`C:/doclaynet_cache/method8/heatmaps_test.npy`)
- Raw detections: top-100 per image (`score >= 0.001`) for exact COCO mAP + `f1_score_thr=0.30` for F1/Error Analysis.
"""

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
from methods.method8.common import (
    BASE_MODEL,
    TEST_ANNO,
    TEST_IMG_640,
    TEST_IMG_SRC,
    WEIGHTS_DIR,
    load_coco,
    to_coco_dets,
    topk_detections,
)
from methods.method8.dataset import Method8FastDataset, collate
from methods.method8.models.rtdetr_method8 import SpatialSidecarRTDetrMethod8


@torch.no_grad()
def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_coco = load_coco(TEST_ANNO)
    test_ds = Method8FastDataset(
        test_coco, split="test", img_640_dir=TEST_IMG_640, img_raw_dir=TEST_IMG_SRC,
        allowed_books=None, drop_empty=False,
    )
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=2, collate_fn=collate, pin_memory=True)

    model = SpatialSidecarRTDetrMethod8(
        pretrained_model_path=BASE_MODEL, num_classes=17, heatmap_channels=22, freeze_backbone=True,
    ).to(device)
    ckpt = torch.load(WEIGHTS_DIR / "method8_best.pth", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    full_preds: dict[int, list[dict]] = defaultdict(list)
    for pixel_values, layout_heatmaps, targets in tqdm(test_loader, desc="Method 8 max-setting TEST"):
        pixel_values = pixel_values.to(device, non_blocking=True)
        layout_heatmaps = layout_heatmaps.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            outputs = model(pixel_values, layout_heatmaps)
        probs = torch.sigmoid(outputs["logits"].float())
        pred_boxes = outputs["pred_boxes"].float()
        for i in range(pixel_values.size(0)):
            tgt = targets[i]
            img_id = int(tgt["image_id"])
            h_orig, w_orig = tgt["orig_size"].tolist()
            cl, sc, bx = topk_detections(probs[i], pred_boxes[i], k=100)
            for d in to_coco_dets(img_id, cl.cpu(), sc.cpu(), bx.cpu(), int(h_orig), int(w_orig)):
                full_preds[img_id].append(
                    {"category_id": d["category_id"], "bbox": d["bbox"], "score": d["score"]}
                )

    evaluate_and_save(
        model_key="method8",
        full_preds_by_image=full_preds,
        f1_score_thr=0.30,
        setting_note="method8_best.pth (15ep), 640px + 22ch book heatmaps, top-100 score>=0.001 (COCO) / >=0.30 (F1/EA)",
    )


if __name__ == "__main__":
    main()
