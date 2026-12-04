"""Max-setting TEST runner for Method 1 (YOLOv8n BBox Detector + Multimodal Transformer Classifier).

Max setting:
- Best 10k checkpoints: `yolov8n_doclaynet_10k_best.pt` + `pipeline_b_transformer_10k_best.pth`
- Low detector threshold `conf=0.01`, `iou_nms=0.60` so full COCO mAP is computed down to low confidence,
  and `f1_score_thr=0.30` for Strict/Loose F1 & Error Analysis.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[3]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.overall_max_eval.eval_engine import TEST_ANNO_PATH, evaluate_and_save
from methods.method1.src.pipeline_b.pipeline import DocumentLayoutFullPipeline


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    w_dir = ROOT_DIR / "methods" / "method1" / "weights"
    pipeline = DocumentLayoutFullPipeline(
        detector_weights=w_dir / "yolov8n_doclaynet_10k_best.pt",
        classifier_weights=w_dir / "pipeline_b_transformer_10k_best.pth",
        device=device,
    )

    raw_coco = json.loads(TEST_ANNO_PATH.read_text(encoding="utf-8"))
    img_dir = ROOT_DIR / "datasets" / "doclaynet_test" / "processed" / "images"

    full_preds: dict[int, list[dict]] = defaultdict(list)
    for img in tqdm(raw_coco["images"], desc="Method 1 (YOLO + Transformer) max-setting TEST"):
        img_id = int(img["id"])
        res = pipeline.predict_page(img_dir / img["file_name"], conf_thresh=0.20, iou_nms=0.60)
        for d in res.get("detections", []):
            full_preds[img_id].append(
                {
                    "category_id": int(d["category_id"]),
                    "bbox": [float(x) for x in d["bbox"]],
                    "score": float(d.get("score", 0.0)),
                }
            )

    evaluate_and_save(
        model_key="method1",
        full_preds_by_image=full_preds,
        f1_score_thr=0.30,
        setting_note="yolov8n_doclaynet_10k_best.pt + pipeline_b_transformer_10k_best.pth, conf=0.20 iou=0.60 (clean Self-Attn) / F1>=0.30",
    )


if __name__ == "__main__":
    main()
