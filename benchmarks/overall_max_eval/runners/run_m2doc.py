"""Max-setting TEST runner for M2Doc (Cascade Mask R-CNN R50 + Early/Late Fusion)."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

try:
    import pyarrow.dataset  # noqa: F401
    import pyarrow.parquet  # noqa: F401
except ImportError:
    pass

import torch
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[3]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.overall_max_eval.eval_engine import TEST_ANNO_PATH, evaluate_and_save


def main() -> None:
    m2doc_src = ROOT_DIR / "methods" / "m2doc" / "src"
    if str(m2doc_src) not in sys.path:
        sys.path.insert(0, str(m2doc_src))

    from run_inference import (  # type: ignore
        M2DOC_TO_DOCLAYNET,
        ensure_m2doc_source,
        load_m2doc_model,
        run_on_image,
    )
    from ocr_provider import OCRProvider  # type: ignore

    device = "cuda" if torch.cuda.is_available() else "cpu"
    mmdet_dir = ensure_m2doc_source()
    config_path = mmdet_dir / "m2doc_config" / "cascade_mask_rcnn_w_m2doc_r50_doclaynet_1x.py"
    weights_path = ROOT_DIR / "methods" / "m2doc" / "weights" / "cascade_mask_rcnn_m2doc_r50.pth"
    model = load_m2doc_model(config_path, weights_path, device=device)

    if hasattr(model, "test_cfg") and isinstance(model.test_cfg, dict) and "rcnn" in model.test_cfg:
        model.test_cfg["rcnn"]["score_thr"] = 0.001
        model.test_cfg["rcnn"]["max_per_img"] = 100

    ocr_provider = OCRProvider(dataset="doclaynet_test")
    raw_coco = json.loads(TEST_ANNO_PATH.read_text(encoding="utf-8"))
    img_dir = ROOT_DIR / "datasets" / "doclaynet_test" / "processed" / "images"

    full_preds: dict[int, list[dict]] = defaultdict(list)
    for im in tqdm(raw_coco["images"], desc="M2Doc (Cascade R50) max-setting TEST"):
        img_id = int(im["id"])
        res = run_on_image(
            model=model,
            ocr_provider=ocr_provider,
            image_path=img_dir / im["file_name"],
            mapping=M2DOC_TO_DOCLAYNET,
            threshold=0.001,
            device=device,
            use_ocr=True,
        )
        for d in res.get("detections", []):
            full_preds[img_id].append(
                {
                    "category_id": int(d["category_id"]),
                    "bbox": [float(x) for x in d["bbox"]],
                    "score": float(d["score"]),
                }
            )

    evaluate_and_save(
        model_key="m2doc",
        full_preds_by_image=full_preds,
        f1_score_thr=0.30,
        setting_note="M2Doc Cascade Mask R-CNN R50 (full OCR + mBERT), score>=0.001 top-100 (COCO) / >=0.30 (F1/EA)",
    )


if __name__ == "__main__":
    main()
