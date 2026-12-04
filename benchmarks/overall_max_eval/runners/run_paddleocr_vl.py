"""Max-setting TEST runner for PaddleOCR-VL Layout Stage (`PP-DocLayoutV2`, official PaddleOCR-VL detector)."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

try:
    import pyarrow.dataset  # noqa: F401 — must import before torch/cv2/paddle on Windows
    import pyarrow.parquet  # noqa: F401
except ImportError:
    pass

from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[3]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.overall_max_eval.eval_engine import TEST_ANNO_PATH, evaluate_and_save

PADDLE_TO_DOCLAYNET = {
    "figure_title": 1, "vision_footnote": 1,
    "footnote": 2,
    "display_formula": 3, "formula": 3,
    "footer": 5, "footer_image": 5,
    "header": 6, "header_image": 6,
    "image": 7, "chart": 7,
    "paragraph_title": 8,
    "table": 9,
    "text": 10, "vertical_text": 10, "abstract": 10, "content": 10,
    "reference": 10, "reference_content": 10, "aside_text": 10, "algorithm": 10,
    "doc_title": 11,
}
DEFAULT_DROP_LABELS = {"seal", "formula_number", "number"}


def main() -> None:
    from paddleocr import LayoutDetection

    raw_coco = json.loads(TEST_ANNO_PATH.read_text(encoding="utf-8"))
    img_dir = ROOT_DIR / "datasets" / "doclaynet_test" / "processed" / "images"

    model = LayoutDetection(model_name="PP-DocLayoutV2", threshold=0.01, layout_nms=True)
    full_preds: dict[int, list[dict]] = defaultdict(list)

    images = raw_coco["images"]
    batch_size = 16
    for start in tqdm(range(0, len(images), batch_size), desc="PaddleOCR-VL (PP-DocLayoutV2) max-setting TEST"):
        chunk = images[start : start + batch_size]
        paths = [str(img_dir / im["file_name"]) for im in chunk]
        results = list(model.predict(paths, batch_size=len(paths), threshold=0.01, layout_nms=True))
        for im, res in zip(chunk, results):
            img_id = int(im["id"])
            boxes = res.get("boxes", []) if isinstance(res, dict) else getattr(res, "boxes", [])
            for b in boxes:
                lbl = str(b.get("label", "")).strip().lower()
                if lbl in DEFAULT_DROP_LABELS:
                    continue
                cid = PADDLE_TO_DOCLAYNET.get(lbl)
                if cid is None:
                    continue
                x1, y1, x2, y2 = [float(v) for v in b["coordinate"]]
                sc = float(b.get("score", 0.0))
                if x2 > x1 and y2 > y1 and sc >= 0.001:
                    full_preds[img_id].append(
                        {
                            "category_id": cid,
                            "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                            "score": round(sc, 5),
                        }
                    )

    evaluate_and_save(
        model_key="paddleocr_vl",
        full_preds_by_image=full_preds,
        f1_score_thr=0.30,
        setting_note="PaddleOCR-VL layout stage (PP-DocLayoutV2), threshold=0.01 layout_nms=True (COCO) / >=0.30 (F1/EA)",
    )


if __name__ == "__main__":
    main()
