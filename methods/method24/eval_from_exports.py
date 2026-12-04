"""Score Method 24 (CellGraph refiner) and its base method from their exported prediction files.

Method 24 only post-processes another method's exported predictions (which keep boxes with score >= 0.30),
so the fair comparison is base-exports vs refined-exports, both scored the same way with src/common/metrics.py.
Writes methods/method24/report/test_eval_from_exports.json and outputs/reports/dino_m20_25_extra.md.

Usage: python methods/method24/eval_from_exports.py --base-method dino_m2doc
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from methods.method23.full_train_m23 import full_metrics  # noqa: E402

KEYS = [("mAP", "mAP@[.5:.95] (exports)", False), ("AP50", "AP50", False), ("AP75", "AP75", False),
        ("AP95", "AP95", False), ("strict_micro_f1", "Strict micro-F1", False), ("strict_macro_f1", "Strict macro-F1", False),
        ("cls_accuracy", "Cls accuracy", False), ("merge_gt_rate", "Merge GT rate ↓", True),
        ("split_gt_rate", "Split GT rate ↓", True), ("missed_rate", "Missed rate ↓", True),
        ("perfect_page_rate", "Perfect-page rate", False)]


def score(method: str, gt: dict) -> dict:
    cat_names = {c["id"]: c["name"] for c in gt["categories"]}
    gt_by_image = {im["id"]: [] for im in gt["images"]}
    for a in gt["annotations"]:
        gt_by_image[a["image_id"]].append({"category_id": a["category_id"], "bbox": a["bbox"]})
    pred, coco, times = {}, [], []
    pdir = ROOT_DIR / "outputs" / "predictions" / method / "doclaynet_test"
    for im in gt["images"]:
        f = pdir / f"{im['id']}.json"
        rec = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"detections": []}
        dets = [{"category_id": d["category_id"], "bbox": d["bbox"], "score": d.get("score", 1.0)} for d in rec["detections"]]
        pred[im["id"]] = dets
        coco += [{"image_id": im["id"], **d} for d in dets]
        if rec.get("inference_time_s") is not None:
            times.append(rec["inference_time_s"])
    anns = [dict(a, iscrowd=0, area=a["bbox"][2] * a["bbox"][3]) for a in gt["annotations"]]
    gt_coco = {"images": gt["images"], "annotations": anns, "categories": gt["categories"]}
    return full_metrics(gt_coco, gt_by_image, pred, coco, times, cat_names)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-method", default="dino_m2doc")
    args = ap.parse_args()
    gt = json.loads((ROOT_DIR / "datasets/doclaynet_test/processed/annotations/test.json").read_text(encoding="utf-8"))
    base = score(args.base_method, gt)
    ref = score("method24", gt)
    out = {"base_method": args.base_method, "base": base, "method24": ref}
    rep = ROOT_DIR / "methods" / "method24" / "report"
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "test_eval_from_exports.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    st = json.loads((rep / "train_state.json").read_text(encoding="utf-8")) if (rep / "train_state.json").exists() else {}
    md = ["## M24 CellGraph-DINO (post-processing refiner, scored from exported predictions)", "",
          f"M24 re-builds the text-class blocks of `{args.base_method}`'s exported predictions (score ≥ 0.30) from "
          f"`pdf_cells` with a learned GAT; non-text boxes are kept. Both columns are scored from exported files, so "
          f"mAP here is lower than the main table (which uses all boxes ≥ 0.001)."
          + (f" GAT trained {st.get('epochs')} epochs on {st.get('train_pages')} stratified train pages "
             f"(coarse DINO signals simulated from jittered GT, since no train-split DINO predictions exist)." if st else ""),
          "", f"| Metric | {args.base_method} (exports) | M24 | Δ |", "|---|---:|---:|---:|"]
    for k, label, lower in KEYS:
        a, b = base[k], ref[k]
        md.append(f"| {label} | {a * 100:.2f} | {b * 100:.2f} | {(b - a) * 100:+.2f} |")
    md.append("")
    md.append("| Class | AP base | AP M24 | F1 base | F1 M24 |")
    md.append("|---|---:|---:|---:|---:|")
    for c in base["per_category"]:
        md.append(f"| {c} | {base['per_category'][c]['ap'] * 100:.2f} | {ref['per_category'][c]['ap'] * 100:.2f} | "
                  f"{base['per_class_f1'][c] * 100:.2f} | {ref['per_class_f1'][c] * 100:.2f} |")
    text = "\n".join(md)
    (ROOT_DIR / "outputs" / "reports" / "dino_m20_25_extra.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
