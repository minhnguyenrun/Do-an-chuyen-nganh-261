"""Unified evaluation engine for Overall Max-Setting Benchmark on DocLayNet TEST (4,999 pages).

Produces the EXACT same two report files as Methods 15-19 for every model:
  1. `benchmarks/overall_max_eval/results/<model>/test_full_eval.json`
     - Full COCO mAP@[.5:.95], AP50, AP75, AP95, AP_small, AP_medium, AP_large, per-category AP/AP50
       computed on ALL predictions with `score >= 0.001` (maxDets=100, exact official COCO protocol).
     - Strict Micro/Macro P/R/F1, Loose Micro F1, Cls-Accuracy, Merge/Split/Missed/BG/Perfect-Page
       computed at `score >= f1_score_thr` (default 0.30, matching DINO+M2Doc & Methods 15-19).
  2. `benchmarks/overall_max_eval/results/<model>/evaluation_doclaynet_test.txt`
     - Complete 176-line output of `scripts/evaluate_predictions.py --split test --loose --plot`
       (Strict/Loose per-class, 2-stage Error Analysis @0.50/0.75/0.95, Table A/B/C Confusion Matrix,
       Localization Reference `jitter_ceiling` & `equivalent_jitter_px`, Exported COCO mAP & AR).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.common.metrics import coco_map, error_analysis, evaluate  # noqa: E402

TEST_ANNO_PATH = ROOT_DIR / "datasets" / "doclaynet_test" / "processed" / "annotations" / "test.json"
RESULTS_ROOT = Path(__file__).resolve().parent / "results"


def load_test_gt() -> tuple[dict, dict, dict]:
    raw_coco = json.loads(TEST_ANNO_PATH.read_text(encoding="utf-8"))
    category_names = {c["id"]: c["name"] for c in raw_coco["categories"]}
    gt_by_image = {img["id"]: [] for img in raw_coco["images"]}
    for ann in raw_coco["annotations"]:
        gt_by_image[ann["image_id"]].append(
            {"category_id": ann["category_id"], "bbox": ann["bbox"]}
        )
    return raw_coco, gt_by_image, category_names


def _compute_ap95(raw_coco: dict, coco_preds: list[dict]) -> float:
    """Compute exact COCO AP@0.95 (matching methods/dino_common/trainer.py)."""
    import contextlib
    import io
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    if not coco_preds:
        return 0.0
    gt_copy = {
        "images": raw_coco["images"],
        "annotations": [
            {**a, "iscrowd": a.get("iscrowd", 0), "area": a.get("area", a["bbox"][2] * a["bbox"][3])}
            for a in raw_coco["annotations"]
        ],
        "categories": raw_coco["categories"],
    }
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = gt_copy
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(coco_preds)
        ev = COCOeval(coco_gt, coco_dt, iouType="bbox")
        ev.params.iouThrs = np.array([0.95])
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    val = float(ev.stats[0])
    return max(val, 0.0)


def evaluate_and_save(
    model_key: str,
    full_preds_by_image: Dict[int, List[Dict[str, Any]]],
    f1_score_thr: float = 0.30,
    setting_note: str = "",
) -> dict:
    """Evaluate raw predictions (score >= 0.001) and save all official benchmark artifacts.

    Args:
        model_key: Short identifier (e.g., `docling`, `m2doc`, `method8`, `method10`, `method12_s02`).
        full_preds_by_image: `{image_id: [{"category_id": 1..11, "bbox": [x,y,w,h], "score": float}, ...]}`
            in ORIGINAL image coordinates (`ori_shape`), containing all boxes down to `score >= 0.001`.
        f1_score_thr: Score threshold for Strict/Loose F1 & Error Analysis (default 0.30).
        setting_note: Description of max-setting configuration used.
    """
    raw_coco, gt_by_image, category_names = load_test_gt()
    valid_cat_ids = set(category_names.keys())
    all_img_ids = [img["id"] for img in raw_coco["images"]]

    # 1. Build COCO predictions (score >= 0.001, top-100 per image)
    coco_preds: list[dict] = []
    filtered_by_image: Dict[int, List[Dict[str, Any]]] = {}

    for img_id in all_img_ids:
        dets = full_preds_by_image.get(img_id, [])
        # Keep valid categories & sort by score descending
        dets_clean = [
            {
                "category_id": int(d["category_id"]),
                "bbox": [float(x) for x in d["bbox"]],
                "score": float(d["score"]),
            }
            for d in dets
            if d.get("category_id") in valid_cat_ids
            and d.get("bbox") is not None
            and float(d["bbox"][2]) > 0
            and float(d["bbox"][3]) > 0
            and float(d.get("score", 0.0)) >= 0.001
        ]
        dets_clean.sort(key=lambda x: x["score"], reverse=True)
        for d in dets_clean[:100]:
            coco_preds.append(
                {
                    "image_id": int(img_id),
                    "category_id": d["category_id"],
                    "bbox": d["bbox"],
                    "score": d["score"],
                }
            )
        filtered_by_image[img_id] = [d for d in dets_clean if d["score"] >= f1_score_thr]

    print(f"[{model_key}] Computing full COCO mAP on {len(coco_preds):,} boxes (score >= 0.001)...", flush=True)
    cm = coco_map(raw_coco, coco_preds)
    ap95 = _compute_ap95(raw_coco, coco_preds)

    print(f"[{model_key}] Computing Strict/Loose F1 & Error Analysis (score >= {f1_score_thr})...", flush=True)
    strict = evaluate(gt_by_image, filtered_by_image, category_names, iou_threshold=0.5, require_same_category=True)
    loose = evaluate(gt_by_image, filtered_by_image, category_names, iou_threshold=0.5, require_same_category=False)
    ea = error_analysis(gt_by_image, filtered_by_image, category_names, iou_threshold=0.5)

    # Macro F1 across classes with support > 0
    sup_cids = [cid for cid in category_names if strict["per_category"].get(cid, {}).get("support", 0) > 0]
    strict_macro_f1 = float(np.mean([strict["per_category"][cid]["f1"] for cid in sup_cids])) if sup_cids else 0.0

    ea_ov = ea["overall"]
    n_gt = max(ea_ov["n_gt"], 1)
    n_pred = max(ea_ov["n_pred"], 1)
    per_cat_out = {
        c["name"]: {"ap": float(c["ap"]), "ap50": float(c["ap50"])}
        for c in cm["per_category"].values()
    }
    per_cls_f1 = {
        category_names[cid]: float(strict["per_category"].get(cid, {}).get("f1", 0.0))
        for cid in sorted(category_names)
    }

    summary = {
        "model": model_key,
        "setting_note": setting_note,
        "f1_score_thr": f1_score_thr,
        "num_images": len(all_img_ids),
        "mAP": float(cm["overall"]["map"]),
        "AP50": float(cm["overall"]["map50"]),
        "AP75": float(cm["overall"]["map75"]),
        "AP95": float(ap95),
        "AP_small": float(cm["overall"]["map_small"]),
        "AP_medium": float(cm["overall"]["map_medium"]),
        "AP_large": float(cm["overall"]["map_large"]),
        "strict_micro_precision": float(strict["overall"]["precision"]),
        "strict_micro_recall": float(strict["overall"]["recall"]),
        "strict_micro_f1": float(strict["overall"]["f1"]),
        "strict_macro_f1": strict_macro_f1,
        "loose_micro_f1": float(loose["overall"]["f1"]),
        "cls_accuracy": float(ea_ov["cls_accuracy"]),
        "merge_gt_rate": float(ea_ov["merge"]["rate"]),
        "merge_box_rate": float(ea_ov["merge"]["boxes"] / n_pred),
        "split_gt_rate": float(ea_ov["split"]["rate"]),
        "split_frag_rate": float(ea_ov["split"]["fragments"] / n_pred),
        "missed_rate": float(ea_ov["gt_fates"]["missed"] / n_gt),
        "bg_rate": float(ea_ov["pred_fates"]["background"] / n_pred),
        "perfect_page_rate": float(ea_ov["pages"]["perfect_rate"]),
        "per_category": per_cat_out,
        "per_class_f1": per_cls_f1,
    }

    # Save test_full_eval.json
    res_dir = RESULTS_ROOT / model_key
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "test_full_eval.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Export filtered predictions for scripts/evaluate_predictions.py
    eval_method_name = f"maxeval_{model_key}"
    pred_dir = ROOT_DIR / "outputs" / "predictions" / eval_method_name / "doclaynet_test"
    pred_dir.mkdir(parents=True, exist_ok=True)
    for img_id in all_img_ids:
        rec = {"image_id": int(img_id), "detections": filtered_by_image[img_id]}
        (pred_dir / f"{img_id}.json").write_text(json.dumps(rec), encoding="utf-8")

    # Run official scripts/evaluate_predictions.py and capture full 176-line txt report
    print(f"[{model_key}] Running scripts/evaluate_predictions.py --method {eval_method_name} --split test --loose --plot ...", flush=True)
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT_DIR / "scripts" / "evaluate_predictions.py"),
            "--method", eval_method_name,
            "--split", "test",
            "--loose",
            "--plot",
        ],
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    (res_dir / "evaluation_doclaynet_test.txt").write_text(proc.stdout, encoding="utf-8")

    print(
        f"[{model_key}] DONE -> mAP={summary['mAP']*100:.2f}% | AP50={summary['AP50']*100:.2f}% | "
        f"AP75={summary['AP75']*100:.2f}% | AP95={summary['AP95']*100:.2f}% | "
        f"StrictF1={summary['strict_micro_f1']*100:.2f}% | Merge={summary['merge_gt_rate']*100:.2f}%",
        flush=True,
    )
    return summary


def sync_dino_common_results() -> None:
    """Copy already-evaluated max-setting results of dino_m2doc and methods 15-25 into results/."""
    for m in [
        "dino_m2doc",
        "method15", "method16", "method17", "method18", "method19",
        "method20", "method21", "method22", "method23", "method24", "method25",
    ]:
        src = ROOT_DIR / "methods" / m / "report"
        dst = RESULTS_ROOT / m
        dst.mkdir(parents=True, exist_ok=True)
        if (src / "test_full_eval.json").exists():
            shutil.copy2(src / "test_full_eval.json", dst / "test_full_eval.json")
        elif (src / "test_eval_from_exports.json").exists():
            raw = json.loads((src / "test_eval_from_exports.json").read_text(encoding="utf-8"))
            (dst / "test_full_eval.json").write_text(
                json.dumps(raw.get(m, raw), indent=2, ensure_ascii=False), encoding="utf-8"
            )
        if (src / "evaluation_doclaynet_test.txt").exists():
            shutil.copy2(src / "evaluation_doclaynet_test.txt", dst / "evaluation_doclaynet_test.txt")
    print("[eval_engine] Synced dino_m2doc + method15..25 official max-setting results.")


if __name__ == "__main__":
    sync_dino_common_results()
