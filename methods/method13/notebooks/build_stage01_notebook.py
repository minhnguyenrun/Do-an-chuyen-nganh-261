"""Build Stage 01 Notebook (Eval-Only Baseline): RT-DETRv2 (docling-layout-heron-101) on Val & Test."""

import json
from pathlib import Path

NB_PATH = Path(__file__).resolve().parent / "01_stage01_rtdetr_baseline.ipynb"


def md_cell(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in source.splitlines()]}


def code_cell(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [line + "\n" for line in source.splitlines()]}


cells = [
    md_cell(
        """# Method 13 — Stage 01 (Baseline Eval-Only): RT-DETRv2 (`docling-layout-heron-101`)

Mô hình **`docling-project/docling-layout-heron-101`** (RT-DETRv2 backbone ResNet-101 của IBM Research) đã được pretrain sẵn trên dữ liệu tài liệu DocLayNet/Docling, nên Stage 01 **không cần fine-tuning lại**.
Notebook này chạy **Eval-Only 1 lần (~3–5 phút)** trên 100% `Val` (`6,489` trang) và `Test` (`4,999` trang) để lưu mốc chuẩn `report/stage01_eval_results.json` cho Stage 04."""
    ),
    code_cell(
        """import sys
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(r"d:\\Semester_261\\DoAnChuyenNganh\\DO-AN-261")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from methods.method13.common import (
    VAL_ANNO, TEST_ANNO,
    VAL_IMG_640, TEST_IMG_640,
    VAL_IMG_SRC, TEST_IMG_SRC,
    REPORT_DIR, load_coco,
)
from methods.method13.models.stage01_rtdetr import Stage01RTDetrDetector
from methods.method13.rtdetr_dataset import Method13RTDetrDataset, collate_fn_rtdetr, evaluate_rtdetr_model

torch.backends.cudnn.benchmark = True
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)"""
    ),
    code_cell(
        """val_coco = load_coco(VAL_ANNO)
test_coco = load_coco(TEST_ANNO)

val_ds = Method13RTDetrDataset(val_coco, VAL_IMG_640, VAL_IMG_SRC)
test_ds = Method13RTDetrDataset(test_coco, TEST_IMG_640, TEST_IMG_SRC)

val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate_fn_rtdetr)
test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate_fn_rtdetr)

model = Stage01RTDetrDetector(freeze_backbone=True).to(device)
print("Params:", model.count_parameters())

val_final = evaluate_rtdetr_model(model, val_loader, val_coco, device, is_fusion=False, desc="Baseline Val Eval")
val_final.pop("detections", None)
test_final = evaluate_rtdetr_model(model, test_loader, test_coco, device, is_fusion=False, desc="Baseline Test Eval")
test_final.pop("detections", None)

summary = {
    "stage": "01_rtdetr_heron101_pretrained_baseline",
    "params": model.count_parameters(),
    "val": val_final,
    "test": test_final,
}
out_path = REPORT_DIR / "stage01_eval_results.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print("=== STAGE 01 (PRETRAINED RT-DETRv2 HERON-101 BASELINE) ===")
print(f"Val  -> mAP: {val_final['mAP']:.4f} | AP50: {val_final['AP50']:.4f} | Strict-F1: {val_final['f1']['strict_micro_f1']:.4f} | FPS: {val_final['fps']:.1f}")
print(f"Test -> mAP: {test_final['mAP']:.4f} | AP50: {test_final['AP50']:.4f} | Strict-F1: {test_final['f1']['strict_micro_f1']:.4f} | FPS: {test_final['fps']:.1f}")
print("Saved ->", out_path)"""
    ),
]

nb = {
    "cells": cells,
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.12.0"}},
    "nbformat": 4,
    "nbformat_minor": 5,
}
NB_PATH.parent.mkdir(parents=True, exist_ok=True)
with open(NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2, ensure_ascii=False)
print(f"Generated Eval-Only notebook: {NB_PATH}")
