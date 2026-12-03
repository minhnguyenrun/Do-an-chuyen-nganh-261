"""Generate full-protocol Jupyter Notebooks (.ipynb) for Methods 15-19 (Single-Page DINO).

Strictly enforces:
- 100% FULL datasets by default (`train` 69,375 | `valid` 6,489 | `test` 4,999) — no silent skipping.
- Full `EpochTracker` per epoch (tqdm + CSV + JSON + JSONL + TensorBoard + Pandas summary table).
- Exact official project metrics via `src/common/metrics.py` on original image coordinates:
  COCO mAP/AP50/AP75/AP95/AP_S/M/L + Strict/Loose F1 + Error Analysis (Merge/Split/Missed/Perfect-Page).
- Strict 3-split separation: Train -> Full Valid Selection -> Full Locked Test Report.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parents[2]


def md_cell(text: str) -> Dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


def code_cell(code: str) -> Dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip().splitlines()],
    }


def build_notebook_spec(
    method_id: str,
    title: str,
    subtitle: str,
    overview_bullets: str,
    extra_pip: str,
    extra_config: str,
    dataset_kwargs: str,
    model_import: str,
    model_build_train: str,
    model_build_eval: str,
    infer_extra_kwargs: str = "",
    train_extra_kwargs: str = "",
    default_img_size: int = 1025,
    default_epochs: int = 6,
) -> Dict[str, Any]:
    cells: List[Dict[str, Any]] = [
        md_cell(
            f"""# {title} — {subtitle}

Notebook triển khai **{title}** (100% đơn trang, **không dùng Book-Context**), phát triển trực tiếp từ `DINO_w_M2Doc` (`dino_m2doc_r50.pth`).

### Điểm nổi bật kiến trúc
{overview_bullets}

### Cam kết chuẩn đánh giá đồ án (Full 3-Split Protocol)
- **Full Data 100%**: Train trên toàn bộ tập `train` (69,375 trang), chọn `best.pth` trên toàn bộ tập `valid` (6,489 trang), báo cáo cuối cùng trên toàn bộ tập `test` (4,999 trang) — **không skip mẫu, không leak test**.
- **EpochTracker đầy đủ từng epoch**: Thanh tiến độ `tqdm` (loss + VRAM), lưu `epoch_metrics.csv`, `train_history.json`, `step_logs.jsonl`, `tb_logs/` (TensorBoard), checkpoint từng epoch `epoch_<E>.pth`, `last.pth`, `best.pth`.
- **Metric chuẩn xác 100% khớp `src/common/metrics.py` & `benchmark_summary_4999.json`**: tính trên tọa độ ảnh gốc (`ori_shape`), gồm `mAP@[.50:.95]`, `AP50`, `AP75`, `AP95`, `AP_S/M/L`, `Strict Micro/Macro F1`, `Loose Micro F1`, `Cls Accuracy`, `Merge/Split/Missed/BG/Perfect-Page Rate`, và `Per-Class AP/F1`."""
        ),
        code_cell(
            f"""# 1. Tự động nhận diện Local / Google Colab & cài đặt thư viện tracker
import os
import sys
from pathlib import Path

IN_COLAB = False
try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    CANDIDATES = [
        Path('/content/DO-AN-261'),
        Path('/content/drive/MyDrive/DO-AN-261'),
        Path('/content/drive/MyDrive/DO_AN_261/DO-AN-261'),
    ]
    ROOT_DIR = next((p for p in CANDIDATES if (p / 'methods' / 'dino_common').exists()), Path.cwd())
    OUTPUT_DIR = Path('/content/drive/MyDrive/DO_AN_261/{method_id}')
    os.system('pip install -q mmengine transformers datasets pycocotools gdown tqdm pandas tensorboard {extra_pip}')
else:
    cwd = Path.cwd().resolve()
    ROOT_DIR = next((p for p in [cwd, *cwd.parents] if (p / 'methods' / 'dino_common').exists()), cwd)
    OUTPUT_DIR = ROOT_DIR / 'methods' / '{method_id}'

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

(OUTPUT_DIR / 'weights').mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / 'report').mkdir(parents=True, exist_ok=True)

print(f'IN_COLAB   : {{IN_COLAB}}')
print(f'ROOT_DIR   : {{ROOT_DIR}}')
print(f'OUTPUT_DIR : {{OUTPUT_DIR}}')"""
        ),
        code_cell(
            f"""# 2. Cấu hình thí nghiệm (MẶC ĐỊNH 100% FULL TRAIN / FULL VALID / FULL TEST — KHÔNG SKIP)
import torch

# Nguồn dữ liệu: 'local' (datasets/doclaynet*) hoặc 'hf' (docling-project/DocLayNet-v1.2 trên Colab)
DATA_SOURCE = 'hf' if IN_COLAB else 'local'

# BẮT BUỘC đặt None để huấn luyện & đánh giá trên 100% đầy đủ 3 tập:
#   train = 69,375 trang | valid = 6,489 trang | test = 4,999 trang
MAX_TRAIN_SAMPLES = None
MAX_VAL_SAMPLES = None
MAX_TEST_SAMPLES = None

IMG_SIZE = {default_img_size}
EPOCHS = {default_epochs}
FREEZE_BACKBONE = False
USE_OCR = True
RESUME = True
SAVE_EVERY_EPOCH = True

# 3-tier Differential Learning Rates
LR_BACKBONE = 1e-5
LR_TRANSFORMER = 5e-5
LR_NEW = 2e-4
WEIGHT_DECAY = 1e-4

# Ngưỡng chuẩn khớp protocol DINO+M2Doc: COCO mAP dùng 0.001, Strict/Loose F1 & Error Analysis dùng 0.30
F1_SCORE_THRESHOLD = 0.30
NUM_WORKERS = 2 if IN_COLAB else 0

{extra_config}

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
TOTAL_VRAM_GB = (torch.cuda.get_device_properties(0).total_memory / 1e9) if DEVICE.type == 'cuda' else 0.0

if TOTAL_VRAM_GB >= 35.0:       # A100 40GB/80GB
    BATCH_SIZE, GRAD_ACCUM = 4, 2
elif TOTAL_VRAM_GB >= 20.0:     # L4 24GB
    BATCH_SIZE, GRAD_ACCUM = 2, 4
else:                           # T4 15GB / Laptop 8GB / CPU
    BATCH_SIZE, GRAD_ACCUM = 1, 8

print(f'Device: {{DEVICE}} ({{TOTAL_VRAM_GB:.1f}} GB VRAM) | DATA_SOURCE={{DATA_SOURCE}}')
print(f'FULL SPLITS: train={{MAX_TRAIN_SAMPLES or "100%"}} | val={{MAX_VAL_SAMPLES or "100%"}} | test={{MAX_TEST_SAMPLES or "100%"}}')
print(f'BS={{BATCH_SIZE}} x GRAD_ACCUM={{GRAD_ACCUM}} | IMG_SIZE={{IMG_SIZE}} | EPOCHS={{EPOCHS}}')"""
        ),
        code_cell(
            f"""# 3. Nạp ĐẦY ĐỦ 3 tập dữ liệu đơn trang: Train, Valid, Test (Zero Book-Context)
from torch.utils.data import DataLoader
from methods.dino_common.doclaynet_dataset import SinglePageDocLayNetDataset, dino_collate_fn

train_ds = SinglePageDocLayNetDataset(
    split='train',
    source=DATA_SOURCE,
    img_size=(IMG_SIZE, IMG_SIZE),
    max_samples=MAX_TRAIN_SAMPLES,
    use_ocr=USE_OCR,
    augment=True,{dataset_kwargs}
)
val_ds = SinglePageDocLayNetDataset(
    split='valid',
    source=DATA_SOURCE,
    img_size=(IMG_SIZE, IMG_SIZE),
    max_samples=MAX_VAL_SAMPLES,
    use_ocr=USE_OCR,
    augment=False,{dataset_kwargs}
)
test_ds = SinglePageDocLayNetDataset(
    split='test',
    source=DATA_SOURCE,
    img_size=(IMG_SIZE, IMG_SIZE),
    max_samples=MAX_TEST_SAMPLES,
    use_ocr=USE_OCR,
    augment=False,{dataset_kwargs}
)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, collate_fn=dino_collate_fn)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, collate_fn=dino_collate_fn)
test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=NUM_WORKERS, collate_fn=dino_collate_fn)

print(f'FULL Train : {{len(train_ds):,}} pages ({{len(train_loader):,}} batches)')
print(f'FULL Valid : {{len(val_ds):,}} pages ({{len(val_loader):,}} batches)')
print(f'FULL Test  : {{len(test_ds):,}} pages ({{len(test_loader):,}} batches)')
assert len(train_ds) > 0 and len(val_ds) > 0 and len(test_ds) > 0, 'Dataset split không được rỗng!'"""
        ),
        code_cell(
            f"""# 4. Khởi tạo mô hình {title} từ trọng số pretrained dino_m2doc_r50.pth
from methods.dino_common.dino_loader import build_differential_param_groups
{model_import}

model = {model_build_train}

total_params = sum(p.numel() for p in model.parameters()) / 1e6
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
groups = build_differential_param_groups(model, LR_BACKBONE, LR_TRANSFORMER, LR_NEW, WEIGHT_DECAY)
print(f'[{title}] Total: {{total_params:.2f}}M | Trainable: {{trainable_params:.2f}}M')
for g in groups:
    n_p = sum(p.numel() for p in g['params']) / 1e6
    print(f"  - Group '{{g['name']}}': {{n_p:.2f}}M params @ LR={{g['lr']:.1e}}")"""
        ),
        code_cell(
            f"""# 5. Huấn luyện Full Train + Đánh giá Full Valid sau MỖI epoch với EpochTracker
from methods.dino_common.trainer import train_dino_method

train_result = train_dino_method(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    output_dir=OUTPUT_DIR,
    epochs=EPOCHS,
    lr_backbone=LR_BACKBONE,
    lr_transformer=LR_TRANSFORMER,
    lr_new=LR_NEW,
    weight_decay=WEIGHT_DECAY,
    grad_accum=GRAD_ACCUM,
    device=DEVICE,
    resume=RESUME,
    log_interval=50,
    eval_score_thr=F1_SCORE_THRESHOLD,
    save_every_epoch=SAVE_EVERY_EPOCH,{train_extra_kwargs}
)
print(f"Hoàn tất huấn luyện {{EPOCHS}} epochs! Best Full-Val mAP = {{train_result['best_map']:.4f}}")"""
        ),
        code_cell(
            f"""# 6. Bảng theo dõi từng Epoch (EpochTracker CSV) & Biểu đồ toàn diện
import json
import pandas as pd
import matplotlib.pyplot as plt

csv_path = OUTPUT_DIR / 'report' / 'epoch_metrics.csv'
df_epochs = pd.read_csv(csv_path)
display(df_epochs)

fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
axes[0].plot(df_epochs['epoch'], df_epochs['train_loss'], marker='o', lw=2, color='#d62728')
axes[0].set_title('{title} — Train Loss')
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss'); axes[0].grid(True, alpha=0.3)

axes[1].plot(df_epochs['epoch'], df_epochs['val_mAP']*100, marker='o', lw=2, label='mAP@[.50:.95]')
axes[1].plot(df_epochs['epoch'], df_epochs['val_AP50']*100, marker='s', lw=2, label='AP50')
axes[1].plot(df_epochs['epoch'], df_epochs['val_AP75']*100, marker='^', lw=2, label='AP75')
axes[1].plot(df_epochs['epoch'], df_epochs['val_AP95']*100, marker='d', lw=2, label='AP95')
axes[1].axhline(78.66, color='gray', ls='--', alpha=0.7, label='DINO+M2Doc Test mAP (78.66%)')
axes[1].set_title('{title} — Full Val COCO AP (%)')
axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('%'); axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.3)

axes[2].plot(df_epochs['epoch'], df_epochs['val_strict_micro_f1']*100, marker='o', lw=2, label='Strict Micro-F1')
axes[2].plot(df_epochs['epoch'], df_epochs['val_loose_micro_f1']*100, marker='s', lw=2, label='Loose Micro-F1')
axes[2].plot(df_epochs['epoch'], df_epochs['val_merge_gt_rate']*100, marker='x', lw=2, label='Merge GT Rate (%)')
axes[2].set_title('{title} — Full Val F1 & Merge Rate (%)')
axes[2].set_xlabel('Epoch'); axes[2].set_ylabel('%'); axes[2].legend(fontsize=8); axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'report' / '{method_id}_epoch_tracker_charts.png', dpi=150)
plt.show()"""
        ),
        code_cell(
            f"""# 7. Đánh giá ĐẦY ĐỦ trên 100% tập VALID (Chọn mô hình & kiểm tra chi tiết 11 lớp)
import subprocess
from methods.dino_common.trainer import run_inference_and_export
from src.common.splits import resolve as resolve_split

best_ckpt = OUTPUT_DIR / 'weights' / 'best.pth'
assert best_ckpt.exists(), f'Chưa tìm thấy checkpoint tốt nhất: {{best_ckpt}}'

eval_model = {model_build_eval}
ckpt = torch.load(str(best_ckpt), map_location='cpu', weights_only=False)
eval_model.load_state_dict(ckpt.get('model_state_dict', ckpt), strict=False)
eval_model.to(DEVICE)
print(f"Loaded best.pth from Epoch {{ckpt.get('epoch', '?')}} (Val mAP={{ckpt.get('best_map', 0.0):.4f}})")

val_split_info = resolve_split('valid')
val_eval_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=dino_collate_fn)
val_pred_dir, val_full_metrics = run_inference_and_export(
    model=eval_model,
    loader=val_eval_loader,
    method_name='{method_id}',
    dataset_name=val_split_info.dataset,
    device=DEVICE,
    f1_score_thr=F1_SCORE_THRESHOLD,
    save_report_path=OUTPUT_DIR / 'report' / 'valid_full_eval.json',{infer_extra_kwargs}
)

if DATA_SOURCE == 'local':
    subprocess.run([
        sys.executable, str(ROOT_DIR / 'scripts' / 'evaluate_predictions.py'),
        '--method', '{method_id}', '--split', 'valid', '--loose',
    ], check=False)"""
        ),
        code_cell(
            f"""# 8. Đánh giá CUỐI CÙNG trên 100% tập TEST (4,999 trang) & Đối chiếu DINO+M2Doc Baseline
test_split_info = resolve_split('test')
test_pred_dir, test_full_metrics = run_inference_and_export(
    model=eval_model,
    loader=test_loader,
    method_name='{method_id}',
    dataset_name=test_split_info.dataset,
    device=DEVICE,
    f1_score_thr=F1_SCORE_THRESHOLD,
    save_report_path=OUTPUT_DIR / 'report' / 'test_full_eval.json',{infer_extra_kwargs}
)

if DATA_SOURCE == 'local':
    subprocess.run([
        sys.executable, str(ROOT_DIR / 'scripts' / 'evaluate_predictions.py'),
        '--method', '{method_id}', '--split', 'test', '--loose',
    ], check=False)

# Bảng đối chiếu trực tiếp với DINO + M2Doc gốc trên 4,999 trang test
baseline_dino = {{
    'mAP': 0.7866, 'AP50': 0.8839, 'AP75': 0.8669, 'AP95': 0.3207,
    'AP_small': 0.5712, 'strict_micro_f1': 0.9080, 'strict_macro_f1': 0.8903,
    'loose_micro_f1': 0.9343, 'merge_gt_rate': 0.0462, 'perfect_page_rate': 0.4859,
}}
rows = []
for k, bval in baseline_dino.items():
    mval = float(test_full_metrics.get(k, 0.0))
    rows.append({{
        'Metric': k,
        'DINO + M2Doc (Baseline)': round(bval * 100, 2),
        '{title}': round(mval * 100, 2),
        'Delta (%)': round((mval - bval) * 100, 2),
    }})
display(pd.DataFrame(rows))

# Bảng Per-Class AP & F1 trên 100% tập Test
per_cls_rows = []
for cname, cdict in test_full_metrics.get('per_category', {{}}).items():
    per_cls_rows.append({{
        'Class': cname,
        'AP@[.50:.95] (%)': round(cdict['ap'] * 100, 2),
        'AP50 (%)': round(cdict['ap50'] * 100, 2),
        'Strict F1 (%)': round(test_full_metrics.get('per_class_f1', {{}}).get(cname, 0.0) * 100, 2),
    }})
display(pd.DataFrame(per_cls_rows))"""
        ),
        code_cell(
            f"""# 9. Trực quan hóa đối chiếu Ground Truth vs Dự đoán trên trang Test mẫu
import numpy as np
import matplotlib.patches as patches
from methods.dino_common import DOCLAYNET_CLASSES

eval_model.eval()
colors = plt.cm.tab20(np.linspace(0, 1, len(DOCLAYNET_CLASSES)))

for idx in range(min(3, len(test_ds))):
    sample = test_ds[idx]
    img_rgb = sample['input'].permute(1, 2, 0).numpy().astype(np.uint8)[:, :, ::-1]
    ds = sample['data_sample']

    batch = {{'inputs': [sample['input'].to(DEVICE)], 'data_samples': [ds.to(DEVICE)]}}
    if hasattr(ds, 'text_instances') and 'text_bboxes' in ds.text_instances:
        batch['data_samples'][0].text_instances['text_bboxes'] = ds.text_instances['text_bboxes'].to(DEVICE)
    if hasattr(ds, 'typo_grid'):
        batch['data_samples'][0].typo_grid = ds.typo_grid.to(DEVICE)
    if hasattr(ds, 'ocr_proposals'):
        batch['data_samples'][0].ocr_proposals = ds.ocr_proposals.to(DEVICE)

    with torch.no_grad():
        prepped = eval_model.data_preprocessor(batch, training=False)
        res = eval_model.predict(prepped['inputs'], prepped['data_samples'], rescale=False)[0]

    fig, axes = plt.subplots(1, 2, figsize=(14, 9))
    axes[0].imshow(img_rgb)
    axes[0].set_title(f"Ground Truth (Test img_id={{ds.metainfo['img_id']}})")
    for b, l in zip(ds.gt_instances.bboxes.cpu().numpy(), ds.gt_instances.labels.cpu().numpy()):
        c = colors[int(l) % len(colors)]
        axes[0].add_patch(patches.Rectangle((b[0], b[1]), b[2]-b[0], b[3]-b[1], lw=1.8, ec=c, fc='none'))
        axes[0].text(b[0], max(b[1]-4, 0), DOCLAYNET_CLASSES[int(l)], color='white', fontsize=7,
                     bbox=dict(facecolor=c, alpha=0.8, pad=1, edgecolor='none'))
    axes[0].axis('off')

    axes[1].imshow(img_rgb)
    axes[1].set_title(f"{title} Prediction (thr={{F1_SCORE_THRESHOLD}})")
    for b, s, l in zip(res.pred_instances.bboxes.cpu().numpy(), res.pred_instances.scores.cpu().numpy(), res.pred_instances.labels.cpu().numpy()):
        if s < F1_SCORE_THRESHOLD:
            continue
        c = colors[int(l) % len(colors)]
        axes[1].add_patch(patches.Rectangle((b[0], b[1]), b[2]-b[0], b[3]-b[1], lw=1.8, ec=c, fc='none'))
        axes[1].text(b[0], max(b[1]-4, 0), f"{{DOCLAYNET_CLASSES[int(l)]}} {{s:.2f}}", color='white', fontsize=7,
                     bbox=dict(facecolor=c, alpha=0.8, pad=1, edgecolor='none'))
    axes[1].axis('off')
    plt.tight_layout()
    plt.show()"""
        ),
    ]

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


SPECS = [
    dict(
        method_id="method15",
        nb_name="method15_relation_dino.ipynb",
        title="Method 15 — Relation-DINO",
        subtitle="2D Geometric Relation Self-Attention (Single-Page)",
        overview_bullets=(
            "- Tính 8 đặc trưng hình học cặp `(dx/w, dy/h, log|dx|, log|dy|, log(dw), log(dh), IoU, Contain)` giữa toàn bộ 900 reference boxes tại từng tầng Decoder.\n"
            "- Chiếu qua MLP khởi tạo bằng 0 (`zero-init`) thành Attention Bias `[B * num_heads, N, N]`.\n"
            "- Mục tiêu: giảm mạnh `merge_gt_rate` (4.62% ở DINO gốc) và cải thiện cặp `Caption ↔ Picture/Table`, `Footnote`, `Title`."
        ),
        extra_pip="",
        extra_config="NUM_HEADS = 8\nREL_HIDDEN_DIM = 64",
        dataset_kwargs="",
        model_import="from methods.method15.models.relation_dino import build_relation_dino",
        model_build_train=(
            "build_relation_dino(\n"
            "    device=DEVICE,\n"
            "    load_pretrained=True,\n"
            "    freeze_backbone=FREEZE_BACKBONE,\n"
            "    num_heads=NUM_HEADS,\n"
            "    hidden_dim=REL_HIDDEN_DIM,\n"
            ")"
        ),
        model_build_eval=(
            "build_relation_dino(\n"
            "    device=DEVICE,\n"
            "    load_pretrained=False,\n"
            "    auto_download=False,\n"
            "    num_heads=NUM_HEADS,\n"
            "    hidden_dim=REL_HIDDEN_DIM,\n"
            ")"
        ),
    ),
    dict(
        method_id="method16",
        nb_name="method16_align_dino.ipynb",
        title="Method 16 — Align-DINO",
        subtitle="IoU-Aware VFL + Hybrid One-to-Many + Merge/Split Suppression",
        overview_bullets=(
            "- **IoU-Aware Varifocal Loss**: đồng bộ `cls_score` với `IoU` thực của box dự đoán.\n"
            "- **Hybrid One-to-Many Matching (`k=4`)**: tăng mật độ gradient cho các lớp nhỏ/hiếm (`Footnote`, `Caption`, `Title`).\n"
            "- **Document Merge/Split Suppression**: sinh bẫy gộp/tách tổng hợp ngay trên trang để phạt hộp gộp/tách sai (**0 ms overhead khi inference**)."
        ),
        extra_pip="",
        extra_config="K_ONE2MANY = 4",
        dataset_kwargs="",
        model_import="from methods.method16.models.align_dino import build_align_dino",
        model_build_train=(
            "build_align_dino(\n"
            "    device=DEVICE,\n"
            "    load_pretrained=True,\n"
            "    freeze_backbone=FREEZE_BACKBONE,\n"
            "    k_one2many=K_ONE2MANY,\n"
            ")"
        ),
        model_build_eval=(
            "build_align_dino(\n"
            "    device=DEVICE,\n"
            "    load_pretrained=False,\n"
            "    auto_download=False,\n"
            "    k_one2many=K_ONE2MANY,\n"
            ")"
        ),
    ),
    dict(
        method_id="method17",
        nb_name="method17_typo_ocr_dino.ipynb",
        title="Method 17 — TypoOCR-DINO",
        subtitle="8-ch Typography Grid + OCR-Guided Queries + Cell-Snapped Boundary",
        overview_bullets=(
            "- **8-ch Typography Grid Sidecar CNN**: mã hóa cỡ chữ tương đối, mật độ chữ, căn lề, khoảng cách dòng (`zero-gate` vào 4 tầng neck).\n"
            "- **OCR-Cluster Guided Query Injection**: gom cụm `pdf_cells` nội trang thành tối đa 64 đề xuất tiêm vào Decoder queries.\n"
            "- **Cell-Snapped Boundary Alignment**: phạt Smooth-L1 theo bao lồi `pdf_cells` + `APPLY_CELL_SNAP=True` khi eval/inference để đẩy mạnh `AP95`."
        ),
        extra_pip="",
        extra_config="MAX_OCR_QUERIES = 64\nENABLE_CELL_SNAP_LOSS = True\nAPPLY_CELL_SNAP = True",
        dataset_kwargs="\n    compute_typo_grid=True,\n    compute_ocr_proposals=True,\n    max_ocr_proposals=MAX_OCR_QUERIES,",
        model_import="from methods.method17.models.typo_ocr_dino import build_typo_ocr_dino",
        model_build_train=(
            "build_typo_ocr_dino(\n"
            "    device=DEVICE,\n"
            "    load_pretrained=True,\n"
            "    freeze_backbone=FREEZE_BACKBONE,\n"
            "    max_ocr_queries=MAX_OCR_QUERIES,\n"
            "    enable_cell_snap_loss=ENABLE_CELL_SNAP_LOSS,\n"
            ")"
        ),
        model_build_eval=(
            "build_typo_ocr_dino(\n"
            "    device=DEVICE,\n"
            "    load_pretrained=False,\n"
            "    auto_download=False,\n"
            "    max_ocr_queries=MAX_OCR_QUERIES,\n"
            "    enable_cell_snap_loss=False,\n"
            ")"
        ),
        infer_extra_kwargs="\n    apply_cell_snap=APPLY_CELL_SNAP,",
        train_extra_kwargs="\n    apply_cell_snap_eval=APPLY_CELL_SNAP,",
    ),
    dict(
        method_id="method18",
        nb_name="method18_hires5s_dino.ipynb",
        title="Method 18 — HiRes5S-DINO",
        subtitle="5-Scale High-Resolution P2 (Stride-4) + Modern Backbone Option",
        overview_bullets=(
            "- **5-Scale Feature Pyramid (`P2–P6`, stride 4→64)**: khôi phục độ phân giải cao cho `Footnote`, `Page-footer`, `Formula`, `Caption`.\n"
            "- **4→5 Scale Weight Surgery**: chuyển 100% trọng số `dino_m2doc_r50.pth` sang 4 tầng cũ và `zero-init` tầng `P2` mới.\n"
            "- Hỗ trợ đổi `BACKBONE_MODE = 'timm_5scale'` để dùng `ConvNeXt-Small` / `Swin-Base` thuần thị giác (bỏ mBERT)."
        ),
        extra_pip="timm",
        extra_config=(
            "BACKBONE_MODE = 'resnet50_5scale'  # Hoặc 'timm_5scale' (pure vision, không mBERT)\n"
            "TIMM_BACKBONE = 'convnext_small.fb_in22k_ft_in1k_384'\n"
            "USE_OCR = (BACKBONE_MODE == 'resnet50_5scale')"
        ),
        dataset_kwargs="",
        model_import="from methods.method18.models.hires5s_dino import build_hires5s_dino",
        model_build_train=(
            "build_hires5s_dino(\n"
            "    backbone_mode=BACKBONE_MODE,\n"
            "    timm_backbone_name=TIMM_BACKBONE,\n"
            "    device=DEVICE,\n"
            "    load_pretrained=True,\n"
            "    freeze_backbone=FREEZE_BACKBONE,\n"
            ")"
        ),
        model_build_eval=(
            "build_hires5s_dino(\n"
            "    backbone_mode=BACKBONE_MODE,\n"
            "    timm_backbone_name=TIMM_BACKBONE,\n"
            "    device=DEVICE,\n"
            "    load_pretrained=False,\n"
            "    auto_download=False,\n"
            ")"
        ),
        default_img_size=896,
        default_epochs=8,
    ),
    dict(
        method_id="method19",
        nb_name="method19_struct_rel_dino.ipynb",
        title="Method 19 — StructRel-DINO",
        subtitle="Multi-Task Layout Detection + Intra-Page Structural Relations",
        overview_bullets=(
            "- **Multi-Task Head (`IntraPageStructRelationHead`)**: dự đoán đồng thời 4 quan hệ cấu trúc nội trang (`No-Relation`, `Caption-Of`, `Section-Parent`, `Reading-Next`) từ 900 final queries.\n"
            "- Nhãn quan hệ được suy ra tự động từ GT đơn trang DocLayNet (không cần gán nhãn thêm, **0 ms overhead khi inference**).\n"
            "- Đặt `WITH_GEO_BIAS = True` để kết hợp thêm 2D Geometric Relation Bias của Method 15."
        ),
        extra_pip="",
        extra_config="WITH_GEO_BIAS = True\nREL_LOSS_WEIGHT = 0.5",
        dataset_kwargs="",
        model_import="from methods.method19.models.struct_rel_dino import build_struct_rel_dino",
        model_build_train=(
            "build_struct_rel_dino(\n"
            "    device=DEVICE,\n"
            "    load_pretrained=True,\n"
            "    freeze_backbone=FREEZE_BACKBONE,\n"
            "    with_geo_bias=WITH_GEO_BIAS,\n"
            "    rel_loss_weight=REL_LOSS_WEIGHT,\n"
            ")"
        ),
        model_build_eval=(
            "build_struct_rel_dino(\n"
            "    device=DEVICE,\n"
            "    load_pretrained=False,\n"
            "    auto_download=False,\n"
            "    with_geo_bias=WITH_GEO_BIAS,\n"
            "    rel_loss_weight=REL_LOSS_WEIGHT,\n"
            ")"
        ),
    ),
]


def main() -> None:
    for spec in SPECS:
        nb_name = spec.pop("nb_name")
        method_id = spec["method_id"]
        nb_dir = ROOT_DIR / "methods" / method_id / "notebooks"
        nb_dir.mkdir(parents=True, exist_ok=True)
        nb_path = nb_dir / nb_name
        nb_json = build_notebook_spec(**spec)
        with open(nb_path, "w", encoding="utf-8") as f:
            json.dump(nb_json, f, indent=1, ensure_ascii=False)
        print(f"Generated: {nb_path} ({len(nb_json['cells'])} cells)")


if __name__ == "__main__":
    main()
