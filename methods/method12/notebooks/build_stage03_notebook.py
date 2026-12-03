"""Build Stage 03 Notebook: 03.1 (DINO+M2Doc 3-5 pages/book) + 03.2 (YOLOv26 Noise Adaptation)."""

import json
from pathlib import Path

NB_PATH = Path(__file__).resolve().parent / "03_stage03_dino_anchors_and_adapt.ipynb"


def md_cell(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in source.splitlines()]}


def code_cell(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [line + "\n" for line in source.splitlines()]}


cells = [
    md_cell(
        """# Method 12 — Stage 03 (03.1 & 03.2): DINO+M2Doc Anchors & Noise Adaptation (YOLOv26)

- **Stage 03.1:** Chạy `DINO + M2Doc` trên **3–5 trang/sách** của tập `train` rồi lưu cache (`dino_anchors_train.pt`).
  - Chuẩn bị dữ liệu: `python methods/method12/prepare_stage03_train_data.py --phase meta` rồi `--phase anchors` (train.json đầy đủ 69,375 trang, pdf_cells, và chỉ ảnh của các anchor pages; ảnh lấy từ HF dataset-viewer dạng JPEG 1025x1025 vì parquet không cho đọc lẻ từng ảnh. Kiểm tra trên 60 trang test: PNG vs JPEG cho Strict F1@0.5 0.924 vs 0.926, mAP 0.850 vs 0.839).
- **Stage 03.2:** Nạp checkpoint `weights/best_stage02.pt`, fine-tuning tiếp trên **Book-Context nhiễu thực tế từ DINO+M2Doc** trong 3 epochs, lưu **`weights/best_stage03_2.pt`**."""
    ),
    code_cell(
        """try:
    import pyarrow.dataset  # noqa: F401 - must be imported before torch/cv2 on Windows
    import pyarrow.parquet  # noqa: F401
except ImportError:
    pass

import sys
import json
import time
import random
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

REPO_ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "methods" / "method12").is_dir())
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from methods.method12.common import (
    TRAIN_ANNO, TRAIN_IMG_640, TRAIN_IMG_SRC, REPORT_DIR,
    CACHE_DIR, WEIGHTS_DIR, load_coco, select_anchor_pages, coco_eval, compute_strict_loose_f1,
)
from methods.method12.dino_anchor_runner import run_dino_m2doc_on_anchors

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.benchmark = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
STAGE02_CKPT = WEIGHTS_DIR / "best_stage02.pt"
DINO_TRAIN_CACHE = CACHE_DIR / "dino_anchors_train.pt"

BATCH_SIZE = 8
EPOCHS_ADAPT = 3
LR_DETECTOR = 1e-5
LR_FUSION = 5e-5
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 2
print(f"REPO_ROOT={REPO_ROOT} | device={device} | {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}")"""
    ),
    code_cell(
        """# === STAGE 03.1: DINO + M2Doc trên 3-5 trang/sách của tập Train ===
# Dữ liệu cần: train.json + PNG của anchor pages + pdf_cells -> methods/method12/prepare_stage03_train_data.py
train_coco = load_coco(TRAIN_ANNO)
train_anchors_ids = select_anchor_pages(train_coco["images"], min_pages=3, max_pages=5, ratio=0.10, seed=SEED)
train_anchor_set = {pid for pids in train_anchors_ids.values() for pid in pids}
print(f"[Stage 03.1] Train: {len(train_coco['images']):,} pages | Anchor pages: {len(train_anchor_set):,} across {len(train_anchors_ids):,} books.")

t0 = time.time()
if DINO_TRAIN_CACHE.exists():
    _cache = torch.load(DINO_TRAIN_CACHE, weights_only=False)
    train_dino_anchors, train_anchor_dets = _cache["book_anchors"], _cache["raw_coco_dets"]
    print(f"[Stage 03.1] Loaded cached DINO+M2Doc anchors: {len(train_dino_anchors):,} books.")
else:
    train_dino_anchors, train_anchor_dets = run_dino_m2doc_on_anchors(
        coco=train_coco,
        anchors_by_book=train_anchors_ids,
        dataset_name="doclaynet",
        img_raw_dir=TRAIN_IMG_SRC,
        img_640_dir=TRAIN_IMG_640,
        device=str(device),
        score_thresh=0.35,
        save_cache_path=DINO_TRAIN_CACHE,
    )
print(f"[Stage 03.1] {len(train_anchor_dets):,} anchor boxes on {sum(len(v) for v in train_dino_anchors.values()):,} pages ({(time.time() - t0) / 60:.1f} min)")"""
    ),
    code_cell(
        """# === STAGE 03.1: Chất lượng anchor DINO+M2Doc so với GT (chỉ trên các anchor pages) ===
anchor_gt = {
    "images": [im for im in train_coco["images"] if im["id"] in train_anchor_set],
    "annotations": [a for a in train_coco["annotations"] if a["image_id"] in train_anchor_set],
    "categories": train_coco["categories"],
}
f1_res = compute_strict_loose_f1(train_anchor_dets, anchor_gt, score_thresh=0.35, iou_thresh=0.50)
map_res = coco_eval(train_anchor_dets, anchor_gt)
n_books_by_k = {}
for pids in train_anchors_ids.values():
    n_books_by_k[len(pids)] = n_books_by_k.get(len(pids), 0) + 1

print(f"Strict F1@0.5 micro={f1_res['strict_micro_f1']:.4f} macro={f1_res['strict_macro_f1']:.4f} | Loose F1={f1_res['loose_micro_f1']:.4f}")
print(f"COCO mAP={map_res['map']:.4f} mAP50={map_res['map50']:.4f} mAP75={map_res['map75']:.4f}")
print(f"{'Class':<16}{'P':>8}{'R':>8}{'F1':>8}{'AP':>8}{'AP50':>8}")
for name, r in f1_res["per_class"].items():
    pc = map_res["per_category"].get(name, {})
    print(f"{name:<16}{r['precision']:>8.4f}{r['recall']:>8.4f}{r['f1']:>8.4f}{pc.get('ap', 0):>8.4f}{pc.get('ap50', 0):>8.4f}")

stage03_1_report = {
    "stage": "03.1",
    "detector": "DINO-4scale w/ M2Doc R50 (dino_m2doc_r50.pth), PDF-cell text",
    "split": "doclaynet train",
    "n_train_pages": len(train_coco["images"]),
    "n_books": len(train_anchors_ids),
    "n_anchor_pages": len(train_anchor_set),
    "anchors_per_book_hist": dict(sorted(n_books_by_k.items())),
    "n_anchor_boxes": len(train_anchor_dets),
    "score_thresh": 0.35,
    "image_source": "anchor pages: HF dataset-viewer 1025x1025 JPEG (prepare_stage03_train_data.py); PNG vs JPEG on 60 test pages: Strict F1 0.924 vs 0.926, mAP 0.850 vs 0.839",
    "ocr_source": "DocLayNet pdf_cells (datasets/doclaynet/raw/data/.pdf_cells_cache_train.pkl)",
    "cache_path": str(DINO_TRAIN_CACHE),
    "f1": f1_res,
    "coco": map_res,
}
out_json = REPORT_DIR / "stage03_1_dino_anchors_train.json"
out_json.write_text(json.dumps(stage03_1_report, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Saved -> {out_json}")"""
    ),
    code_cell(
        """# === STAGE 03.2: Fine-tuning thích nghi nhiễu DINO+M2Doc ===
from torch.utils.data import DataLoader
from methods.method12.models.stage01_yolo import gpu_photometric_augment
from methods.method12.models.stage02_yolo_fusion import Stage02YOLOFusionDetector
from methods.method12.yolo_dataset import Method12YOLOFusionDataset, collate_fn_yolo_fusion, precompute_ocr_grids

train_ocr_grids = precompute_ocr_grids(train_coco, "doclaynet", TRAIN_IMG_SRC, TRAIN_IMG_640, CACHE_DIR / "ocr_grids_train.pt")
train_ds = Method12YOLOFusionDataset(
    train_coco, TRAIN_IMG_640, TRAIN_IMG_SRC,
    book_anchors=train_dino_anchors,
    exclude_image_ids=train_anchor_set,
    ocr_grids=train_ocr_grids,
)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=(NUM_WORKERS > 0), collate_fn=collate_fn_yolo_fusion)

model = Stage02YOLOFusionDetector(stage01_ckpt_path=None, freeze_backbone=True).to(device)
ckpt02 = torch.load(STAGE02_CKPT, map_location="cpu", weights_only=False)
model.load_state_dict(ckpt02["model"], strict=True)
print(f"[Stage 03.2] Loaded Stage 02 checkpoint: {STAGE02_CKPT}")

fusion_params = list(model.early_sidecar.parameters()) + [model.early_gates] + list(model.late_fusion.parameters())
fusion_ids = {id(p) for p in fusion_params}
det_params = [p for p in model.parameters() if p.requires_grad and id(p) not in fusion_ids]

optimizer = torch.optim.AdamW([
    {"params": det_params, "lr": LR_DETECTOR, "weight_decay": WEIGHT_DECAY},
    {"params": fusion_params, "lr": LR_FUSION, "weight_decay": WEIGHT_DECAY},
])
all_trainable = det_params + fusion_params
scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

for epoch in range(1, EPOCHS_ADAPT + 1):
    t_ep = time.time()
    model.train()
    running_loss = 0.0
    n_batches = 0

    pbar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Stage03.2 YOLO Adapt Epoch {epoch}/{EPOCHS_ADAPT}")
    for step_idx, (pixs, early_19, anchor_mem, anchor_mask, targets, _) in pbar:
        pixs = pixs.to(device, non_blocking=True)
        early_19 = early_19.to(device, non_blocking=True)
        anchor_mem = anchor_mem.to(device, non_blocking=True)
        anchor_mask = anchor_mask.to(device, non_blocking=True)
        targets_dev = {k: v.to(device, non_blocking=True) for k, v in targets.items()}

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            out = model(pixs, early_19, anchor_mem, anchor_mask, targets=targets_dev)
            loss = out["loss"]

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=10.0)
        scaler.step(optimizer)
        scaler.update()

        running_loss += float(loss.item())
        n_batches += 1
        if step_idx % 200 == 0:
            pbar.set_postfix({"loss": f"{running_loss / max(n_batches, 1):.4f}"})

    print(f"[Stage 03.2 Epoch {epoch}] loss={running_loss / max(n_batches, 1):.4f} | time={(time.time()-t_ep)/60:.1f}m")

out_ckpt = WEIGHTS_DIR / "best_stage03_2.pt"
torch.save({"model": model.state_dict(), "epochs_adapt": EPOCHS_ADAPT}, out_ckpt)
print(f"[Stage 03.2] Saved adapted checkpoint -> {out_ckpt}")"""
    ),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.12.0"}}, "nbformat": 4, "nbformat_minor": 5}
with open(NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2, ensure_ascii=False)
print(f"Generated notebook: {NB_PATH}")
