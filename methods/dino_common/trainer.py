"""Shared training, full official evaluation, EpochTracker, and inference export for DINO Methods 15-19.

Strictly uses the project's official `src/common/metrics.py` (`evaluate`, `coco_map`, `error_analysis`)
on original image coordinates so every metric is 100% apples-to-apples with `benchmark_summary_4999.json`.
"""

from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from methods.dino_common import (
    CLASS_TO_CAT_ID,
    DOCLAYNET_CLASSES,
    ROOT_DIR,
    TEXT_BEARING_LABEL_INDICES,
)
from methods.dino_common.dino_loader import build_differential_param_groups
from methods.dino_common.typography_utils import snap_box_to_cells

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.common.metrics import coco_map, error_analysis, evaluate as eval_f1

CATEGORY_NAMES = {i + 1: name for i, name in enumerate(DOCLAYNET_CLASSES)}
COCO_CATEGORIES = [{"id": i + 1, "name": name} for i, name in enumerate(DOCLAYNET_CLASSES)]


def _get_tqdm():
    try:
        from tqdm.auto import tqdm
        return tqdm
    except ImportError:
        return None


def _move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    inputs = [x.to(device, non_blocking=True) for x in batch["inputs"]]
    data_samples = []
    for ds in batch["data_samples"]:
        ds = ds.to(device)
        if hasattr(ds, "text_instances") and "text_bboxes" in ds.text_instances:
            ds.text_instances["text_bboxes"] = ds.text_instances["text_bboxes"].to(device)
        if hasattr(ds, "typo_grid") and isinstance(ds.typo_grid, torch.Tensor):
            ds.typo_grid = ds.typo_grid.to(device)
        if hasattr(ds, "ocr_proposals") and isinstance(ds.ocr_proposals, torch.Tensor):
            ds.ocr_proposals = ds.ocr_proposals.to(device)
        data_samples.append(ds)
    return {"inputs": inputs, "data_samples": data_samples}


def _sum_loss_dict(loss_dict: Dict[str, Any]) -> Tuple[torch.Tensor, Dict[str, float]]:
    total = None
    scalars: Dict[str, float] = {}
    for k, v in loss_dict.items():
        if isinstance(v, torch.Tensor):
            term = v.sum() if v.ndim > 0 else v
            if torch.isfinite(term):
                total = term if total is None else (total + term)
                scalars[k] = float(term.detach().item())
        elif isinstance(v, (list, tuple)):
            sub = sum(t.sum() for t in v if isinstance(t, torch.Tensor) and torch.isfinite(t).all())
            if isinstance(sub, torch.Tensor):
                total = sub if total is None else (total + sub)
                scalars[k] = float(sub.detach().item())
    if total is None:
        raise RuntimeError("Loss dictionary produced no finite tensor terms.")
    return total, scalars


class EpochTracker:
    """Comprehensive per-step & per-epoch tracker (CSV + JSON + JSONL + TensorBoard + Table)."""

    CSV_FIELDS = [
        "epoch",
        "train_loss",
        "val_mAP",
        "val_AP50",
        "val_AP75",
        "val_AP95",
        "val_AP_small",
        "val_AP_medium",
        "val_AP_large",
        "val_strict_micro_f1",
        "val_strict_macro_f1",
        "val_loose_micro_f1",
        "val_cls_accuracy",
        "val_merge_gt_rate",
        "val_split_gt_rate",
        "val_missed_rate",
        "val_perfect_page_rate",
        "lr_backbone",
        "lr_transformer",
        "lr_new",
        "peak_vram_gb",
        "epoch_time_s",
        "is_best",
    ]

    def __init__(self, report_dir: Path, resume: bool = True) -> None:
        self.report_dir = report_dir
        self.report_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.report_dir / "epoch_metrics.csv"
        self.json_path = self.report_dir / "train_history.json"
        self.step_log_path = self.report_dir / "step_logs.jsonl"

        self.tb_writer = None
        try:
            from torch.utils.tensorboard import SummaryWriter

            self.tb_writer = SummaryWriter(log_dir=str(self.report_dir / "tb_logs"))
        except Exception:
            self.tb_writer = None

        if not resume or not self.csv_path.exists():
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=self.CSV_FIELDS).writeheader()

    def log_step(self, epoch: int, global_step: int, loss_val: float, sub_losses: Dict[str, float], lrs: Dict[str, float]) -> None:
        rec = {
            "epoch": epoch,
            "step": global_step,
            "loss": round(loss_val, 5),
            "lrs": {k: float(v) for k, v in lrs.items()},
            "sub_losses": {k: round(v, 5) for k, v in sub_losses.items()},
            "timestamp": time.time(),
        }
        with open(self.step_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if self.tb_writer is not None:
            self.tb_writer.add_scalar("train/step_loss", loss_val, global_step)
            for k, v in sub_losses.items():
                self.tb_writer.add_scalar(f"train_sub/{k}", v, global_step)

    def log_epoch(
        self,
        epoch: int,
        train_loss: float,
        val_metrics: Optional[Dict[str, Any]],
        lrs: Dict[str, float],
        peak_vram_gb: float,
        elapsed_s: float,
        is_best: bool,
        history: List[Dict[str, Any]],
    ) -> None:
        vm = val_metrics or {}
        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_mAP": round(float(vm.get("mAP", 0.0)), 5),
            "val_AP50": round(float(vm.get("AP50", 0.0)), 5),
            "val_AP75": round(float(vm.get("AP75", 0.0)), 5),
            "val_AP95": round(float(vm.get("AP95", 0.0)), 5),
            "val_AP_small": round(float(vm.get("AP_small", 0.0)), 5),
            "val_AP_medium": round(float(vm.get("AP_medium", 0.0)), 5),
            "val_AP_large": round(float(vm.get("AP_large", 0.0)), 5),
            "val_strict_micro_f1": round(float(vm.get("strict_micro_f1", 0.0)), 5),
            "val_strict_macro_f1": round(float(vm.get("strict_macro_f1", 0.0)), 5),
            "val_loose_micro_f1": round(float(vm.get("loose_micro_f1", 0.0)), 5),
            "val_cls_accuracy": round(float(vm.get("cls_accuracy", 0.0)), 5),
            "val_merge_gt_rate": round(float(vm.get("merge_gt_rate", 0.0)), 5),
            "val_split_gt_rate": round(float(vm.get("split_gt_rate", 0.0)), 5),
            "val_missed_rate": round(float(vm.get("missed_rate", 0.0)), 5),
            "val_perfect_page_rate": round(float(vm.get("perfect_page_rate", 0.0)), 5),
            "lr_backbone": lrs.get("backbone", 0.0),
            "lr_transformer": lrs.get("transformer", 0.0),
            "lr_new": lrs.get("new_modules", 0.0),
            "peak_vram_gb": round(peak_vram_gb, 2),
            "epoch_time_s": round(elapsed_s, 1),
            "is_best": int(is_best),
        }
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=self.CSV_FIELDS).writerow(row)
        with open(self.json_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        if self.tb_writer is not None:
            self.tb_writer.add_scalar("epoch/train_loss", train_loss, epoch)
            for k in (
                "mAP",
                "AP50",
                "AP75",
                "AP95",
                "strict_micro_f1",
                "strict_macro_f1",
                "loose_micro_f1",
                "merge_gt_rate",
                "perfect_page_rate",
            ):
                if k in vm:
                    self.tb_writer.add_scalar(f"val/{k}", float(vm[k]), epoch)
            self.tb_writer.flush()

        star = " *BEST*" if is_best else ""
        print(
            f"\n[Epoch {epoch:02d} Summary]{star}\n"
            f"  Train Loss : {train_loss:.4f} | Time: {elapsed_s:.1f}s | Peak VRAM: {peak_vram_gb:.2f} GB\n"
            f"  COCO mAP   : mAP={row['val_mAP']:.4f} | AP50={row['val_AP50']:.4f} | "
            f"AP75={row['val_AP75']:.4f} | AP95={row['val_AP95']:.4f}\n"
            f"  Scale AP   : S={row['val_AP_small']:.4f} | M={row['val_AP_medium']:.4f} | L={row['val_AP_large']:.4f}\n"
            f"  F1 & Error : StrictF1={row['val_strict_micro_f1']:.4f} (Macro={row['val_strict_macro_f1']:.4f}) | "
            f"LooseF1={row['val_loose_micro_f1']:.4f} | Merge={row['val_merge_gt_rate']*100:.2f}% | "
            f"PerfectPage={row['val_perfect_page_rate']*100:.2f}%\n"
        )

    def close(self) -> None:
        if self.tb_writer is not None:
            self.tb_writer.close()


def _apply_post_nms(res, post_nms):
    """Optional post-hoc NMS on one page's predictions. post_nms = (iou_thr, class_agnostic) or None.

    Needed for methods trained with one-to-many matching (M16), whose queries emit near-duplicate boxes.
    """
    if not post_nms or len(res.pred_instances) == 0:
        return res
    import torchvision
    iou_thr, agnostic = float(post_nms[0]), bool(post_nms[1])
    inst = res.pred_instances
    groups = torch.zeros_like(inst.labels) if agnostic else inst.labels
    keep = torchvision.ops.batched_nms(inst.bboxes.float(), inst.scores.float(), groups, iou_thr)
    res.pred_instances = inst[keep]
    return res


@torch.no_grad()
def evaluate_full_metrics(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    f1_score_thr: float = 0.30,
    coco_score_thr: float = 0.001,
    apply_cell_snap: bool = False,
    desc: str = "Evaluating",
    post_nms=None,
) -> Dict[str, Any]:
    """Compute exact official project metrics on ORIGINAL image coordinates (100% matching benchmark_summary_4999.json).

    - COCO mAP@[.50:.95], AP50, AP75, AP95, AP_small/medium/large, per-category AP/AP50 (using `coco_score_thr=0.001`).
    - Strict Micro/Macro F1, Loose Micro F1, per-class F1, Cls Accuracy, Merge/Split/Missed/BG/Perfect-Page rates
      (using `f1_score_thr=0.30` via `src/common/metrics.py`).
    """
    model.eval()
    tqdm = _get_tqdm()
    iterator = tqdm(loader, desc=desc, leave=False) if tqdm is not None else loader

    gt_images: List[Dict[str, Any]] = []
    gt_anns: List[Dict[str, Any]] = []
    gt_by_image: Dict[Any, List[Dict[str, Any]]] = {}
    pred_by_image_f1: Dict[Any, List[Dict[str, Any]]] = {}
    coco_preds: List[Dict[str, Any]] = []
    page_times: List[float] = []
    ann_id = 1

    for raw_batch in iterator:
        batch = _move_batch_to_device(raw_batch, device)
        prepped = model.data_preprocessor(batch, training=False)

        t0 = time.perf_counter()
        results = model.predict(prepped["inputs"], prepped["data_samples"], rescale=False)
        elapsed = (time.perf_counter() - t0) / max(1, len(results))

        for ds, res in zip(batch["data_samples"], results):
            res = _apply_post_nms(res, post_nms)
            page_times.append(elapsed)
            img_id = ds.metainfo["img_id"]
            orig_h, orig_w = ds.metainfo["ori_shape"]
            scale_w, scale_h = ds.metainfo["scale_factor"]

            gt_images.append({"id": img_id, "width": int(orig_w), "height": int(orig_h)})
            gt_list: List[Dict[str, Any]] = []
            gt_boxes = ds.gt_instances.bboxes.detach().cpu().numpy()
            gt_labels = ds.gt_instances.labels.detach().cpu().numpy()
            for box, lbl in zip(gt_boxes, gt_labels):
                x1 = float(np.clip(box[0] / scale_w, 0.0, orig_w))
                y1 = float(np.clip(box[1] / scale_h, 0.0, orig_h))
                x2 = float(np.clip(box[2] / scale_w, 0.0, orig_w))
                y2 = float(np.clip(box[3] / scale_h, 0.0, orig_h))
                bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
                if bw <= 0 or bh <= 0:
                    continue
                cat_id = int(lbl) + 1
                gt_list.append({"category_id": cat_id, "bbox": [x1, y1, bw, bh]})
                gt_anns.append(
                    {
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": cat_id,
                        "bbox": [x1, y1, bw, bh],
                        "area": bw * bh,
                        "iscrowd": 0,
                    }
                )
                ann_id += 1
            gt_by_image[img_id] = gt_list

            pred_boxes = res.pred_instances.bboxes.detach().cpu().numpy()
            pred_scores = res.pred_instances.scores.detach().cpu().numpy()
            pred_labels = res.pred_instances.labels.detach().cpu().numpy()
            ocr_np = (
                ds.text_instances["text_bboxes"].detach().cpu().numpy()
                if hasattr(ds, "text_instances") and "text_bboxes" in ds.text_instances
                else np.zeros((0, 4), dtype=np.float32)
            )

            f1_list: List[Dict[str, Any]] = []
            for box, score, lbl in zip(pred_boxes, pred_scores, pred_labels):
                sc = float(score)
                if sc < coco_score_thr:
                    continue
                box_use = box
                if apply_cell_snap and int(lbl) in TEXT_BEARING_LABEL_INDICES and len(ocr_np) > 0:
                    box_use = snap_box_to_cells(box_use, ocr_np)
                x1 = float(np.clip(box_use[0] / scale_w, 0.0, orig_w))
                y1 = float(np.clip(box_use[1] / scale_h, 0.0, orig_h))
                x2 = float(np.clip(box_use[2] / scale_w, 0.0, orig_w))
                y2 = float(np.clip(box_use[3] / scale_h, 0.0, orig_h))
                bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
                if bw <= 0 or bh <= 0:
                    continue
                cat_id = int(lbl) + 1
                coco_preds.append(
                    {"image_id": img_id, "category_id": cat_id, "bbox": [x1, y1, bw, bh], "score": sc}
                )
                if sc >= f1_score_thr:
                    f1_list.append({"category_id": cat_id, "bbox": [x1, y1, bw, bh], "score": sc})
            pred_by_image_f1[img_id] = f1_list

    if not gt_anns:
        return {"num_images": len(gt_images), "mAP": 0.0, "AP50": 0.0, "AP75": 0.0, "AP95": 0.0}

    gt_coco = {"images": gt_images, "annotations": gt_anns, "categories": COCO_CATEGORIES}
    coco_res = coco_map(gt_coco, coco_preds) if coco_preds else {"overall": {}, "per_category": {}}
    strict_res = eval_f1(gt_by_image, pred_by_image_f1, CATEGORY_NAMES, iou_threshold=0.5, require_same_category=True)
    loose_res = eval_f1(gt_by_image, pred_by_image_f1, CATEGORY_NAMES, iou_threshold=0.5, require_same_category=False)
    err_res = error_analysis(gt_by_image, pred_by_image_f1, CATEGORY_NAMES, iou_threshold=0.5)

    # Extract AP95 cleanly via pycocotools
    ap95 = 0.0
    if coco_preds:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
        import contextlib, io

        with contextlib.redirect_stdout(io.StringIO()):
            cgt = COCO()
            cgt.dataset = gt_coco
            cgt.createIndex()
            cdt = cgt.loadRes(coco_preds)
            ev = COCOeval(cgt, cdt, "bbox")
            ev.evaluate()
            ev.accumulate()
        # Index 9 corresponds to IoU=0.95 (0.50:0.05:0.95)
        p95 = ev.eval["precision"][9, :, :, 0, -1]
        p95 = p95[p95 > -1]
        ap95 = float(np.mean(p95)) if p95.size else 0.0

    # Compute Strict Macro F1 across classes present in GT
    valid_cls_f1s = [
        strict_res["per_category"][cid]["f1"]
        for cid in CATEGORY_NAMES
        if cid in strict_res["per_category"] and strict_res["per_category"][cid]["support"] > 0
    ]
    strict_macro_f1 = float(np.mean(valid_cls_f1s)) if valid_cls_f1s else 0.0

    err_ov = err_res.get("overall", {})
    pages = err_ov.get("pages", {})
    n_gt = max(1, int(err_ov.get("n_gt", len(gt_anns))))
    n_pred = max(1, int(err_ov.get("n_pred", 0)))
    n_imgs = max(1, int(pages.get("images", len(gt_images))))

    per_category_out = {}
    per_class_f1_out = {}
    for cid, cname in CATEGORY_NAMES.items():
        c_info = coco_res.get("per_category", {}).get(cid, {})
        per_category_out[cname] = {
            "ap": float(c_info.get("ap", 0.0)),
            "ap50": float(c_info.get("ap50", 0.0)),
        }
        per_class_f1_out[cname] = float(strict_res["per_category"].get(cid, {}).get("f1", 0.0))

    mean_t = float(np.mean(page_times)) if page_times else 0.0
    ov = coco_res.get("overall", {})
    return {
        "num_images": len(gt_images),
        "mAP": float(ov.get("map", ov.get("mAP", 0.0))),
        "AP50": float(ov.get("map50", ov.get("AP50", 0.0))),
        "AP75": float(ov.get("map75", ov.get("AP75", 0.0))),
        "AP95": ap95,
        "AP_small": float(ov.get("map_small", ov.get("AP_small", 0.0))),
        "AP_medium": float(ov.get("map_medium", ov.get("AP_medium", 0.0))),
        "AP_large": float(ov.get("map_large", ov.get("AP_large", 0.0))),
        "strict_micro_precision": float(strict_res["overall"]["precision"]),
        "strict_micro_recall": float(strict_res["overall"]["recall"]),
        "strict_micro_f1": float(strict_res["overall"]["f1"]),
        "strict_macro_f1": strict_macro_f1,
        "loose_micro_f1": float(loose_res["overall"]["f1"]),
        "cls_accuracy": float(err_ov.get("cls_accuracy", 0.0)),
        "merge_gt_rate": float(err_ov.get("merge", {}).get("gt", 0)) / n_gt,
        "merge_box_rate": float(err_ov.get("merge", {}).get("boxes", 0)) / n_pred,
        "split_gt_rate": float(err_ov.get("split", {}).get("gt", 0)) / n_gt,
        "split_frag_rate": float(err_ov.get("split", {}).get("fragments", 0)) / n_pred,
        "missed_rate": float(err_ov.get("gt_fates", {}).get("missed", 0)) / n_gt,
        "bg_rate": float(err_ov.get("pred_fates", {}).get("background", 0)) / n_pred,
        "perfect_page_rate": float(pages.get("perfect", 0)) / n_imgs,
        "mean_inference_time_s": mean_t,
        "fps": (1.0 / mean_t) if mean_t > 0 else 0.0,
        "per_category": per_category_out,
        "per_class_f1": per_class_f1_out,
    }


def evaluate_coco_map(model: nn.Module, val_loader: DataLoader, device: torch.device, score_thr: float = 0.30, apply_cell_snap: bool = False) -> Dict[str, Any]:
    """Backward-compatible alias calling full official project evaluation."""
    return evaluate_full_metrics(
        model=model,
        loader=val_loader,
        device=device,
        f1_score_thr=score_thr,
        apply_cell_snap=apply_cell_snap,
    )


def train_dino_method(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    output_dir: Path,
    epochs: int = 6,
    lr_backbone: float = 1e-5,
    lr_transformer: float = 5e-5,
    lr_new: float = 1.5e-4,
    weight_decay: float = 1e-4,
    grad_accum: int = 4,
    max_grad_norm: float = 0.1,
    warmup_ratio: float = 0.05,
    device: Optional[torch.device] = None,
    use_amp: bool = True,
    resume: bool = True,
    log_interval: int = 50,
    eval_score_thr: float = 0.30,
    apply_cell_snap_eval: bool = False,
    save_every_epoch: bool = True,
) -> Dict[str, Any]:
    """Train a DINO-based method on FULL dataset with EpochTracker, official Val metrics, and Auto-Resume."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    weights_dir = output_dir / "weights"
    report_dir = output_dir / "report"
    weights_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    param_groups = build_differential_param_groups(
        model,
        lr_backbone=lr_backbone,
        lr_transformer=lr_transformer,
        lr_new=lr_new,
        weight_decay=weight_decay,
    )
    optimizer = torch.optim.AdamW(param_groups)

    steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, grad_accum)))
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and device.type == "cuda" and not use_bf16))

    start_epoch = 0
    global_step = 0
    best_map = -1.0
    history: List[Dict[str, Any]] = []
    last_ckpt = weights_dir / "last.pth"
    best_ckpt = weights_dir / "best.pth"

    if resume and last_ckpt.exists():
        ckpt = torch.load(str(last_ckpt), map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0))
        global_step = int(ckpt.get("global_step", start_epoch * steps_per_epoch))
        best_map = float(ckpt.get("best_map", -1.0))
        history = ckpt.get("history", [])
        print(f"[trainer] Resumed from epoch {start_epoch}/{epochs} (best_map={best_map:.4f})")

    tracker = EpochTracker(report_dir=report_dir, resume=(resume and start_epoch > 0))
    tqdm = _get_tqdm()

    try:
        for epoch in range(start_epoch, epochs):
            model.train()
            for m in model.modules():
                if hasattr(m, "parameters"):
                    params = list(m.parameters(recurse=False))
                    if params and all(not p.requires_grad for p in params):
                        m.eval()

            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            optimizer.zero_grad(set_to_none=True)
            running_loss = 0.0
            num_batches = 0
            t0 = time.perf_counter()

            pbar = (
                tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs} [Train]", dynamic_ncols=True)
                if tqdm is not None
                else train_loader
            )

            for step, raw_batch in enumerate(pbar, start=1):
                batch = _move_batch_to_device(raw_batch, device)
                prepped = model.data_preprocessor(batch, training=True)

                with torch.amp.autocast(
                    device_type=device.type, dtype=amp_dtype, enabled=(use_amp and device.type == "cuda")
                ):
                    loss_dict = model.loss(prepped["inputs"], prepped["data_samples"])
                    loss, sub_scalars = _sum_loss_dict(loss_dict)
                    scaled_loss = loss / float(grad_accum)

                scaler.scale(scaled_loss).backward()

                if step % grad_accum == 0 or step == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], max_grad_norm
                    )
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    global_step += 1

                loss_val = float(loss.detach().item())
                running_loss += loss_val
                num_batches += 1
                avg_l = running_loss / max(1, num_batches)
                lrs = {g["name"]: float(g["lr"]) for g in optimizer.param_groups}

                if tqdm is not None and hasattr(pbar, "set_postfix"):
                    vram = (torch.cuda.memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
                    pbar.set_postfix(loss=f"{avg_l:.4f}", vram=f"{vram:.1f}G")

                if step % log_interval == 0 or step == len(train_loader):
                    tracker.log_step(epoch + 1, global_step, loss_val, sub_scalars, lrs)

            train_loss_epoch = running_loss / max(1, num_batches)
            peak_vram = (torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0

            val_metrics: Optional[Dict[str, Any]] = None
            is_best = False
            if val_loader is not None:
                val_metrics = evaluate_full_metrics(
                    model=model,
                    loader=val_loader,
                    device=device,
                    f1_score_thr=eval_score_thr,
                    apply_cell_snap=apply_cell_snap_eval,
                    desc=f"Epoch {epoch + 1}/{epochs} [Full Val]",
                )
                val_map = float(val_metrics.get("mAP", 0.0))
                if val_map > best_map:
                    best_map = val_map
                    is_best = True
                    torch.save(
                        {
                            "epoch": epoch + 1,
                            "best_map": best_map,
                            "val_metrics": val_metrics,
                            "model_state_dict": model.state_dict(),
                        },
                        str(best_ckpt),
                    )

            elapsed_s = time.perf_counter() - t0
            lrs = {g["name"]: float(g["lr"]) for g in optimizer.param_groups}
            epoch_record = {
                "epoch": epoch + 1,
                "train_loss": train_loss_epoch,
                "lrs": lrs,
                "peak_vram_gb": peak_vram,
                "elapsed_sec": elapsed_s,
                "is_best": is_best,
                "val_metrics": val_metrics,
            }
            history.append(epoch_record)
            tracker.log_epoch(
                epoch=epoch + 1,
                train_loss=train_loss_epoch,
                val_metrics=val_metrics,
                lrs=lrs,
                peak_vram_gb=peak_vram,
                elapsed_s=elapsed_s,
                is_best=is_best,
                history=history,
            )

            ckpt_payload = {
                "epoch": epoch + 1,
                "global_step": global_step,
                "best_map": best_map,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "history": history,
            }
            torch.save(ckpt_payload, str(last_ckpt))
            if save_every_epoch:
                torch.save(
                    {"epoch": epoch + 1, "val_metrics": val_metrics, "model_state_dict": model.state_dict()},
                    str(weights_dir / f"epoch_{epoch + 1}.pth"),
                )
    finally:
        tracker.close()

    return {"best_map": best_map, "history": history}


@torch.no_grad()
def run_inference_and_export(
    model: nn.Module,
    loader: DataLoader,
    method_name: str,
    dataset_name: str,
    device: torch.device,
    score_thr: float = 0.001,
    f1_score_thr: float = 0.30,
    apply_cell_snap: bool = False,
    save_report_path: Optional[Path] = None,
    post_nms=None,
) -> Tuple[Path, Dict[str, Any]]:
    """Run full-split inference, export standard COCO prediction JSONs, and return exact official metrics."""
    model.eval()
    out_dir = ROOT_DIR / "outputs" / "predictions" / method_name / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)

    tqdm = _get_tqdm()
    iterator = tqdm(loader, desc=f"Inference [{method_name} / {dataset_name}]") if tqdm is not None else loader

    gt_images: List[Dict[str, Any]] = []
    gt_anns: List[Dict[str, Any]] = []
    gt_by_image: Dict[Any, List[Dict[str, Any]]] = {}
    pred_by_image_f1: Dict[Any, List[Dict[str, Any]]] = {}
    coco_preds: List[Dict[str, Any]] = []
    page_times: List[float] = []
    ann_id = 1

    for raw_batch in iterator:
        batch = _move_batch_to_device(raw_batch, device)
        prepped = model.data_preprocessor(batch, training=False)

        t0 = time.perf_counter()
        results = model.predict(prepped["inputs"], prepped["data_samples"], rescale=False)
        page_time = (time.perf_counter() - t0) / max(1, len(results))

        for ds, res in zip(batch["data_samples"], results):
            res = _apply_post_nms(res, post_nms)
            page_times.append(page_time)
            img_id = ds.metainfo["img_id"]
            orig_h, orig_w = ds.metainfo["ori_shape"]
            scale_w, scale_h = ds.metainfo["scale_factor"]

            # Record GT in original coordinates for exact inline report
            gt_images.append({"id": img_id, "width": int(orig_w), "height": int(orig_h)})
            gt_list: List[Dict[str, Any]] = []
            if hasattr(ds, "gt_instances") and len(ds.gt_instances.bboxes) > 0:
                for box, lbl in zip(
                    ds.gt_instances.bboxes.detach().cpu().numpy(),
                    ds.gt_instances.labels.detach().cpu().numpy(),
                ):
                    x1 = float(np.clip(box[0] / scale_w, 0.0, orig_w))
                    y1 = float(np.clip(box[1] / scale_h, 0.0, orig_h))
                    x2 = float(np.clip(box[2] / scale_w, 0.0, orig_w))
                    y2 = float(np.clip(box[3] / scale_h, 0.0, orig_h))
                    bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
                    if bw <= 0 or bh <= 0:
                        continue
                    cat_id = int(lbl) + 1
                    gt_list.append({"category_id": cat_id, "bbox": [x1, y1, bw, bh]})
                    gt_anns.append(
                        {
                            "id": ann_id,
                            "image_id": img_id,
                            "category_id": cat_id,
                            "bbox": [x1, y1, bw, bh],
                            "area": bw * bh,
                            "iscrowd": 0,
                        }
                    )
                    ann_id += 1
            gt_by_image[img_id] = gt_list

            pred_boxes = res.pred_instances.bboxes.detach().cpu().numpy()
            pred_scores = res.pred_instances.scores.detach().cpu().numpy()
            pred_labels = res.pred_instances.labels.detach().cpu().numpy()
            ocr_np = (
                ds.text_instances["text_bboxes"].detach().cpu().numpy()
                if hasattr(ds, "text_instances") and "text_bboxes" in ds.text_instances
                else np.zeros((0, 4), dtype=np.float32)
            )

            dets_export = []
            f1_list = []
            for box, score, lbl in zip(pred_boxes, pred_scores, pred_labels):
                sc = float(score)
                if sc < score_thr:
                    continue
                box_use = box
                if apply_cell_snap and int(lbl) in TEXT_BEARING_LABEL_INDICES and len(ocr_np) > 0:
                    box_use = snap_box_to_cells(box_use, ocr_np)
                x1 = float(np.clip(box_use[0] / scale_w, 0.0, orig_w))
                y1 = float(np.clip(box_use[1] / scale_h, 0.0, orig_h))
                x2 = float(np.clip(box_use[2] / scale_w, 0.0, orig_w))
                y2 = float(np.clip(box_use[3] / scale_h, 0.0, orig_h))
                bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
                if bw <= 0 or bh <= 0:
                    continue
                lbl_name = DOCLAYNET_CLASSES[int(lbl)] if int(lbl) < len(DOCLAYNET_CLASSES) else "Text"
                cat_id = CLASS_TO_CAT_ID.get(lbl_name, 10)
                coco_preds.append({"image_id": img_id, "category_id": cat_id, "bbox": [x1, y1, bw, bh], "score": sc})

                if sc >= f1_score_thr:
                    det_obj = {
                        "bbox": [x1, y1, bw, bh],
                        "bbox_xyxy": [x1, y1, x2, y2],
                        "score": sc,
                        "category_id": cat_id,
                        "label": lbl_name,
                    }
                    dets_export.append(det_obj)
                    f1_list.append({"category_id": cat_id, "bbox": [x1, y1, bw, bh], "score": sc})

            pred_by_image_f1[img_id] = f1_list
            payload = {
                "image_id": img_id,
                "width": int(orig_w),
                "height": int(orig_h),
                "inference_time_s": page_time,
                "detections": dets_export,
            }
            with open(out_dir / f"{img_id}.json", "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)

    # Compute full official metrics on the exact exported split
    metrics: Dict[str, Any] = {"num_images": len(gt_images)}
    if gt_anns:
        gt_coco = {"images": gt_images, "annotations": gt_anns, "categories": COCO_CATEGORIES}
        coco_res = coco_map(gt_coco, coco_preds) if coco_preds else {"overall": {}, "per_category": {}}
        strict_res = eval_f1(gt_by_image, pred_by_image_f1, CATEGORY_NAMES, iou_threshold=0.5, require_same_category=True)
        loose_res = eval_f1(gt_by_image, pred_by_image_f1, CATEGORY_NAMES, iou_threshold=0.5, require_same_category=False)
        err_res = error_analysis(gt_by_image, pred_by_image_f1, CATEGORY_NAMES, iou_threshold=0.5)

        ap95 = 0.0
        if coco_preds:
            from pycocotools.coco import COCO
            from pycocotools.cocoeval import COCOeval
            import contextlib, io

            with contextlib.redirect_stdout(io.StringIO()):
                cgt = COCO()
                cgt.dataset = gt_coco
                cgt.createIndex()
                cdt = cgt.loadRes(coco_preds)
                ev = COCOeval(cgt, cdt, "bbox")
                ev.evaluate()
                ev.accumulate()
            p95 = ev.eval["precision"][9, :, :, 0, -1]
            p95 = p95[p95 > -1]
            ap95 = float(np.mean(p95)) if p95.size else 0.0

        valid_cls_f1s = [
            strict_res["per_category"][cid]["f1"]
            for cid in CATEGORY_NAMES
            if cid in strict_res["per_category"] and strict_res["per_category"][cid]["support"] > 0
        ]
        err_ov = err_res.get("overall", {})
        pages = err_ov.get("pages", {})
        n_gt = max(1, int(err_ov.get("n_gt", len(gt_anns))))
        n_pred = max(1, int(err_ov.get("n_pred", 0)))
        n_imgs = max(1, int(pages.get("images", len(gt_images))))
        ov = coco_res.get("overall", {})
        mean_t = float(np.mean(page_times)) if page_times else 0.0

        metrics = {
            "num_images": len(gt_images),
            "mAP": float(ov.get("map", ov.get("mAP", 0.0))),
            "AP50": float(ov.get("map50", ov.get("AP50", 0.0))),
            "AP75": float(ov.get("map75", ov.get("AP75", 0.0))),
            "AP95": ap95,
            "AP_small": float(ov.get("map_small", ov.get("AP_small", 0.0))),
            "AP_medium": float(ov.get("map_medium", ov.get("AP_medium", 0.0))),
            "AP_large": float(ov.get("map_large", ov.get("AP_large", 0.0))),
            "strict_micro_precision": float(strict_res["overall"]["precision"]),
            "strict_micro_recall": float(strict_res["overall"]["recall"]),
            "strict_micro_f1": float(strict_res["overall"]["f1"]),
            "strict_macro_f1": float(np.mean(valid_cls_f1s)) if valid_cls_f1s else 0.0,
            "loose_micro_f1": float(loose_res["overall"]["f1"]),
            "cls_accuracy": float(err_ov.get("cls_accuracy", 0.0)),
            "merge_gt_rate": float(err_ov.get("merge", {}).get("gt", 0)) / n_gt,
            "merge_box_rate": float(err_ov.get("merge", {}).get("boxes", 0)) / n_pred,
            "split_gt_rate": float(err_ov.get("split", {}).get("gt", 0)) / n_gt,
            "split_frag_rate": float(err_ov.get("split", {}).get("fragments", 0)) / n_pred,
            "missed_rate": float(err_ov.get("gt_fates", {}).get("missed", 0)) / n_gt,
            "bg_rate": float(err_ov.get("pred_fates", {}).get("background", 0)) / n_pred,
            "perfect_page_rate": float(pages.get("perfect", 0)) / n_imgs,
            "mean_inference_time_s": mean_t,
            "fps": (1.0 / mean_t) if mean_t > 0 else 0.0,
            "per_category": {
                cname: {
                    "ap": float(coco_res.get("per_category", {}).get(cid, {}).get("ap", 0.0)),
                    "ap50": float(coco_res.get("per_category", {}).get(cid, {}).get("ap50", 0.0)),
                }
                for cid, cname in CATEGORY_NAMES.items()
            },
            "per_class_f1": {
                cname: float(strict_res["per_category"].get(cid, {}).get("f1", 0.0))
                for cid, cname in CATEGORY_NAMES.items()
            },
        }

    if save_report_path is not None:
        save_report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_report_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

    print(f"[{method_name}] Exported {len(gt_images)} pages -> {out_dir}")
    if "mAP" in metrics:
        print(
            f"[{method_name} / {dataset_name}] mAP={metrics['mAP']:.4f} | AP50={metrics['AP50']:.4f} | "
            f"AP75={metrics['AP75']:.4f} | AP95={metrics['AP95']:.4f} | "
            f"StrictF1={metrics['strict_micro_f1']:.4f} | LooseF1={metrics['loose_micro_f1']:.4f} | "
            f"Merge={metrics['merge_gt_rate']*100:.2f}%"
        )
    return out_dir, metrics
