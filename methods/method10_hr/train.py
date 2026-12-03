"""Method 10 HR: train/eval Method10 ở 1024px, loss định vị mạnh hơn, EMA, chọn checkpoint theo
tỉ lệ trang hoàn hảo @IoU 0.95 (mục tiêu của đợt cải thiện này).

Chạy (docling_env):
  python -I methods/method10_hr/train.py --epochs 3 --batch-size 2 --grad-accum 8
  python -I methods/method10_hr/train.py --smoke           # chạy thử vài bước để đo VRAM/tốc độ
  python -I methods/method10_hr/train.py --eval-only       # chỉ đánh giá test bằng best checkpoint
Resume tự động nếu có weights/last_hr.pt.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from methods.method10_hr.common import (
    TRAIN_ANNO, VAL_ANNO, TEST_ANNO, TRAIN_IMG_640, VAL_IMG_640, TEST_IMG_640,
    TRAIN_IMG_SRC, VAL_IMG_SRC, TEST_IMG_SRC, WEIGHTS_DIR, REPORT_DIR, IMAGE_SIZE,
    load_coco, topk_detections, to_coco_dets, coco_eval,
)
from methods.method10_hr.dataset import (
    precompute_backbone_book_context, Method10FastDataset, BookGroupedBatchSampler, collate_fn_m10,
)
from methods.method10_hr.models.rtdetr_method10 import BackboneContextRTDetrMethod10
from src.common.metrics import error_analysis

SCORE_THR = 0.6          # ngưỡng score dùng để tính trang hoàn hảo (chọn trên val, xem README)
PERFECT_IOU = 0.95


class EMA:
    """EMA trên các tham số huấn luyện được (backbone đóng băng không đổi)."""

    def __init__(self, model, decay):
        self.decay = decay
        self.n = 0
        self.shadow = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for n, p in model.named_parameters():
            if n in self.shadow:
                self.shadow[n].mul_(d).add_(p.detach(), alpha=1 - d)

    @torch.no_grad()
    def swap_in(self, model):
        self.backup = {}
        for n, p in model.named_parameters():
            if n in self.shadow:
                self.backup[n] = p.detach().clone()
                p.copy_(self.shadow[n])

    @torch.no_grad()
    def restore(self, model):
        for n, p in model.named_parameters():
            if n in self.backup:
                p.copy_(self.backup[n])
        self.backup = {}


@torch.no_grad()
def predict(model, loader, device):
    """Trả {image_id: [coco dets top-100]}."""
    model.eval()
    out = {}
    for pixs, book_means, book_counts, labels in tqdm(loader, leave=False, desc="predict"):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o = model(pixs.to(device), [m.to(device) for m in book_means], book_counts.to(device))
        probs, boxes = o["logits"].float().sigmoid(), o["pred_boxes"].float()
        for i in range(pixs.shape[0]):
            iid = int(labels[i]["image_id"])
            h, w = [int(x) for x in labels[i]["orig_size"]]
            c, s, b = topk_detections(probs[i], boxes[i], 100)
            out[iid] = to_coco_dets(iid, c, s, b, h, w)
    return out


def score_dets(dets_by_img, coco):
    """mAP (COCO) + trang hoàn hảo @0.5/0.75/0.95 ở SCORE_THR."""
    flat = [d for v in dets_by_img.values() for d in v]
    m = coco_eval(flat, coco)
    names = {c["id"]: c["name"] for c in coco["categories"]}
    G = defaultdict(list)
    for a in coco["annotations"]:
        G[a["image_id"]].append({"category_id": a["category_id"], "bbox": a["bbox"]})
    for im in coco["images"]:
        G.setdefault(im["id"], [])
    P = {i: [d for d in dets_by_img.get(i, []) if d["score"] >= SCORE_THR] for i in G}
    perfect = {}
    for iou in (0.5, 0.75, 0.95):
        pg = error_analysis(G, P, names, iou_threshold=iou)["overall"]["pages"]
        perfect[str(iou)] = pg["perfect_rate"]
    m["perfect"] = perfect
    return m


def subset_coco(coco, stride):
    ims = coco["images"][::stride]
    ids = {i["id"] for i in ims}
    return {"images": ims, "annotations": [a for a in coco["annotations"] if a["image_id"] in ids],
            "categories": coco["categories"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--gate-lr", type=float, default=2e-4)
    ap.add_argument("--min-lr", type=float, default=2e-6)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--w-bbox", type=float, default=10.0, help="trọng số L1 (RT-DETR mặc định 5)")
    ap.add_argument("--w-giou", type=float, default=4.0, help="trọng số GIoU (RT-DETR mặc định 2)")
    ap.add_argument("--ema-decay", type=float, default=0.9998)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--val-stride", type=int, default=4, help="đánh giá mỗi epoch trên 1/N trang val")
    ap.add_argument("--init", default="", help="khởi tạo từ checkpoint method10 (Kaggle) thay vì heron gốc")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--tag", default="hr")
    args = ap.parse_args()

    seed = 42
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda")
    best_path, last_path = WEIGHTS_DIR / f"best_{args.tag}.pt", WEIGHTS_DIR / f"last_{args.tag}.pt"
    hist_path = REPORT_DIR / f"history_{args.tag}.json"

    val_coco = load_coco(VAL_ANNO)
    test_coco = load_coco(TEST_ANNO)
    train_coco = load_coco(TRAIN_ANNO) if not args.eval_only else None
    if args.smoke and train_coco is not None:
        train_coco["images"] = train_coco["images"][:400]
        ids = {i["id"] for i in train_coco["images"]}
        train_coco["annotations"] = [a for a in train_coco["annotations"] if a["image_id"] in ids]
        val_coco = subset_coco(val_coco, 40)

    model = BackboneContextRTDetrMethod10(weight_loss_bbox=args.w_bbox, weight_loss_giou=args.w_giou).to(device)
    if args.init:
        ck = torch.load(args.init, map_location=device, weights_only=False)["model_state_dict"]
        conv = lambda k: (k.replace("encoder.aifi.", "encoder.encoder.").replace("self_attn.o_proj", "self_attn.out_proj")
                          .replace(".mlp.fc1", ".fc1").replace(".mlp.fc2", ".fc2"))
        print("init from", args.init, model.load_state_dict({conv(k): v for k, v in ck.items()}))

    def build(split, coco, src):
        mp, idx = precompute_backbone_book_context(coco["images"], TRAIN_IMG_640, src, model, split=split,
                                                   batch_size=4, prefix=f"{args.tag}_", device=device)
        return Method10FastDataset(coco, TRAIN_IMG_640, src, mp, idx)

    dl_kw = dict(num_workers=args.workers, pin_memory=True, collate_fn=collate_fn_m10)
    if args.workers > 0:
        dl_kw.update(persistent_workers=True, prefetch_factor=2)

    # ---- đánh giá test bằng best checkpoint ----
    def run_test():
        ck = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        ds = build("test", test_coco, TEST_IMG_SRC)
        dets = predict(model, DataLoader(ds, batch_size=4, shuffle=False, **dl_kw), device)
        json.dump(dets, open(REPORT_DIR / f"test_dets_{args.tag}.json", "w"))
        m = score_dets(dets, test_coco)
        m["best_epoch"] = ck["epoch"]
        json.dump(m, open(REPORT_DIR / f"test_results_{args.tag}.json", "w"), indent=2)
        print(f"TEST mAP={m['map']:.4f} AP50={m['map50']:.4f} AP75={m['map75']:.4f} perfect@score{SCORE_THR}={m['perfect']}")

    if args.eval_only:
        run_test()
        return

    val_full_ds = build("val", val_coco, VAL_IMG_SRC)      # cache ngữ cảnh tính trên toàn bộ val
    val_sub = subset_coco(val_coco, args.val_stride)
    val_ds = Method10FastDataset(val_sub, TRAIN_IMG_640, VAL_IMG_SRC, val_full_ds.memmap_path, val_full_ds.book_index)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, **dl_kw)
    train_ds = build("train", train_coco, TRAIN_IMG_SRC)
    sampler = BookGroupedBatchSampler(train_ds, batch_size=args.batch_size, seed=seed)
    train_loader = DataLoader(train_ds, batch_sampler=sampler, **dl_kw)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(model.get_param_groups(lr=args.lr, gate_lr=args.gate_lr, weight_decay=args.weight_decay))
    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum))
    total = steps_per_epoch * args.epochs
    warm = max(1, int(total * args.warmup_ratio))

    def lr_lambda(s):
        if s < warm:
            return (s + 1) / warm
        pr = (s - warm) / max(1, total - warm)
        return args.min_lr / args.lr + (1 - args.min_lr / args.lr) * 0.5 * (1 + math.cos(math.pi * pr))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    ema = EMA(model, args.ema_decay)
    start_epoch, best, history = 1, -1.0, []
    if last_path.exists() and not args.smoke:
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        ema.shadow = {k: v.to(device) for k, v in ck["ema"].items()}; ema.n = ck["ema_n"]
        start_epoch, best, history = ck["epoch"] + 1, ck["best"], ck["history"]
        print(f"Resumed at epoch {start_epoch}, best perfect@0.95={best:.4f}")

    print(f"train pages={len(train_ds)} steps/epoch(opt)={steps_per_epoch} total={total}")
    for epoch in range(start_epoch, args.epochs + 1):
        sampler.set_epoch(epoch)
        model.train()
        torch.cuda.reset_peak_memory_stats()
        opt.zero_grad(set_to_none=True)
        t0, agg, nb = time.time(), defaultdict(float), 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for step, (pixs, bm, bc, labels) in enumerate(pbar, 1):
            lab = [{"boxes": l["boxes"].to(device), "class_labels": l["class_labels"].to(device)} for l in labels]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(pixs.to(device), [m.to(device) for m in bm], bc.to(device), labels=lab)
                loss = out["loss"] / args.grad_accum
            loss.backward()
            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); opt.zero_grad(set_to_none=True); sched.step(); ema.update(model)
            ld = out["loss_dict"]
            agg["loss"] += float(out["loss"].detach()); agg["bbox"] += float(ld.get("loss_bbox", 0)); agg["giou"] += float(ld.get("loss_giou", 0))
            nb += 1
            if step % 50 == 0:
                pbar.set_postfix(loss=f"{agg['loss']/nb:.3f}", lr=f"{opt.param_groups[0]['lr']:.1e}",
                                 vram=f"{torch.cuda.max_memory_allocated()/1e9:.1f}G")
            if args.smoke and step >= 60:
                break
        train_time = time.time() - t0

        ema.swap_in(model)
        dets = predict(model, val_loader, device)
        m = score_dets(dets, val_sub)
        row = {"epoch": epoch, "train_loss": agg["loss"] / nb, "loss_bbox": agg["bbox"] / nb, "loss_giou": agg["giou"] / nb,
               "val_mAP": m["map"], "val_AP50": m["map50"], "val_AP75": m["map75"], "val_perfect": m["perfect"],
               "gates": [round(float(g), 4) for g in model.fusion_gates.detach().cpu()],
               "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
               "train_sec": round(train_time, 1), "sec_per_step": round(train_time / nb, 3)}
        history.append(row)
        print(row, flush=True)
        score = m["perfect"][str(PERFECT_IOU)]
        if score > best and not args.smoke:
            best = score
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "val": row}, best_path)
            print(f"  -> best (val perfect@0.95={best:.4f})")
        ema.restore(model)
        if not args.smoke:
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "ema": ema.shadow, "ema_n": ema.n, "best": best,
                        "history": history}, last_path)
            json.dump(history, open(hist_path, "w"), indent=2)
    if not args.smoke:
        run_test()


if __name__ == "__main__":
    main()
