"""Time-budgeted training + evaluation driver for Method 23 (DEIM-DFINE-DocLayout, pure vision).

Runs in an env with a transformers version that has D-FINE (e.g. chandra_env, transformers>=4.51).
Same protocol spirit as methods/dino_common/full_train.py:
  * stratified train subset by doc_category (seed 261), 640x640 input, bf16 AMP;
  * checkpoint selection on the same 300-page valid subset (RandomState(261).choice over validation.json order);
  * final eval on the FULL test split with the project's src/common/metrics.py
    (COCO mAP on boxes with score >= 0.001, F1 / error analysis at score >= 0.30)
    -> methods/method23/report/test_full_eval.json + full_train_state.json,
       predictions (score >= 0.30) -> outputs/predictions/method23/doclaynet_test/.

Usage:
    python methods/method23/full_train_m23.py --train-subset 6000 --epochs 2
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from methods.method23.models.deim_dfine_doclayout import build_deim_dfine_doclayout  # noqa: E402
from methods.method23.train import PureVisionDocLayNetDataset, collate_fn  # noqa: E402
from src.common.metrics import coco_map, error_analysis, evaluate as eval_f1  # noqa: E402

METHOD = "method23"
OUT = ROOT_DIR / "methods" / METHOD


def stratified_subset(images, n: int, seed: int):
    by_cat = defaultdict(list)
    for i, im in enumerate(images):
        by_cat[im.get("doc_category", "")].append(i)
    total = len(images)
    quotas = {c: n * len(ix) / total for c, ix in by_cat.items()}
    alloc = {c: int(q) for c, q in quotas.items()}
    for c in sorted(quotas, key=lambda c: quotas[c] - alloc[c], reverse=True)[: n - sum(alloc.values())]:
        alloc[c] += 1
    rs = np.random.RandomState(seed)
    picked = []
    for c in sorted(by_cat):
        picked += rs.choice(by_cat[c], size=alloc[c], replace=False).tolist()
    return sorted(picked), {c: alloc[c] for c in sorted(alloc)}


def restrict(ds, indices):
    """Keep only ds.images[indices] (and their annotations) so spawn workers pickle a small object."""
    ds.images = [ds.images[i] for i in indices]
    keep = {im["id"] for im in ds.images}
    ds.anns_by_img = {k: v for k, v in ds.anns_by_img.items() if k in keep}
    return list(range(len(ds.images)))


def full_metrics(gt_coco, gt_by_image, pred_f1, coco_preds, page_times, cat_names):
    """Same keys/semantics as methods/dino_common/trainer.evaluate_full_metrics."""
    coco_res = coco_map(gt_coco, coco_preds) if coco_preds else {"overall": {}, "per_category": {}}
    strict = eval_f1(gt_by_image, pred_f1, cat_names, iou_threshold=0.5, require_same_category=True)
    loose = eval_f1(gt_by_image, pred_f1, cat_names, iou_threshold=0.5, require_same_category=False)
    err = error_analysis(gt_by_image, pred_f1, cat_names, iou_threshold=0.5)
    ap95 = 0.0
    if coco_preds:
        import contextlib
        import io

        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        with contextlib.redirect_stdout(io.StringIO()):
            cgt = COCO()
            cgt.dataset = gt_coco
            cgt.createIndex()
            ev = COCOeval(cgt, cgt.loadRes(coco_preds), "bbox")
            ev.evaluate()
            ev.accumulate()
        p95 = ev.eval["precision"][9, :, :, 0, -1]
        p95 = p95[p95 > -1]
        ap95 = float(np.mean(p95)) if p95.size else 0.0
    f1s = [strict["per_category"][c]["f1"] for c in cat_names
           if c in strict["per_category"] and strict["per_category"][c]["support"] > 0]
    ov_e = err.get("overall", {})
    pages = ov_e.get("pages", {})
    n_gt = max(1, int(ov_e.get("n_gt", 1)))
    n_pred = max(1, int(ov_e.get("n_pred", 0)))
    n_img = max(1, int(pages.get("images", len(gt_by_image))))
    ov = coco_res.get("overall", {})
    mean_t = float(np.mean(page_times)) if page_times else 0.0
    return {
        "num_images": len(gt_by_image),
        "mAP": float(ov.get("map", ov.get("mAP", 0.0))),
        "AP50": float(ov.get("map50", ov.get("AP50", 0.0))),
        "AP75": float(ov.get("map75", ov.get("AP75", 0.0))),
        "AP95": ap95,
        "AP_small": float(ov.get("map_small", ov.get("AP_small", 0.0))),
        "AP_medium": float(ov.get("map_medium", ov.get("AP_medium", 0.0))),
        "AP_large": float(ov.get("map_large", ov.get("AP_large", 0.0))),
        "strict_micro_precision": float(strict["overall"]["precision"]),
        "strict_micro_recall": float(strict["overall"]["recall"]),
        "strict_micro_f1": float(strict["overall"]["f1"]),
        "strict_macro_f1": float(np.mean(f1s)) if f1s else 0.0,
        "loose_micro_f1": float(loose["overall"]["f1"]),
        "cls_accuracy": float(ov_e.get("cls_accuracy", 0.0)),
        "merge_gt_rate": float(ov_e.get("merge", {}).get("gt", 0)) / n_gt,
        "merge_box_rate": float(ov_e.get("merge", {}).get("boxes", 0)) / n_pred,
        "split_gt_rate": float(ov_e.get("split", {}).get("gt", 0)) / n_gt,
        "split_frag_rate": float(ov_e.get("split", {}).get("fragments", 0)) / n_pred,
        "missed_rate": float(ov_e.get("gt_fates", {}).get("missed", 0)) / n_gt,
        "bg_rate": float(ov_e.get("pred_fates", {}).get("background", 0)) / n_pred,
        "perfect_page_rate": float(pages.get("perfect", 0)) / n_img,
        "mean_inference_time_s": mean_t,
        "fps": (1.0 / mean_t) if mean_t > 0 else 0.0,
        "per_category": {cat_names[c]: {"ap": float(coco_res.get("per_category", {}).get(c, {}).get("ap", 0.0)),
                                        "ap50": float(coco_res.get("per_category", {}).get(c, {}).get("ap50", 0.0))}
                         for c in cat_names},
        "per_class_f1": {cat_names[c]: float(strict["per_category"].get(c, {}).get("f1", 0.0)) for c in cat_names},
    }


@torch.no_grad()
def evaluate(model, ds, indices, device, export_dir: Path | None = None, desc="eval", top_k=300):
    """Run inference on ds[indices]; return metrics dict (GT straight from the COCO json)."""
    model.eval()
    idx2cat = {i: cid for cid, i in ds.cat2idx.items()}
    cat_names = {c["id"]: c["name"] for c in ds.categories}
    images, anns, gt_by_image, pred_f1, coco_preds, times = [], [], {}, {}, [], []
    loader = DataLoader(Subset(ds, indices), batch_size=8, shuffle=False, num_workers=2, collate_fn=collate_fn)
    if export_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)
    try:
        from tqdm import tqdm
        it = tqdm(loader, desc=desc, mininterval=30)
    except ImportError:
        it = loader
    for imgs, targets in it:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(pixel_values=imgs.to(device))
        logits = out.logits.float()
        boxes = out.pred_boxes.float()
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / len(targets)
        nq, nc = logits.shape[1], logits.shape[2]
        for b, t in enumerate(targets):
            img_id = t["image_id"]
            oh, ow = t["orig_size"]
            times.append(dt)
            images.append({"id": img_id, "width": ow, "height": oh})
            gl = []
            for a in ds.anns_by_img[img_id]:
                gl.append({"category_id": a["category_id"], "bbox": a["bbox"]})
                anns.append({"id": len(anns) + 1, "image_id": img_id, "category_id": a["category_id"],
                             "bbox": a["bbox"], "area": a["bbox"][2] * a["bbox"][3], "iscrowd": 0})
            gt_by_image[img_id] = gl
            sc, flat = logits[b].sigmoid().flatten().topk(min(top_k, nq * nc))
            q, lbl = flat // nc, flat % nc
            bx = boxes[b, q]
            x1 = ((bx[:, 0] - bx[:, 2] / 2) * ow).clamp(0, ow)
            y1 = ((bx[:, 1] - bx[:, 3] / 2) * oh).clamp(0, oh)
            x2 = ((bx[:, 0] + bx[:, 2] / 2) * ow).clamp(0, ow)
            y2 = ((bx[:, 1] + bx[:, 3] / 2) * oh).clamp(0, oh)
            f1l, dets = [], []
            for s, l, a1, b1, a2, b2 in zip(sc.tolist(), lbl.tolist(), x1.tolist(), y1.tolist(), x2.tolist(), y2.tolist()):
                w, h = a2 - a1, b2 - b1
                if s < 0.001 or w <= 0 or h <= 0:
                    continue
                d = {"category_id": idx2cat[l], "bbox": [a1, b1, w, h], "score": s}
                coco_preds.append({"image_id": img_id, **d})
                if s >= 0.30:
                    f1l.append(d)
                    dets.append({"category_id": d["category_id"], "bbox": [round(v, 2) for v in d["bbox"]],
                                 "score": round(s, 5), "label": cat_names[d["category_id"]]})
            pred_f1[img_id] = f1l
            if export_dir is not None:
                (export_dir / f"{img_id}.json").write_text(json.dumps(
                    {"image_id": img_id, "width": ow, "height": oh, "inference_time_s": round(dt, 5),
                     "detections": dets}), encoding="utf-8")
    gt_coco = {"images": images, "annotations": anns, "categories": ds.categories}
    return full_metrics(gt_coco, gt_by_image, pred_f1, coco_preds, times, cat_names)


def short(m):
    keys = ("mAP", "AP50", "AP75", "AP95", "AP_small", "strict_micro_f1", "strict_macro_f1", "loose_micro_f1",
            "merge_gt_rate", "split_gt_rate", "missed_rate", "perfect_page_rate")
    return {k: m.get(k) for k in keys}


def fmt(m):
    return (f"mAP={m['mAP'] * 100:.2f} AP50={m['AP50'] * 100:.2f} AP75={m['AP75'] * 100:.2f} "
            f"AP95={m['AP95'] * 100:.2f} StrictF1={m['strict_micro_f1'] * 100:.2f} Merge={m['merge_gt_rate'] * 100:.2f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrained", default="ustc-community/dfine-large-coco")
    ap.add_argument("--train-subset", type=int, default=6000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-backbone", type=float, default=1e-5)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--img-size", type=int, default=640)
    ap.add_argument("--val-subset", type=int, default=300)
    ap.add_argument("--evals-per-epoch", type=int, default=1)
    ap.add_argument("--seed", type=int, default=261)
    ap.add_argument("--max-steps", type=int, default=0, help="debug: stop after N optimizer steps")
    ap.add_argument("--skip-test", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    t_run0 = time.perf_counter()
    (OUT / "weights").mkdir(parents=True, exist_ok=True)
    (OUT / "report").mkdir(parents=True, exist_ok=True)
    state_path = OUT / "report" / "full_train_state.json"
    state = {"config": vars(args), "curve": []}

    tr = PureVisionDocLayNetDataset("train", img_size=args.img_size)
    va = PureVisionDocLayNetDataset("valid", img_size=args.img_size)
    for d, split in ((tr, "train"), (va, "valid")):
        d.categories = json.loads((ROOT_DIR / "datasets" / ("doclaynet" if split == "train" else "doclaynet_val") /
                                   "processed" / "annotations" / f"{'train' if split == 'train' else 'validation'}.json")
                                  .read_text(encoding="utf-8"))["categories"]
    tr_idx, per_cat = stratified_subset(tr.images, args.train_subset, args.seed)
    state["train_pages"] = {"n": len(tr_idx), "per_doc_category": per_cat}
    val_idx = sorted(np.random.RandomState(args.seed).choice(len(va), size=args.val_subset, replace=False).tolist())
    tr_idx = restrict(tr, tr_idx)
    val_idx = restrict(va, val_idx)
    print(f"[m23] train pages {len(tr_idx)} {per_cat}; valid subset {len(val_idx)}", flush=True)

    model = build_deim_dfine_doclayout(pretrained_id=args.pretrained, device=device)
    bb = [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad]
    rest = [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]
    print(f"[m23] params backbone {sum(p.numel() for p in bb) / 1e6:.1f}M @ {args.lr_backbone}, "
          f"rest {sum(p.numel() for p in rest) / 1e6:.1f}M @ {args.lr}", flush=True)
    opt = torch.optim.AdamW([{"params": bb, "lr": args.lr_backbone}, {"params": rest, "lr": args.lr}],
                            weight_decay=1e-4)
    steps_per_epoch = math.ceil(len(tr_idx) / (args.batch_size * args.grad_accum))
    total = steps_per_epoch * args.epochs
    warm = max(1, int(total * args.warmup_ratio))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    best = None
    step = 0
    t_train0 = time.perf_counter()
    eval_every = math.ceil(steps_per_epoch / args.evals_per_epoch)
    for ep in range(1, args.epochs + 1):
        g = torch.Generator().manual_seed(args.seed + ep)
        order = [tr_idx[i] for i in torch.randperm(len(tr_idx), generator=g).tolist()]
        loader = DataLoader(Subset(tr, order), batch_size=args.batch_size, shuffle=False, num_workers=3,
                            collate_fn=collate_fn, persistent_workers=False, drop_last=False)
        model.train()
        opt.zero_grad(set_to_none=True)
        run, n_run, t0 = 0.0, 0, time.perf_counter()
        for it, (imgs, targets) in enumerate(loader, 1):
            lbls = [{"class_labels": t["class_labels"].to(device), "boxes": t["boxes"].to(device)} for t in targets]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(pixel_values=imgs.to(device), labels=lbls)
            (out.loss / args.grad_accum).backward()
            run += float(out.loss.detach())
            n_run += 1
            if it % args.grad_accum == 0 or it == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 25 == 0:
                    el = time.perf_counter() - t0
                    left = (total - step) * el / max(1, step - (ep - 1) * steps_per_epoch)
                    print(f"[ep {ep} it {it}/{len(loader)}] step {step}/{total} loss={run / n_run:.4f} "
                          f"{el / it:.2f}s/it peak={torch.cuda.max_memory_allocated() / 2**30:.2f}GB "
                          f"ETA={left / 60:.1f}min", flush=True)
                    run, n_run = 0.0, 0
                last_of_epoch = it == len(loader)
                if (step - (ep - 1) * steps_per_epoch) % eval_every == 0 or last_of_epoch or step == args.max_steps:
                    tag = f"ep{ep}_s{step}"
                    m = evaluate(model, va, val_idx, device, desc=f"val-subset {tag}")
                    rec = {"tag": tag, "epoch": ep, "step": step, "samples_seen": step * args.batch_size * args.grad_accum,
                           "metrics": short(m)}
                    state["curve"].append(rec)
                    print(f"[val-subset {tag}] {fmt(m)}", flush=True)
                    if best is None or m["mAP"] > best["mAP"]:
                        best = {"tag": tag, "mAP": m["mAP"]}
                        torch.save({"model_state_dict": model.state_dict(), "pretrained": args.pretrained, "tag": tag},
                                   OUT / "weights" / "best.pth")
                        print(f"[m23] new best.pth ({tag})", flush=True)
                    state["best"] = best
                    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
                    model.train()
                if args.max_steps and step >= args.max_steps:
                    break
        if args.max_steps and step >= args.max_steps:
            break
    state["train_done"] = True
    state["train_minutes"] = round((time.perf_counter() - t_train0) / 60, 1)
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    if not args.skip_test:
        ck = torch.load(OUT / "weights" / "best.pth", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        te = PureVisionDocLayNetDataset("test", img_size=args.img_size)
        te.categories = json.loads((ROOT_DIR / "datasets/doclaynet_test/processed/annotations/test.json")
                                   .read_text(encoding="utf-8"))["categories"]
        t0 = time.perf_counter()
        m = evaluate(model, te, list(range(len(te))), device,
                     export_dir=ROOT_DIR / "outputs" / "predictions" / METHOD / "doclaynet_test", desc="FULL TEST")
        (OUT / "report" / "test_full_eval.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
        state["final_test"] = short(m) | {"num_images": m["num_images"]}
        print(f"[FULL TEST] {fmt(m)} ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)
    state["total_minutes"] = round((time.perf_counter() - t_run0) / 60, 1)
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    print("[m23] DONE", flush=True)


if __name__ == "__main__":
    main()
