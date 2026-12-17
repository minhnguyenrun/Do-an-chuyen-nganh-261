"""Fine-tuning driver for Methods 15-19 on a single 8 GB laptop GPU (warm start from DINO+M2Doc).

Defaults = the "finish all 5 methods in one day" protocol (2026-12-03):
  * Train on a stratified subset of the train split (`--train-subset 1600` pages, same pages for
    every method, proportional to `doc_category`); `--train-subset 0` = the full 69,375 pages.
  * Every method warm-starts from the converged `dino_m2doc_r50.pth` (12 epochs on full DocLayNet),
    so the pretrained parts are only nudged: ResNet backbone frozen, transformer LR 1e-5 (= the
    final LR of the original schedule), new modules LR 2e-4, 10 % warmup + cosine.
  * Encoder layers are gradient-checkpointed (pure-PyTorch deformable attention otherwise needs
    > 8 GB and spills into shared memory: 11 s/iter instead of ~1 s/iter). AMP bf16 for training;
    evaluation stays fp32 like the baseline numbers.
  * Checkpoint selection on a fixed, seeded VALID subset (`--val-subset 300` pages) evaluated at the
    middle and end of training; the selected model is evaluated on the FULL test split (4,999 pages)
    with the shared `run_inference_and_export` (`--final-splits valid test` adds the full valid).
  * `weights/last.pth` every `--ckpt-every` optimizer steps + deterministic permutation -> `--resume`
    continues at the exact sample.

Usage:
    python methods/dino_common/full_train.py --method method15
    python methods/dino_common/full_train.py --method method15 --resume       # continue
    python methods/dino_common/full_train.py --method dino_m2doc --eval-only  # baseline
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler, Subset

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

from methods.dino_common.dino_loader import build_differential_param_groups  # noqa: E402
from methods.dino_common.doclaynet_dataset import SinglePageDocLayNetDataset, dino_collate_fn  # noqa: E402
from methods.dino_common.trainer import (  # noqa: E402
    _move_batch_to_device,
    _sum_loss_dict,
    evaluate_full_metrics,
    run_inference_and_export,
)

DEFAULT_NEW_KEYWORDS = ("rel_bias", "relation", "typo_", "ocr_query", "cell_snap", "struct_rel", "p2_", "hires_",
                        "aux_", "gate", "fdr_", "axial_",
                        "book_map", "book_proto", "book_feat", "book_anchor", "book_typo", "neighbor_")

METHODS: Dict[str, Dict[str, Any]] = {
    "dino_m2doc": dict(builder="methods.dino_common.dino_loader:build_base_dino_m2doc"),
    "method15": dict(builder="methods.method15.models.relation_dino:build_relation_dino"),
    "method16": dict(builder="methods.method16.models.align_dino:build_align_dino", extra=dict(k_one2many=4)),
    "method17": dict(
        builder="methods.method17.models.typo_ocr_dino:build_typo_ocr_dino",
        ds_kwargs=dict(compute_typo_grid=True, compute_ocr_proposals=True, max_ocr_proposals=64),
        try_cell_snap=True,
    ),
    # Full 5-scale encoder (~88k tokens) is infeasible on 8 GB (5.5-300 s/iter); the P2 level is
    # used by the decoder cross-attention only. The P2 neck conv is new -> new-module LR.
    "method18": dict(
        builder="methods.method18.models.hires5s_dino:build_hires5s_dino",
        extra=dict(backbone_mode="resnet50_p2dec"),
        new_keywords=("neck.convs.0.",),
    ),
    # Notebook config: WITH_GEO_BIAS = True, REL_LOSS_WEIGHT = 0.5.
    "method19": dict(
        builder="methods.method19.models.struct_rel_dino:build_struct_rel_dino",
        extra=dict(with_geo_bias=True, rel_loss_weight=0.5),
    ),
    # --- Methods 20-25 (Next-Generation Research Suite, 2024-2026 papers) ---
    "method20": dict(
        builder="methods.method20.models.dfine_dino:build_dfine_dino",
        extra=dict(use_p2_decoder=True, reg_max=16, fdr_weight=1.0, golsd_weight=0.25),
        new_keywords=("neck.convs.0.", "fdr_heads."),
    ),
    "method21": dict(
        builder="methods.method21.models.deim_align_dino:build_deim_align_dino",
        extra=dict(mal_gamma=1.5, merge_split_weight=0.25),
    ),
    "method22": dict(
        builder="methods.method22.models.synergy_dino:build_synergy_dino",
        ds_kwargs=dict(compute_typo_grid=True),
        extra=dict(rel_loss_weight=0.5, suppress_weight=0.25),
        new_keywords=("neck.convs.0.",),
        try_cell_snap=True,
    ),
    "method25": dict(
        builder="methods.method25.models.axial_rodla_dino:build_axial_rodla_dino",
        new_keywords=("axial_enhancer.",),
    ),
    # --- Methods 26-31 (Book-Context Suite on DINO+M2Doc, Zero-Leakage LOO) ---
    "method26": dict(
        builder="methods.method26.models.book_map_dino:build_book_map_dino",
        ds_kwargs=dict(book_context_mode="book_map"),
        new_keywords=("book_map_sidecar.",),
    ),
    "method27": dict(
        builder="methods.method27.models.book_proto_dino:build_book_proto_dino",
        ds_kwargs=dict(book_context_mode="book_proto"),
        new_keywords=("book_proto_attn.",),
    ),
    "method28": dict(
        builder="methods.method28.models.book_feat_dino:build_book_feat_dino",
        ds_kwargs=dict(book_context_mode="book_feat"),
        new_keywords=("book_feat_fusion.",),
    ),
    "method29": dict(
        builder="methods.method29.models.anchor_query_dino:build_book_anchor_dino",
        ds_kwargs=dict(book_context_mode="book_anchor"),
        new_keywords=("book_anchor_module.",),
    ),
    "method30": dict(
        builder="methods.method30.models.book_typo_dino:build_book_typo_dino",
        ds_kwargs=dict(book_context_mode="book_typo"),
        new_keywords=("book_typo_sidecar.",),
        try_cell_snap=True,
    ),
    "method31": dict(
        builder="methods.method31.models.book_consist_dino:build_book_consist_dino",
        ds_kwargs=dict(book_context_mode="book_neighbor"),
        new_keywords=("neighbor_window_attn.", "fdr_heads."),
    ),
}


class PermutationSampler(Sampler):
    """Fixed permutation of the epoch (seed + epoch) starting at `start` -> exact mid-epoch resume."""

    def __init__(self, n: int, seed: int, start: int = 0) -> None:
        self.perm = np.random.RandomState(seed).permutation(n)
        self.start = int(start)

    def __iter__(self):
        return iter(self.perm[self.start:].tolist())

    def __len__(self) -> int:
        return len(self.perm) - self.start


def enable_encoder_checkpointing(model: torch.nn.Module) -> None:
    import torch.utils.checkpoint as cp

    for layer in model.encoder.layers:
        orig = layer.forward

        def fwd(*a, __orig=orig, __layer=layer, **k):
            if torch.is_grad_enabled() and __layer.training:
                return cp.checkpoint(__orig, *a, use_reentrant=False, **k)
            return __orig(*a, **k)

        layer.forward = fwd


def build_model(method: str, device, load_pretrained: bool = True, **extra):
    mod_name, fn_name = METHODS[method]["builder"].split(":")
    builder = getattr(importlib.import_module(mod_name), fn_name)
    return builder(device=device, load_pretrained=load_pretrained, auto_download=False, **extra)


def set_train_mode(model: torch.nn.Module) -> None:
    model.train()
    for m in model.modules():
        params = list(m.parameters(recurse=False))
        if params and all(not p.requires_grad for p in params):
            m.eval()


def atomic_save(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, str(tmp))
    os.replace(tmp, path)


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def short_metrics(m: Dict[str, Any]) -> Dict[str, float]:
    keys = ["mAP", "AP50", "AP75", "AP95", "AP_small", "AP_medium", "AP_large", "strict_micro_f1",
            "strict_macro_f1", "loose_micro_f1", "cls_accuracy", "merge_gt_rate", "split_gt_rate",
            "missed_rate", "perfect_page_rate"]
    return {k: round(float(m.get(k, 0.0)), 5) for k in keys}


def fmt(m: Dict[str, Any]) -> str:
    return (f"mAP={m.get('mAP', 0) * 100:.2f} AP50={m.get('AP50', 0) * 100:.2f} AP75={m.get('AP75', 0) * 100:.2f} "
            f"AP95={m.get('AP95', 0) * 100:.2f} StrictF1={m.get('strict_micro_f1', 0) * 100:.2f} "
            f"Merge={m.get('merge_gt_rate', 0) * 100:.2f}%")


def stratified_subset(samples: List[Dict[str, Any]], n: int, seed: int) -> List[int]:
    """Pick `n` indices proportionally to doc_category (largest-remainder rounding), seeded."""
    by_cat: Dict[str, List[int]] = defaultdict(list)
    for i, s in enumerate(samples):
        by_cat[s.get("doc_category", "")].append(i)
    total = len(samples)
    quotas = {c: n * len(ix) / total for c, ix in by_cat.items()}
    alloc = {c: int(q) for c, q in quotas.items()}
    for c in sorted(quotas, key=lambda c: quotas[c] - alloc[c], reverse=True)[: n - sum(alloc.values())]:
        alloc[c] += 1
    rs = np.random.RandomState(seed)
    picked: List[int] = []
    for c in sorted(by_cat):
        picked += rs.choice(by_cat[c], size=alloc[c], replace=False).tolist()
    return sorted(picked)


def prune_ocr_cache(ds: SinglePageDocLayNetDataset, image_ids) -> None:
    """Keep only the needed pages' pdf_cells so DataLoader workers don't each load the 2.5 GB train cache."""
    ds.restrict_pdf_cells(image_ids)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True, choices=list(METHODS))
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--train-subset", type=int, default=1600, help="stratified train pages; 0 = full train split")
    ap.add_argument("--train-backbone", action="store_true", help="default: ResNet backbone frozen")
    ap.add_argument("--lr-backbone", type=float, default=1e-6)
    ap.add_argument("--lr-transformer", type=float, default=1e-5)
    ap.add_argument("--lr-new", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup-ratio", type=float, default=0.10)
    ap.add_argument("--max-grad-norm", type=float, default=0.1)
    ap.add_argument("--img-size", type=int, default=None, help="default: method config (1025)")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=261)
    ap.add_argument("--val-subset", type=int, default=300)
    ap.add_argument("--evals-per-epoch", type=int, default=2)
    ap.add_argument("--step0-eval", action="store_true", help="also evaluate the warm start on the valid subset")
    ap.add_argument("--ckpt-every", type=int, default=50, help="optimizer steps between last.pth saves")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--eval-only", action="store_true", help="evaluate pretrained/selected weights only")
    ap.add_argument("--final-splits", nargs="*", default=["test"], choices=["valid", "test"])
    ap.add_argument("--max-final-eval", type=int, default=None, help="debug only; default = full split")
    ap.add_argument("--output-dir", type=str, default=None)
    ap.add_argument("--run-name", type=str, default=None,
                    help="name for outputs/predictions/<run-name>/ (default: --method); use a new one so a "
                         "full-data run does not overwrite the subset run's exports")
    ap.add_argument("--extra", type=str, default="{}", help="JSON kwargs for the model builder")
    ap.add_argument("--nms-search", action="store_true",
                    help="choose post-hoc NMS (none / class-wise / agnostic, IoU 0.5/0.7) on the VALID subset by "
                         "mAP + strict F1, then re-run the final eval with it (raw results kept as *_raw)")
    args = ap.parse_args()

    spec = METHODS[args.method]
    ds_kwargs = dict(spec.get("ds_kwargs", {}))
    extra = dict(spec.get("extra", {})) | json.loads(args.extra)
    if not args.eval_only:
        extra["freeze_backbone"] = not args.train_backbone
    args.img_size = args.img_size or spec.get("img_size", 1025)
    out_dir = Path(args.output_dir) if args.output_dir else ROOT_DIR / "methods" / args.method
    weights_dir, report_dir = out_dir / "weights", out_dir / "report"
    weights_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    state_path = report_dir / "full_train_state.json"

    if sys.platform == "win32":
        # Keep Windows from idle-sleeping during the run (process-scoped, released on exit).
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    img_size = (args.img_size, args.img_size)
    t_run0 = time.perf_counter()

    print(f"[full_train] method={args.method} out={out_dir} img={args.img_size} bs={args.batch_size}x{args.grad_accum} "
          f"train_subset={args.train_subset or 'FULL'} backbone={'trained' if args.train_backbone else 'frozen'} "
          f"lr=({args.lr_backbone}, {args.lr_transformer}, {args.lr_new}) epochs={args.epochs}", flush=True)

    val_ds = SinglePageDocLayNetDataset(split="valid", source="local", img_size=img_size, use_ocr=True,
                                        augment=False, **ds_kwargs)
    rs = np.random.RandomState(args.seed)
    sub_idx = sorted(rs.choice(len(val_ds), size=min(args.val_subset, len(val_ds)), replace=False).tolist())
    if "valid" not in args.final_splits:
        prune_ocr_cache(val_ds, [val_ds.samples[i]["image_id"] for i in sub_idx])
    val_sub_loader = DataLoader(Subset(val_ds, sub_idx), batch_size=1, shuffle=False, num_workers=args.num_workers,
                                collate_fn=dino_collate_fn, persistent_workers=args.num_workers > 0)

    state: Dict[str, Any] = json.loads(state_path.read_text(encoding="utf-8")) if (args.resume and state_path.exists()) else {}
    state.setdefault("method", args.method)
    state.setdefault("config", vars(args) | {"model_kwargs": extra})
    state.setdefault("curve", [])

    model = build_model(args.method, device, load_pretrained=True, **extra)

    def subset_eval(tag: str, ep: int, p: int, n_seen: int, step: int, snap: bool = False,
                    post_nms=None) -> Dict[str, Any]:
        t0 = time.perf_counter()
        m = evaluate_full_metrics(model, val_sub_loader, device, desc=f"val-subset {tag}", apply_cell_snap=snap,
                                  post_nms=post_nms)
        rec = {"tag": tag, "epoch": ep, "pos": p, "samples_seen": n_seen, "step": step,
               "metrics": short_metrics(m), "eval_s": round(time.perf_counter() - t0, 1)}
        print(f"[val-subset {tag}] {fmt(m)} ({rec['eval_s']:.0f}s)", flush=True)
        return rec

    if args.eval_only and args.method == "dino_m2doc" and not any(c["tag"] == "pretrained" for c in state["curve"]):
        state["curve"].append(subset_eval("pretrained", 0, 0, 0, 0))
        write_json(state, state_path)

    if not args.eval_only and not state.get("train_done"):
        full_train_ds = SinglePageDocLayNetDataset(split="train", source="local", img_size=img_size, use_ocr=True,
                                                   augment=True, **ds_kwargs)
        if args.train_subset and args.train_subset < len(full_train_ds):
            tr_idx = stratified_subset(full_train_ds.samples, args.train_subset, args.seed)
        else:
            tr_idx = list(range(len(full_train_ds)))
        prune_ocr_cache(full_train_ds, [full_train_ds.samples[i]["image_id"] for i in tr_idx])
        train_ds = Subset(full_train_ds, tr_idx)
        cat_count: Dict[str, int] = defaultdict(int)
        for i in tr_idx:
            cat_count[full_train_ds.samples[i]["doc_category"]] += 1
        state["train_pages"] = {"n": len(tr_idx), "per_doc_category": dict(sorted(cat_count.items())),
                                "image_ids_sha": __import__("hashlib").sha1(
                                    ",".join(str(full_train_ds.samples[i]["image_id"]) for i in tr_idx).encode()
                                ).hexdigest()[:12]}
        write_json(state, state_path)
        print(f"[full_train] train pages: {len(tr_idx)} {dict(sorted(cat_count.items()))}", flush=True)

        n_train = len(train_ds)
        steps_per_epoch = math.ceil(n_train / (args.batch_size * args.grad_accum))
        total_steps = steps_per_epoch * args.epochs
        warmup_steps = max(1, int(total_steps * args.warmup_ratio))

        enable_encoder_checkpointing(model)
        groups = build_differential_param_groups(model, args.lr_backbone, args.lr_transformer, args.lr_new,
                                                 args.weight_decay,
                                                 new_module_keywords=DEFAULT_NEW_KEYWORDS + tuple(spec.get("new_keywords", ())))
        for g in groups:
            print(f"  group {g['name']:<12} {sum(p.numel() for p in g['params']) / 1e6:7.2f}M params @ lr={g['lr']:.1e}")
        optimizer = torch.optim.AdamW(groups)

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

        epoch, pos, global_step = 0, 0, 0
        last_ckpt = weights_dir / "last.pth"
        if args.resume and last_ckpt.exists():
            ck = torch.load(str(last_ckpt), map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model_state_dict"], strict=True)
            optimizer.load_state_dict(ck["optimizer_state_dict"])
            scheduler.load_state_dict(ck["scheduler_state_dict"])
            epoch, pos, global_step = int(ck["epoch"]), int(ck["pos"]), int(ck["global_step"])
            torch.set_rng_state(ck["torch_rng"])
            np.random.set_state(ck["np_rng"])
            print(f"[full_train] resumed: epoch={epoch} pos={pos}/{n_train} step={global_step}/{total_steps}", flush=True)
            del ck
        else:
            state["curve"] = []

        if args.step0_eval and epoch == 0 and pos == 0:
            state["curve"].append(subset_eval("step0", 0, 0, 0, 0))
            write_json(state, state_path)

        eval_points = [round(n_train * (q + 1) / args.evals_per_epoch) for q in range(args.evals_per_epoch)]
        done_evals = {(c["epoch"], c["pos"]) for c in state["curve"] if c["tag"] != "step0"}

        step_log = open(report_dir / "full_train_steps.csv", "a" if args.resume else "w", newline="", encoding="utf-8")
        step_writer = csv.writer(step_log)
        if step_log.tell() == 0:
            step_writer.writerow(["epoch", "pos", "step", "loss", "lr_backbone", "lr_transformer", "lr_new",
                                  "s_per_iter", "peak_vram_gb", "top_losses"])

        t_train0 = time.perf_counter()
        while epoch < args.epochs:
            sampler = PermutationSampler(n_train, args.seed + epoch, start=pos)
            loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=args.num_workers,
                                collate_fn=dino_collate_fn, persistent_workers=False,
                                prefetch_factor=4 if args.num_workers > 0 else None)
            set_train_mode(model)
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats(device)
            win_loss, win_n, win_t0 = 0.0, 0, time.perf_counter()
            sub_acc: Dict[str, float] = {}
            micro = 0

            for raw in loader:
                batch = _move_batch_to_device(raw, device)
                prepped = model.data_preprocessor(batch, training=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    loss_dict = model.loss(prepped["inputs"], prepped["data_samples"])
                    loss, subs = _sum_loss_dict(loss_dict)
                (loss / args.grad_accum).backward()
                micro += 1
                pos += len(raw["inputs"])
                win_loss += float(loss.detach().item())
                win_n += 1
                for k, v in subs.items():
                    if "." not in k:  # final-layer / encoder / new losses only
                        sub_acc[k] = sub_acc.get(k, 0.0) + v

                if micro % args.grad_accum == 0 or pos >= n_train:
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], args.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    global_step += 1
                    micro = 0
                    if global_step % args.ckpt_every == 0 or pos >= n_train:
                        atomic_save({
                            "epoch": epoch if pos < n_train else epoch + 1,
                            "pos": pos if pos < n_train else 0,
                            "global_step": global_step,
                            "model_state_dict": model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "scheduler_state_dict": scheduler.state_dict(),
                            "torch_rng": torch.get_rng_state(),
                            "np_rng": np.random.get_state(),
                        }, last_ckpt)

                if win_n >= args.log_every:
                    dt = (time.perf_counter() - win_t0) / win_n
                    remain = args.epochs * n_train - (epoch * n_train + pos)
                    lrs = {g["name"]: g["lr"] for g in optimizer.param_groups}
                    top = sorted(((k, v / win_n) for k, v in sub_acc.items()), key=lambda kv: -kv[1])[:6]
                    peak = torch.cuda.max_memory_allocated(device) / 1e9
                    print(f"[ep {epoch + 1} {pos:>6}/{n_train}] step {global_step}/{total_steps} "
                          f"loss={win_loss / win_n:.4f} {dt:.2f}s/it peak={peak:.2f}GB "
                          f"ETA={remain * dt / 60:.1f}min | " + " ".join(f"{k}={v:.3f}" for k, v in top), flush=True)
                    step_writer.writerow([epoch + 1, pos, global_step, round(win_loss / win_n, 5),
                                          lrs.get("backbone"), lrs.get("transformer"), lrs.get("new_modules"),
                                          round(dt, 3), round(peak, 2), json.dumps({k: round(v, 4) for k, v in top})])
                    step_log.flush()
                    win_loss, win_n, win_t0, sub_acc = 0.0, 0, time.perf_counter(), {}

                for q, point in enumerate(eval_points):
                    if pos == point and (epoch, pos) not in done_evals:
                        tag = f"ep{epoch + 1}_q{q + 1}"
                        rec = subset_eval(tag, epoch, pos, epoch * n_train + pos, global_step)
                        state["curve"].append(rec)
                        done_evals.add((epoch, pos))
                        trained = [c for c in state["curve"] if c["tag"] != "step0"]
                        if max(trained, key=lambda c: c["metrics"]["mAP"]) is rec:
                            atomic_save({"epoch": epoch + 1, "pos": pos, "tag": tag,
                                         "best_map_subset": rec["metrics"]["mAP"],
                                         "model_state_dict": model.state_dict()}, weights_dir / "best.pth")
                            state["best"] = {"tag": tag, "subset_mAP": rec["metrics"]["mAP"]}
                            print(f"[full_train] new best.pth ({tag})", flush=True)
                        write_json(state, state_path)
                        set_train_mode(model)
            epoch += 1
            pos = 0
        step_log.close()
        state["train_done"] = True
        state["train_minutes"] = round((time.perf_counter() - t_train0) / 60, 1)
        write_json(state, state_path)
        del optimizer, scheduler
        print(f"[full_train] training done in {state['train_minutes']} min", flush=True)

    # ---------------- final evaluation of the selected model ----------------
    if args.method != "dino_m2doc" and (weights_dir / "best.pth").exists():
        ck = torch.load(str(weights_dir / "best.pth"), map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state_dict"], strict=True)
        print(f"[full_train] final eval with best.pth ({ck.get('tag')})", flush=True)
        del ck
    model.eval()
    torch.cuda.empty_cache()

    use_snap = False
    if spec.get("try_cell_snap") and "cell_snap_choice" not in state:
        # Decide inference-time cell snapping on the VALID subset (never on test).
        plain = next((c for c in state["curve"] if c["tag"] == state.get("best", {}).get("tag")), None)
        snap_rec = subset_eval("best+cellsnap", -1, -1, -1, -1, snap=True)
        state["curve"].append(snap_rec)
        state["cell_snap_choice"] = bool(plain and snap_rec["metrics"]["mAP"] > plain["metrics"]["mAP"])
        write_json(state, state_path)
    use_snap = bool(state.get("cell_snap_choice", False))
    if spec.get("try_cell_snap"):
        print(f"[full_train] cell-snap at inference: {use_snap}", flush=True)

    post_nms = None
    if args.nms_search and "nms_choice" not in state:
        # Decide post-hoc NMS on the VALID subset (never on test): maximise mAP + strict micro-F1.
        def score(r):
            return r["metrics"]["mAP"] + r["metrics"]["strict_micro_f1"]
        plain = next((c for c in state["curve"] if c["tag"] == ("best+cellsnap" if use_snap else
                                                                  state.get("best", {}).get("tag"))), None)
        best_rec, best_cfg = plain, None
        for cfg_nms in ((0.5, False), (0.5, True), (0.7, False), (0.7, True)):
            tag = f"best+nms{cfg_nms[0]}{'-agnostic' if cfg_nms[1] else '-classwise'}"
            rec = next((c for c in state["curve"] if c["tag"] == tag), None)
            if rec is None:
                rec = subset_eval(tag, -1, -1, -1, -1, snap=use_snap, post_nms=cfg_nms)
                state["curve"].append(rec)
                write_json(state, state_path)
            if best_rec is None or score(rec) > score(best_rec):
                best_rec, best_cfg = rec, cfg_nms
        state["nms_choice"] = list(best_cfg) if best_cfg else None
        # keep the raw (no-NMS) final results for the report
        for split in args.final_splits:
            if f"final_{split}" in state:
                state[f"final_{split}_raw"] = state.pop(f"final_{split}")
                src = report_dir / f"{split}_full_eval.json"
                if src.exists():
                    src.replace(report_dir / f"{split}_full_eval_raw.json")
        write_json(state, state_path)
    if state.get("nms_choice"):
        post_nms = tuple(state["nms_choice"])
    print(f"[full_train] post-hoc NMS: {post_nms}", flush=True)

    for split in args.final_splits:
        ds = val_ds if split == "valid" else SinglePageDocLayNetDataset(
            split="test", source="local", img_size=img_size, use_ocr=True, augment=False, **ds_kwargs)
        ds_eval = Subset(ds, range(args.max_final_eval)) if args.max_final_eval else ds
        loader = DataLoader(ds_eval, batch_size=1, shuffle=False, num_workers=2, collate_fn=dino_collate_fn)
        t0 = time.perf_counter()
        dataset_name = "doclaynet_val" if split == "valid" else "doclaynet_test"
        _, m = run_inference_and_export(model, loader, args.run_name or args.method, dataset_name, device, apply_cell_snap=use_snap,
                                        save_report_path=report_dir / f"{split}_full_eval.json", post_nms=post_nms)
        print(f"[FULL {split.upper()}{' +cell-snap' if use_snap else ''}] {fmt(m)} "
              f"({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)
        state[f"final_{split}"] = short_metrics(m) | {"cell_snap": use_snap, "post_nms": post_nms,
                                                       "num_images": m.get("num_images")}
        write_json(state, state_path)
    state["total_minutes"] = round((time.perf_counter() - t_run0) / 60, 1)
    write_json(state, state_path)
    print("[full_train] DONE", flush=True)


if __name__ == "__main__":
    main()
