"""Baseline: fine-tune RT-DETRv2 docling-layout-heron trên 11 lớp DocLayNet, KHÔNG có book context.

Thiết lập giống Method10/Method11 (backbone đóng băng, LR 5e-5, warmup 5% + cosine, batch hiệu dụng 16,
bf16, RTDetrLoss chuẩn của HF), chỉ bỏ phần context -> dùng làm baseline so sánh.

- Train: các ảnh train đang có trên máy (datasets/doclaynet/processed/images/*.jpg) tại thời điểm bắt đầu.
  Danh sách được cố định trong <out>/train_snapshot.json; không tải thêm dữ liệu hay model (HF offline).
- Val:  datasets/doclaynet_val (validation.json), mAP COCO sau mỗi epoch (và epoch 0 = heron gốc).
- Test: datasets/doclaynet_test (test.json) với checkpoint có val mAP tốt nhất.

Chạy (docling_env):
  D:\\DLA\\docling_env\\Scripts\\python -u methods/heron_ft/train_heron_ft.py --epochs 3
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import RTDetrV2ForObjectDetection

from transformers.loss.loss_rt_detr import RTDetrLoss

from methods.method10.common import coco_eval, load_coco, load_image_640_tensor, to_coco_dets, topk_detections
# Dùng đúng hàm loss của Method11: HF 4.49 không tách query denoising khỏi logits/box chính khi tính loss
# (VFL bị đẩy lên ~15 thay vì ~0.4), còn hàm này tách đúng -> baseline so sánh công bằng với M10/M11.
from methods.method11.models.rtdetr_method11 import compute_objective_rtdetr_loss

import transformers.models.rt_detr_v2.modeling_rt_detr_v2 as _rtv2

_orig_dn_group = _rtv2.get_contrastive_denoising_training_group


def _dn_group_additive_mask(*args, **kwargs):
    """HF 4.49 trả về mask bool (True = cấm nhìn) nhưng attention lại CỘNG mask vào weights (True -> +1),
    nên query chính nhìn thấy query denoising (tạo từ box thật) khi train. Đổi sang mask cộng -inf."""
    q, b, mask, meta = _orig_dn_group(*args, **kwargs)
    if mask is not None and mask.dtype == torch.bool:
        mask = torch.zeros(mask.shape, dtype=torch.float32, device=mask.device).masked_fill(
            mask, torch.finfo(torch.float32).min)
    return q, b, mask, meta


DATA = ROOT / "datasets"
TRAIN_ANNO = DATA / "doclaynet" / "processed" / "annotations" / "train.json"
TRAIN_IMG = DATA / "doclaynet" / "processed" / "images"
VAL_ANNO = DATA / "doclaynet_val" / "processed" / "annotations" / "validation.json"
VAL_IMG = DATA / "doclaynet_val" / "processed" / "images"
TEST_ANNO = DATA / "doclaynet_test" / "processed" / "annotations" / "test.json"
TEST_IMG = DATA / "doclaynet_test" / "processed" / "images"
MODEL = "docling-project/docling-layout-heron"
NOPATH = Path("__no_640_cache__")


def log(msg: str, fh) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    fh.write(line + "\n")
    fh.flush()


class PageDataset(Dataset):
    def __init__(self, coco: dict, img_dir: Path, files: dict[int, str] | None = None):
        self.images = coco["images"]
        self.img_dir = img_dir
        self.files = files or {}
        self.anns: dict[int, list] = {}
        for a in coco["annotations"]:
            self.anns.setdefault(a["image_id"], []).append(a)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        img = self.images[idx]
        path = self.img_dir / self.files.get(img["id"], img["file_name"])
        pix = load_image_640_tensor(NOPATH, path)  # resize 640x640, [0,1], giống preprocessor của heron
        w, h = float(img["width"]), float(img["height"])
        boxes, cls = [], []
        for a in self.anns.get(img["id"], []):
            x, y, bw, bh = a["bbox"]
            if bw <= 0 or bh <= 0:
                continue
            boxes.append([(x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h])
            cls.append(int(a["category_id"]) - 1)  # DocLayNet 1..11 -> heron 0..10
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "class_labels": torch.tensor(cls, dtype=torch.long),
            "image_id": int(img["id"]),
            "orig_size": (int(h), int(w)),
        }
        return pix, target


def collate(batch):
    return torch.stack([b[0] for b in batch]), [b[1] for b in batch]


@torch.no_grad()
def evaluate(model, loader, coco_gt, device, desc, fh) -> dict:
    model.eval()
    dets, t0 = [], time.time()
    for k, (pix, targets) in enumerate(loader):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(pixel_values=pix.to(device, non_blocking=True))
        probs, boxes = out.logits.float().sigmoid(), out.pred_boxes.float()
        for i, t in enumerate(targets):
            c, s, b = topk_detections(probs[i], boxes[i], k=100)
            dets.extend(to_coco_dets(t["image_id"], c, s, b, *t["orig_size"]))
        if k % 200 == 0:
            log(f"  {desc}: batch {k}/{len(loader)}", fh)
    m = coco_eval(dets, coco_gt)
    m["eval_time_sec"] = round(time.time() - t0, 1)
    m["num_images"] = len(coco_gt["images"])
    return m


def subset(coco: dict, keep_ids: set[int]) -> dict:
    return {**coco, "images": [i for i in coco["images"] if i["id"] in keep_ids],
            "annotations": [a for a in coco["annotations"] if a["image_id"] in keep_ids]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4, help="batch hiệu dụng = bs * accum")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--min-lr", type=float, default=5e-6)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--train-backbone", action="store_true", help="mặc định backbone đóng băng như M10/M11")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-train", type=int, default=0, help="giới hạn số ảnh train (0 = tất cả, dùng để thử)")
    ap.add_argument("--max-eval", type=int, default=0, help="giới hạn số ảnh val/test (0 = tất cả)")
    ap.add_argument("--no-epoch0", action="store_true", help="bỏ đánh giá heron gốc trước khi train")
    ap.add_argument("--no-test", action="store_true")
    ap.add_argument("--init-ckpt", default="",
                    help="nạp trọng số từ checkpoint (vd. run_3ep/best.pt) để train tiếp; epoch đánh số nối tiếp")
    ap.add_argument("--keep-hf-dn-bug", action="store_true",
                    help="giữ lỗi mask denoising của HF 4.49 (điều kiện giống hệt lúc train M10/M11)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="methods/heron_ft/run_3ep")
    a = ap.parse_args()

    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    fh = open(out / "train.log", "a", encoding="utf-8")
    device = torch.device(a.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    log(f"Args: {vars(a)} | device={device}", fh)
    if not a.keep_hf_dn_bug:
        _rtv2.get_contrastive_denoising_training_group = _dn_group_additive_mask
        log("Đã vá mask denoising của HF (mask cộng -inf)", fh)
    else:
        log("GIỮ lỗi mask denoising của HF (giống điều kiện train M10/M11)", fh)

    # ---- dữ liệu train: cố định danh sách ảnh đang có trên máy ----
    snap_path = out / "train_snapshot.json"
    train_coco = load_coco(TRAIN_ANNO)
    if snap_path.exists():
        snap = json.load(open(snap_path, encoding="utf-8"))
        log(f"Dùng lại snapshot train: {len(snap)} ảnh", fh)
    else:
        on_disk = {p.stem: p.name for p in TRAIN_IMG.glob("*.jpg")}
        snap = {str(i["id"]): on_disk[Path(i["file_name"]).stem]
                for i in train_coco["images"] if Path(i["file_name"]).stem in on_disk}
        json.dump(snap, open(snap_path, "w", encoding="utf-8"))
        log(f"Tạo snapshot train: {len(snap)} / {len(train_coco['images'])} ảnh có trên máy", fh)
    keep = {int(k) for k in snap}
    if a.max_train:
        keep = set(sorted(keep)[: a.max_train])
    train_coco = subset(train_coco, keep)
    files = {int(k): v for k, v in snap.items()}
    books = {i.get("original_filename") for i in train_coco["images"]}
    log(f"Train: {len(train_coco['images'])} trang, {len(books)} sách, {len(train_coco['annotations'])} box", fh)

    val_coco, test_coco = load_coco(VAL_ANNO), load_coco(TEST_ANNO)
    if a.max_eval:
        val_coco = subset(val_coco, {i["id"] for i in val_coco["images"][: a.max_eval]})
        test_coco = subset(test_coco, {i["id"] for i in test_coco["images"][: a.max_eval]})
    log(f"Val: {len(val_coco['images'])} trang | Test: {len(test_coco['images'])} trang", fh)

    pin = device.type == "cuda"
    dl_kw = dict(num_workers=a.workers, pin_memory=pin, collate_fn=collate,
                 persistent_workers=a.workers > 0)
    train_dl = DataLoader(PageDataset(train_coco, TRAIN_IMG, files), batch_size=a.bs, shuffle=True,
                          drop_last=False, **dl_kw)
    val_dl = DataLoader(PageDataset(val_coco, VAL_IMG), batch_size=8, shuffle=False, **dl_kw)
    test_dl = DataLoader(PageDataset(test_coco, TEST_IMG), batch_size=8, shuffle=False, **dl_kw)

    # ---- model ----
    model = RTDetrV2ForObjectDetection.from_pretrained(MODEL, local_files_only=True).to(device)
    ep_off = 0
    if a.init_ckpt:
        ck0 = torch.load(ROOT / a.init_ckpt, map_location=device, weights_only=False)
        log(f"Nạp {a.init_ckpt}: {model.load_state_dict(ck0['model_state_dict'])} (epoch {ck0['epoch']}, "
            f"val mAP {ck0['val']['map']:.4f})", fh)
        ep_off = int(ck0["epoch"])
        del ck0
    if not a.train_backbone:
        for p in model.model.backbone.parameters():
            p.requires_grad = False
    params = [p for p in model.parameters() if p.requires_grad]
    n_tr, n_all = sum(p.numel() for p in params), sum(p.numel() for p in model.parameters())
    log(f"Tham số train: {n_tr:,} / {n_all:,} ({100 * n_tr / n_all:.1f}%), backbone "
        f"{'train' if a.train_backbone else 'đóng băng'}", fh)

    criterion = RTDetrLoss(model.config)

    def train_loss(pix, labels):
        o = model.model(pixel_values=pix, labels=labels)
        oc, ob = o.intermediate_logits, o.intermediate_reference_points
        return compute_objective_rtdetr_loss(
            criterion=criterion, logits=oc[:, -1], labels=labels, device=pix.device, pred_boxes=ob[:, -1],
            config=model.config, outputs_class=oc, outputs_coord=ob, enc_topk_logits=o.enc_topk_logits,
            enc_topk_bboxes=o.enc_topk_bboxes, denoising_meta_values=o.denoising_meta_values)

    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    steps_per_epoch = math.ceil(len(train_dl) / a.accum)
    total, warm = steps_per_epoch * a.epochs, max(1, int(steps_per_epoch * a.epochs * a.warmup))

    def lr_lambda(step):
        if step < warm:
            return (step + 1) / warm
        prog = (step - warm) / max(1, total - warm)
        return a.min_lr / a.lr + (1 - a.min_lr / a.lr) * 0.5 * (1 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    hist_path = out / "history.json"
    history = {"args": vars(a), "train_pages": len(train_coco["images"]), "epoch0": None, "epochs": []}
    if not a.no_epoch0:
        m = evaluate(model, val_dl, val_coco, device, "Val ep0", fh)
        history["epoch0"] = m
        log(f"Epoch 0 (heron gốc) | val mAP {m['map']:.4f} AP50 {m['map50']:.4f} AP75 {m['map75']:.4f}", fh)
        json.dump(history, open(hist_path, "w"), indent=2)

    best = -1.0
    for ep_local in range(1, a.epochs + 1):
        ep = ep_off + ep_local
        model.train()
        if not a.train_backbone:
            model.model.backbone.eval()
        t0, seen, run = time.time(), 0, {"loss": 0.0, "loss_vfl": 0.0, "loss_bbox": 0.0, "loss_giou": 0.0}
        opt.zero_grad(set_to_none=True)
        for step, (pix, targets) in enumerate(train_dl, start=1):
            labels = [{"boxes": t["boxes"].to(device), "class_labels": t["class_labels"].to(device)} for t in targets]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss, loss_dict = train_loss(pix.to(device, non_blocking=True), labels)
            (loss / a.accum).backward()
            if step % a.accum == 0 or step == len(train_dl):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
            seen += pix.shape[0]
            run["loss"] += float(loss.detach())
            for k in ("loss_vfl", "loss_bbox", "loss_giou"):
                run[k] += float(loss_dict.get(k, 0.0))
            if step % 50 == 0 or step == len(train_dl):
                ips = seen / (time.time() - t0)
                eta = (len(train_dl.dataset) - seen) / max(ips, 1e-6)
                log(f"Epoch {ep}/{ep_off + a.epochs} step {step}/{len(train_dl)} | loss {run['loss'] / step:.4f} "
                    f"| lr {opt.param_groups[0]['lr']:.2e} | {ips:.1f} ảnh/s | còn ~{eta / 60:.1f} phút", fh)
        train_sec = time.time() - t0
        m = evaluate(model, val_dl, val_coco, device, f"Val ep{ep}", fh)
        row = {"epoch": ep, **{k: v / max(1, len(train_dl)) for k, v in run.items()},
               "val": m, "train_sec": round(train_sec, 1),
               "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if pin else 0.0}
        history["epochs"].append(row)
        log(f"Epoch {ep} | loss {row['loss']:.4f} | val mAP {m['map']:.4f} AP50 {m['map50']:.4f} "
            f"AP75 {m['map75']:.4f} | train {train_sec / 60:.1f} phút", fh)
        torch.save({"epoch": ep, "model_state_dict": model.state_dict(), "val": m}, out / "last.pt")
        if m["map"] > best:
            best = m["map"]
            torch.save({"epoch": ep, "model_state_dict": model.state_dict(), "val": m}, out / "best.pt")
            log(f"  -> best mới (val mAP {best:.4f})", fh)
        json.dump(history, open(hist_path, "w"), indent=2)

    if not a.no_test:
        ck = torch.load(out / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        m = evaluate(model, test_dl, test_coco, device, "Test", fh)
        m["best_epoch"] = ck["epoch"]
        history["test"] = m
        json.dump(history, open(hist_path, "w"), indent=2)
        log(f"TEST (best epoch {ck['epoch']}) | mAP {m['map']:.4f} AP50 {m['map50']:.4f} AP75 {m['map75']:.4f}", fh)
        log("Per-class: " + ", ".join(f"{k} {v['ap']:.3f}" for k, v in m["per_category"].items()), fh)
    log("Xong.", fh)


if __name__ == "__main__":
    main()
