"""Training script for Method 23 — DEIM-DFINE-DocLayout (Pure-Vision Real-Time Detector)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from methods.method23.models.deim_dfine_doclayout import build_deim_dfine_doclayout
from src.common.splits import resolve as resolve_split


class PureVisionDocLayNetDataset(Dataset):
    """Loads local DocLayNet images + COCO annotations (0-based labels, normalized cxcywh)."""

    def __init__(self, split: str = "train", img_size: int = 640, max_samples: int | None = None) -> None:
        info = resolve_split(split)
        ann_path = ROOT_DIR / "datasets" / info.dataset / "processed" / "annotations" / f"{info.annotation}.json"
        self.img_dir = ROOT_DIR / "datasets" / info.dataset / "processed" / "images"
        raw = json.loads(ann_path.read_text(encoding="utf-8"))
        self.img_size = img_size
        cat_ids = sorted(c["id"] for c in raw["categories"])
        self.cat2idx = {cid: i for i, cid in enumerate(cat_ids)}
        self.anns_by_img: dict[int, list] = {img["id"]: [] for img in raw["images"]}
        for ann in raw["annotations"]:
            self.anns_by_img[ann["image_id"]].append(ann)
        self.images = raw["images"][:max_samples] if max_samples else raw["images"]

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        meta = self.images[idx]
        img = Image.open(self.img_dir / meta["file_name"]).convert("RGB")
        ow, oh = img.size
        resized = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1)

        boxes, labels = [], []
        for ann in self.anns_by_img[meta["id"]]:
            x, y, w, h = ann["bbox"]
            if w <= 1 or h <= 1:
                continue
            boxes.append([(x + 0.5 * w) / ow, (y + 0.5 * h) / oh, w / ow, h / oh])
            labels.append(self.cat2idx[ann["category_id"]])

        target = {
            "class_labels": torch.tensor(labels, dtype=torch.long),
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "image_id": meta["id"],
            "orig_size": (oh, ow),
        }
        return tensor, target


def collate_fn(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    targets = [b[1] for b in batch]
    return imgs, targets


def main() -> None:
    p = argparse.ArgumentParser(description="Train Method 23 (DEIM-DFINE-DocLayout)")
    p.add_argument("--pretrained", default="ustc-community/dfine-large-coco")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--img-size", type=int, default=640)
    p.add_argument("--max-train", type=int, default=None)
    p.add_argument("--output-dir", default=str(Path(__file__).resolve().parent))
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = PureVisionDocLayNetDataset("train", img_size=args.img_size, max_samples=args.max_train)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=2, collate_fn=collate_fn)

    model = build_deim_dfine_doclayout(pretrained_id=args.pretrained, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * len(loader))

    out_w = Path(args.output_dir) / "weights"
    out_w.mkdir(parents=True, exist_ok=True)

    model.train()
    for ep in range(1, args.epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        running = 0.0
        for step, (imgs, targets) in enumerate(tqdm(loader, desc=f"Epoch {ep}/{args.epochs}"), 1):
            imgs = imgs.to(device)
            lbls = [{"class_labels": t["class_labels"].to(device), "boxes": t["boxes"].to(device)} for t in targets]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(pixel_values=imgs, labels=lbls)
                loss = out.loss / args.grad_accum
            loss.backward()
            running += float(out.loss.detach().cpu())
            if step % args.grad_accum == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            scheduler.step()
        print(f"[Epoch {ep}] mean_loss={running / max(len(loader), 1):.4f}")
        torch.save({"model_state_dict": model.state_dict(), "pretrained": args.pretrained, "epoch": ep},
                   out_w / "best.pth")


if __name__ == "__main__":
    main()
