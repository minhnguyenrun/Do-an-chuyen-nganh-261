"""Inference script for Method 23 — DEIM-DFINE-DocLayout (exports standard COCO JSON predictions)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from methods.method23.models.deim_dfine_doclayout import build_deim_dfine_doclayout
from methods.method23.train import PureVisionDocLayNetDataset
from src.common.splits import resolve as resolve_split


def main() -> None:
    p = argparse.ArgumentParser(description="Run inference for Method 23 (DEIM-DFINE-DocLayout)")
    p.add_argument("--split", default="valid", choices=["train", "valid", "test"])
    p.add_argument("--checkpoint", default=str(Path(__file__).resolve().parent / "weights" / "best.pth"))
    p.add_argument("--pretrained", default="ustc-community/dfine_large_coco")
    p.add_argument("--threshold", type=float, default=0.30)
    p.add_argument("--img-size", type=int, default=640)
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split_info = resolve_split(args.split)
    ds = PureVisionDocLayNetDataset(args.split, img_size=args.img_size, max_samples=args.limit)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    pretrained = ckpt.get("pretrained", args.pretrained)
    model = build_deim_dfine_doclayout(pretrained_id=pretrained, device=device, use_reading_order_aux=False)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)
    model.eval()

    # Map 0-based index -> official DocLayNet category_id (1..11)
    idx2cat = {i: cid for cid, i in ds.cat2idx.items()}
    out_dir = ROOT_DIR / "outputs" / "predictions" / "method23" / split_info.dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for i in tqdm(range(len(ds)), desc=f"Method 23 infer ({args.split})"):
            img_t, target = ds[i]
            oh, ow = target["orig_size"]
            t0 = time.perf_counter()
            out = model(pixel_values=img_t.unsqueeze(0).to(device))
            elapsed = time.perf_counter() - t0

            probs = out.logits[0].sigmoid()
            scores, labels = probs.max(dim=-1)
            boxes = out.pred_boxes[0]  # cxcywh normalized
            dets = []
            for sc, lb, bx in zip(scores.tolist(), labels.tolist(), boxes.tolist()):
                if sc < args.threshold:
                    continue
                cx, cy, w, h = bx
                x1 = max(0.0, (cx - 0.5 * w) * ow)
                y1 = max(0.0, (cy - 0.5 * h) * oh)
                bw = min(ow - x1, w * ow)
                bh = min(oh - y1, h * oh)
                dets.append({
                    "category_id": idx2cat[lb],
                    "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                    "score": round(float(sc), 5),
                })
            rec = {"image_id": target["image_id"], "inference_time_s": round(elapsed, 5), "detections": dets}
            (out_dir / f"{target['image_id']}.json").write_text(json.dumps(rec), encoding="utf-8")

    print(f"Exported {len(ds)} prediction files to {out_dir}")


if __name__ == "__main__":
    main()
