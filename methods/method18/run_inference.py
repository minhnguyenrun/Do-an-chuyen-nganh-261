"""Inference script for Method 18 — HiRes5S-DINO."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from methods.dino_common.doclaynet_dataset import SinglePageDocLayNetDataset, dino_collate_fn
from methods.dino_common.trainer import run_inference_and_export
from methods.method18.models.hires5s_dino import build_hires5s_dino
from src.common.splits import resolve as resolve_split


def main() -> None:
    p = argparse.ArgumentParser(description="Run inference for Method 18 (HiRes5S-DINO)")
    p.add_argument("--backbone-mode", choices=["resnet50_5scale", "timm_5scale"], default="resnet50_5scale")
    p.add_argument("--timm-backbone", type=str, default="convnext_small.fb_in22k_ft_in1k_384")
    p.add_argument("--split", default="valid", choices=["train", "valid", "test"])
    p.add_argument("--source", choices=["local", "hf"], default="local")
    p.add_argument("--checkpoint", type=str, default=str(Path(__file__).resolve().parent / "weights" / "best.pth"))
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--threshold", type=float, default=0.3)
    p.add_argument("--img-size", type=int, default=896)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split_info = resolve_split(args.split)

    ds = SinglePageDocLayNetDataset(
        split=args.split,
        source=args.source,
        img_size=(args.img_size, args.img_size),
        max_samples=args.limit,
        use_ocr=(args.backbone_mode == "resnet50_5scale"),
    )
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=dino_collate_fn)

    model = build_hires5s_dino(
        backbone_mode=args.backbone_mode,
        timm_backbone_name=args.timm_backbone,
        device=device,
        load_pretrained=False,
        auto_download=False,
    )
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)
    model.to(device)

    run_inference_and_export(
        model=model,
        loader=loader,
        method_name="method18",
        dataset_name=split_info.dataset,
        device=device,
        f1_score_thr=args.threshold,
        save_report_path=Path(__file__).resolve().parent / "report" / f"{args.split}_full_eval.json",
    )


if __name__ == "__main__":
    main()
