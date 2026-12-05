"""Inference script for Method 30 — BookTypo-DINO."""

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
from methods.method30.models.book_typo_dino import build_book_typo_dino
from src.common.splits import resolve as resolve_split


def main() -> None:
    p = argparse.ArgumentParser(description="Run inference for Method 30 (BookTypo-DINO)")
    p.add_argument("--split", default="valid", choices=["train", "valid", "test"])
    p.add_argument("--checkpoint", type=str, default=str(Path(__file__).resolve().parent / "weights" / "best.pth"))
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--threshold", type=float, default=0.3)
    p.add_argument("--img-size", type=int, default=1025)
    p.add_argument("--cell-snap", action="store_true", help="Enable OCR cell-snapping post-processing")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split_info = resolve_split(args.split)
    ds = SinglePageDocLayNetDataset(
        split=args.split, source="local", img_size=(args.img_size, args.img_size),
        max_samples=args.limit, use_ocr=True, book_context_mode="book_typo",
    )
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=dino_collate_fn)

    model = build_book_typo_dino(device=device, load_pretrained=False, auto_download=False)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)
    model.to(device)

    run_inference_and_export(
        model=model, loader=loader, method_name="method30", dataset_name=split_info.dataset,
        device=device, f1_score_thr=args.threshold, use_cell_snap=args.cell_snap,
        save_report_path=Path(__file__).resolve().parent / "report" / f"{args.split}_full_eval.json",
    )


if __name__ == "__main__":
    main()
