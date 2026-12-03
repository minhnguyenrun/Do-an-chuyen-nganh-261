"""Training script for Method 19 — StructRel-DINO (Multi-Task Layout + Intra-Page Relations)."""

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
from methods.dino_common.trainer import train_dino_method
from methods.method19.models.struct_rel_dino import build_struct_rel_dino


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Method 19 (StructRel-DINO)")
    p.add_argument("--source", choices=["local", "hf"], default="local")
    p.add_argument("--weights", type=str, default=None)
    p.add_argument("--output-dir", type=str, default=str(Path(__file__).resolve().parent))
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr-backbone", type=float, default=1e-5)
    p.add_argument("--lr-transformer", type=float, default=5e-5)
    p.add_argument("--lr-new", type=float, default=2e-4)
    p.add_argument("--rel-loss-weight", type=float, default=0.5)
    p.add_argument("--with-geo-bias", action="store_true", help="Also enable Method 15 2D Geometric Relation Bias")
    p.add_argument("--img-size", type=int, default=1025)
    p.add_argument("--max-train", type=int, default=None)
    p.add_argument("--max-val", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--freeze-backbone", action="store_true")
    p.add_argument("--no-ocr", action="store_true")
    p.add_argument("--no-resume", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = SinglePageDocLayNetDataset(
        split="train",
        source=args.source,
        img_size=(args.img_size, args.img_size),
        max_samples=args.max_train,
        use_ocr=not args.no_ocr,
        augment=True,
    )
    val_ds = SinglePageDocLayNetDataset(
        split="valid",
        source=args.source,
        img_size=(args.img_size, args.img_size),
        max_samples=args.max_val,
        use_ocr=not args.no_ocr,
        augment=False,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=dino_collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=dino_collate_fn)

    model = build_struct_rel_dino(
        weights_path=args.weights,
        device=device,
        freeze_backbone=args.freeze_backbone,
        with_geo_bias=args.with_geo_bias,
        rel_loss_weight=args.rel_loss_weight,
    )

    train_dino_method(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        output_dir=Path(args.output_dir),
        epochs=args.epochs,
        lr_backbone=args.lr_backbone,
        lr_transformer=args.lr_transformer,
        lr_new=args.lr_new,
        grad_accum=args.grad_accum,
        device=device,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
