"""Build the per-book frozen-backbone feature memmaps that Method 28 (BookFeat-DINO) reads.

`BookContextStore(mode="book_feat")` loads `C:/doclaynet_cache/method10/full_book_ctx_{train,val,test}.npy` + index
(one float16 row per book = mean of heron RT-DETRv2 frozen backbone features [256x80x80, 256x40x40, 256x20x20]
over the book's pages, keyed by `original_filename`). Only the test file existed here and it was built without book
info (one row for the whole split), so all three are rebuilt with Method 10's own `precompute_backbone_book_context`.

Pages averaged per book: test = all pages; train/valid = the same page set as build_base_preds.py (the training /
valid-subset targets, their neighbours, 5 anchor pages and up to --per-book other pages of each touched book).
Note: the book mean includes the current page (Method 10's design); it is unlabeled image features only.

Usage: python methods/dino_common/build_book_feat_cache.py --train-subset 700
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from methods.dino_common.build_base_preds import TEST_META, needed_ids, write_test_book_meta  # noqa: E402
from methods.dino_common.full_train import stratified_subset  # noqa: E402

SPLITS = {  # split -> (annotation json, image dir, cache tag)
    "train": ("datasets/doclaynet/processed/annotations/train.json", "datasets/doclaynet/processed/images", "train"),
    "valid": ("datasets/doclaynet_val/processed/annotations/validation.json", "datasets/doclaynet_val/processed/images", "val"),
    "test": ("datasets/doclaynet_test/processed/annotations/test.json", "datasets/doclaynet_test/processed/images", "test"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-subset", type=int, default=700)
    ap.add_argument("--val-subset", type=int, default=300)
    ap.add_argument("--per-book", type=int, default=6)
    ap.add_argument("--seed", type=int, default=261)
    ap.add_argument("--splits", nargs="*", default=["test", "valid", "train"])
    args = ap.parse_args()

    from methods.method10.dataset import precompute_backbone_book_context
    from methods.method10.models.rtdetr_method10 import BackboneContextRTDetrMethod10

    device = torch.device("cuda")
    model = BackboneContextRTDetrMethod10().to(device).eval()
    write_test_book_meta()
    for split in args.splits:
        ann, img_dir, tag = SPLITS[split]
        images = sorted(json.loads((ROOT_DIR / ann).read_text(encoding="utf-8"))["images"], key=lambda im: im["id"])
        if split == "test":
            meta = json.loads(TEST_META.read_text(encoding="utf-8"))
            images = [dict(im, **meta[str(im["id"])]) for im in images]
            use = images
        else:
            # same page order / sampling as SinglePageDocLayNetDataset + full_train.py (json order)
            raw = json.loads((ROOT_DIR / ann).read_text(encoding="utf-8"))["images"]
            if split == "valid":
                sub = sorted(np.random.RandomState(args.seed).choice(len(raw), size=args.val_subset, replace=False).tolist())
            else:
                sub = stratified_subset([{"doc_category": im.get("doc_category", "")} for im in raw], args.train_subset, args.seed)
            need = needed_ids(raw, [int(raw[i]["id"]) for i in sub], args.per_book, args.seed)
            use = [im for im in raw if int(im["id"]) in need]
        cache = Path("C:/doclaynet_cache/method10")
        for suffix in ("npy", "json"):  # force a rebuild (old test cache had no book info)
            f = cache / (f"full_book_ctx_{tag}.npy" if suffix == "npy" else f"full_book_ctx_index_{tag}.json")
            if f.exists():
                f.unlink()
        print(f"[book_feat/{split}] {len(use)} pages, {len({im['original_filename'] for im in use})} books", flush=True)
        precompute_backbone_book_context(use, ROOT_DIR / "nonexistent_640", ROOT_DIR / img_dir, model, split=tag,
                                         batch_size=16, prefix="full_", device=device)


if __name__ == "__main__":
    main()
