"""Build the coarse per-page predictions that the Book-Context methods (26, 27, 29, 31) read.

`BookContextStore` expects `base_preds_{train,val,test}.pt` = {image_id: float32 [K, 6] (cls, score, cx, cy, w, h)}
with cls in 0..10 (DocLayNet order) and box coordinates normalised to the page. The original caches (RT-DETR
Method 8/9) are not on this machine, so they are rebuilt here from the pretrained DINO+M2Doc baseline:

* test  : read from the baseline's exported predictions (outputs/predictions/dino_m2doc/doclaynet_test, score >= 0.30).
* train : only the pages a `full_train.py --train-subset N` run can touch: the N stratified pages, their t±1/t±2
          neighbours (Method 31), the 5 evenly spaced anchor pages of each book (Method 29) and up to `--per-book`
          other random pages of each book (book-level mean priors of Methods 26/27).
* valid : the same for the 300-page valid subset used for checkpoint selection.

All splits use the same model and the same 0.30 threshold, so the priors seen in training and at test time match.
Also writes `test_book_meta.json` (original_filename / page_no for each test page, from the raw parquet) because the
local test.json has no book information.

Usage: python methods/dino_common/build_base_preds.py --train-subset 700
"""

from __future__ import annotations

import argparse
import glob
import json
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

from methods.dino_common.full_train import build_model, stratified_subset  # noqa: E402
from methods.dino_common.doclaynet_dataset import SinglePageDocLayNetDataset, dino_collate_fn  # noqa: E402
from methods.dino_common.trainer import _move_batch_to_device  # noqa: E402

CACHE_DIR = ROOT_DIR / "methods" / "dino_common" / "cache"
TEST_META = ROOT_DIR / "datasets" / "doclaynet_test" / "processed" / "annotations" / "test_book_meta.json"
THR = 0.30


def write_test_book_meta() -> dict:
    """Row i of the raw test parquet == i-th smallest image id of the local test.json (checked on doc_category)."""
    if TEST_META.exists():
        return json.loads(TEST_META.read_text(encoding="utf-8"))
    import pyarrow.parquet as pq

    rows = []
    for f in sorted(glob.glob(str(ROOT_DIR / "datasets/doclaynet/raw/data/test-*.parquet"))):
        rows += pq.read_table(f, columns=["metadata"]).column("metadata").to_pylist()
    images = json.loads((TEST_META.parent / "test.json").read_text(encoding="utf-8"))["images"]
    images = sorted(images, key=lambda im: im["id"])
    assert len(rows) == len(images), (len(rows), len(images))
    bad = sum(r["doc_category"] != im["doc_category"] for r, im in zip(rows, images))
    assert bad == 0, f"{bad} doc_category mismatches between parquet rows and test.json ids"
    meta = {str(im["id"]): {"original_filename": r["original_filename"], "page_no": int(r["page_no"]),
                            "num_pages": int(r["num_pages"]), "collection": r["collection"]}
            for r, im in zip(rows, images)}
    TEST_META.write_text(json.dumps(meta), encoding="utf-8")
    print(f"[book-meta] wrote {TEST_META} ({len(meta)} pages, {len({m['original_filename'] for m in meta.values()})} books)")
    return meta


def needed_ids(images: list, targets: list, per_book: int, seed: int) -> set:
    by_book = defaultdict(list)
    for im in images:
        by_book[im.get("original_filename", "")].append((int(im.get("page_no", im["id"])), int(im["id"])))
    for b in by_book:
        by_book[b].sort()
    id2book = {int(im["id"]): im.get("original_filename", "") for im in images}
    rs = np.random.RandomState(seed)
    out = set(targets)
    for t in targets:  # Method 31 window t±1, t±2
        pages = by_book[id2book[t]]
        pos = [p for _, p in pages].index(t)
        out |= {pages[j][1] for j in range(pos - 2, pos + 3) if 0 <= j < len(pages)}
    for b in sorted({id2book[t] for t in targets}):
        pids = [p for _, p in by_book[b]]
        out |= {pids[i] for i in np.linspace(0, len(pids) - 1, num=min(5, len(pids)), dtype=int)}  # Method 29 anchors
        rest = [p for p in pids if p not in out]
        if rest:  # Methods 26/27 book-level priors
            out |= set(rs.choice(rest, size=min(per_book, len(rest)), replace=False).tolist())
    return out


@torch.no_grad()
def predict(model, ds: SinglePageDocLayNetDataset, idx: list, device, desc: str) -> dict:
    loader = DataLoader(Subset(ds, idx), batch_size=1, shuffle=False, num_workers=2, collate_fn=dino_collate_fn)
    out, t0 = {}, time.time()
    for k, raw in enumerate(loader):
        batch = _move_batch_to_device(raw, device)
        prepped = model.data_preprocessor(batch, training=False)
        results = model.predict(prepped["inputs"], prepped["data_samples"], rescale=False)
        for dsm, res in zip(batch["data_samples"], results):
            h, w = dsm.metainfo["img_shape"][:2]
            p = res.pred_instances
            keep = p.scores >= THR
            b = p.bboxes[keep].float().cpu().numpy()
            rows = np.zeros((len(b), 6), dtype=np.float32)
            if len(b):
                rows[:, 0] = p.labels[keep].cpu().numpy()
                rows[:, 1] = p.scores[keep].float().cpu().numpy()
                rows[:, 2] = (b[:, 0] + b[:, 2]) / 2 / w
                rows[:, 3] = (b[:, 1] + b[:, 3]) / 2 / h
                rows[:, 4] = (b[:, 2] - b[:, 0]) / w
                rows[:, 5] = (b[:, 3] - b[:, 1]) / h
            out[int(dsm.metainfo["img_id"])] = np.clip(rows, 0, None)
        if (k + 1) % 200 == 0:
            el = time.time() - t0
            print(f"[{desc}] {k + 1}/{len(idx)} {el / (k + 1):.2f}s/page ETA {(len(idx) - k - 1) * el / (k + 1) / 60:.0f} min",
                  flush=True)
    return out


def from_exports() -> dict:
    out = {}
    for f in (ROOT_DIR / "outputs/predictions/dino_m2doc/doclaynet_test").glob("*.json"):
        rec = json.loads(f.read_text(encoding="utf-8"))
        W, H = float(rec["width"]), float(rec["height"])
        rows = [[d["category_id"] - 1, d["score"], (d["bbox"][0] + d["bbox"][2] / 2) / W,
                 (d["bbox"][1] + d["bbox"][3] / 2) / H, d["bbox"][2] / W, d["bbox"][3] / H]
                for d in rec["detections"] if d["score"] >= THR]
        out[int(rec["image_id"])] = np.asarray(rows, dtype=np.float32).reshape(-1, 6)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-subset", type=int, default=700)
    ap.add_argument("--val-subset", type=int, default=300)
    ap.add_argument("--per-book", type=int, default=6)
    ap.add_argument("--seed", type=int, default=261)
    ap.add_argument("--splits", nargs="*", default=["test", "valid", "train"])
    args = ap.parse_args()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    write_test_book_meta()

    if "test" in args.splits and not (CACHE_DIR / "base_preds_test.pt").exists():
        preds = from_exports()
        torch.save(preds, CACHE_DIR / "base_preds_test.pt")
        print(f"[test] {len(preds)} pages from dino_m2doc exports")

    device = torch.device("cuda")
    model = None
    for split, tag in (("valid", "val"), ("train", "train")):
        dst = CACHE_DIR / f"base_preds_{tag}.pt"
        if split not in args.splits or dst.exists():
            continue
        ds = SinglePageDocLayNetDataset(split=split, source="local", img_size=(1025, 1025), use_ocr=True, augment=False)
        coco_imgs = [{"id": s["image_id"], **{k: s.get(k) for k in ("original_filename", "page_no")}} for s in ds.samples]
        if any(im.get("original_filename") is None for im in coco_imgs):  # samples may not carry book fields
            ann = {"valid": "datasets/doclaynet_val/processed/annotations/validation.json",
                   "train": "datasets/doclaynet/processed/annotations/train.json"}[split]
            meta = {im["id"]: im for im in json.loads((ROOT_DIR / ann).read_text(encoding="utf-8"))["images"]}
            coco_imgs = [{"id": s["image_id"], "original_filename": meta[s["image_id"]]["original_filename"],
                          "page_no": meta[s["image_id"]]["page_no"]} for s in ds.samples]
        if split == "valid":  # identical to full_train.py's selection
            sub = sorted(np.random.RandomState(args.seed).choice(len(ds), size=min(args.val_subset, len(ds)),
                                                                 replace=False).tolist())
        else:
            sub = stratified_subset(ds.samples, args.train_subset, args.seed)
        targets = [int(ds.samples[i]["image_id"]) for i in sub]
        need = needed_ids(coco_imgs, targets, args.per_book, args.seed)
        id2idx = {int(s["image_id"]): i for i, s in enumerate(ds.samples)}
        idx = sorted(id2idx[i] for i in need)
        ds.restrict_pdf_cells([ds.samples[i]["image_id"] for i in idx])
        print(f"[{split}] {len(targets)} target pages -> {len(idx)} pages to predict", flush=True)
        if model is None:
            model = build_model("dino_m2doc", device, load_pretrained=True)
            model.eval()
        preds = predict(model, ds, idx, device, split)
        torch.save(preds, dst)
        print(f"[{split}] saved {dst} ({len(preds)} pages)", flush=True)
        del ds


if __name__ == "__main__":
    main()
