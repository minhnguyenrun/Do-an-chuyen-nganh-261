"""Bổ sung đầy đủ bản DocLayNet-v1.2 local: ảnh PNG của mọi trang + cache pdf_cells.

Khác với download_doclaynet.py (tải/ghi đè annotation theo shard), script này chỉ
*bổ sung phần còn thiếu* và giữ nguyên những gì đã có:

- train      : tải từng shard parquet (72 shard, ~33 GB), trích ảnh `<image_id>.png`
               còn thiếu vào datasets/doclaynet/processed/images, rồi xoá shard ngay
               (chỉ cần ~1.5 GB tạm). train.json (69,375 trang) và
               raw/data/.pdf_cells_cache_train.pkl đã đầy đủ nên không đụng tới.
- validation : dùng 7 shard raw đã có (giữ lại vì M2Doc đọc chúng), trích ảnh còn
               thiếu, dựng lại validation.json đủ 6,489 trang (kèm original_filename,
               page_no... để dùng được book-context) và ghi
               raw/data/.pdf_cells_cache_validation.pkl (định dạng giống cache test:
               {image_id: (boxes_xyxy, texts)} theo toạ độ ảnh 1025 px).
- test       : chỉ kiểm tra đủ 4,999 ảnh.

Chạy lại được (resume): shard đã xong được ghi ở
processed/annotations/_shards_png/<shard>.json.

Usage:
    python scripts/download_datasets/complete_doclaynet.py --splits validation train test
"""

from __future__ import annotations

import argparse
import io
import json
import os
import pickle
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ID = "docling-project/DocLayNet-v1.2"
ROOT = Path(__file__).resolve().parents[2]
DATASETS = ROOT / "datasets"
RAW_DATA = DATASETS / "doclaynet" / "raw" / "data"
SPLIT_DIRS = {"train": "doclaynet", "validation": "doclaynet_val", "test": "doclaynet_test"}
EXPECTED = {"train": 69375, "validation": 6489, "test": 4999}
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
CATEGORIES = [
    {"id": i + 1, "name": n}
    for i, n in enumerate(
        ["Caption", "Footnote", "Formula", "List-item", "Page-footer", "Page-header",
         "Picture", "Section-header", "Table", "Text", "Title"]
    )
]


def processed(split: str) -> Path:
    return DATASETS / SPLIT_DIRS[split] / "processed"


def done_record(split: str, shard: str) -> Path:
    return processed(split) / "annotations" / "_shards_png" / f"{Path(shard).stem}.json"


def list_shards(split: str) -> list[str]:
    files = HfApi().list_repo_files(REPO_ID, repo_type="dataset")
    return sorted(f for f in files if f.startswith(f"data/{split}-") and f.endswith(".parquet"))


def download(shard: str, attempts: int = 6) -> Path:
    local = RAW_DATA.parent / shard
    if local.exists():
        return local
    for attempt in range(1, attempts + 1):
        try:
            return Path(hf_hub_download(REPO_ID, shard, repo_type="dataset", local_dir=str(RAW_DATA.parent)))
        except Exception as e:  # network hiccups: retry with backoff
            if attempt == attempts:
                raise
            print(f"[download] {shard} lỗi lần {attempt}: {e}; thử lại sau {20 * attempt}s", flush=True)
            time.sleep(20 * attempt)
    raise RuntimeError("unreachable")


def write_png(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(".tmp")
    if data[:8] == PNG_MAGIC:
        tmp.write_bytes(data)
    else:
        Image.open(io.BytesIO(data)).convert("RGB").save(tmp, format="PNG")
    os.replace(tmp, path)


def flatten_cells(cells) -> tuple[list[list[float]], list[str]]:
    """pdf_cells là list-of-lists (nhóm theo box) các {bbox: xywh, text}. Trả về xyxy + text."""
    boxes, texts = [], []
    for group in cells or []:
        for cell in group or []:
            b, t = cell.get("bbox"), cell.get("text")
            if b and len(b) == 4 and t:
                x, y, w, h = (float(v) for v in b)
                boxes.append([x, y, x + w, y + h])
                texts.append(str(t))
    return boxes, texts


def process_shard(split: str, shard_path: Path, want_meta: bool) -> dict:
    img_dir = processed(split) / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    cols = ["image", "metadata"] + (["bboxes", "category_id", "area", "pdf_cells"] if want_meta else [])
    pf = pq.ParquetFile(str(shard_path))
    written = skipped = 0
    images, anns, cells = [], [], {}
    pool = ThreadPoolExecutor(max_workers=6)
    futures = []
    for batch in pf.iter_batches(batch_size=64, columns=cols):
        for row in batch.to_pylist():
            meta = row["metadata"]
            image_id = int(meta["image_id"])
            path = img_dir / f"{image_id}.png"
            if path.exists() and path.stat().st_size > 0:
                skipped += 1
            else:
                futures.append(pool.submit(write_png, path, row["image"]["bytes"]))
                written += 1
            if want_meta:
                images.append({
                    "id": image_id,
                    "file_name": f"{image_id}.png",
                    "width": int(meta["coco_width"]),
                    "height": int(meta["coco_height"]),
                    "doc_category": meta.get("doc_category"),
                    "original_filename": meta.get("original_filename"),
                    "page_no": meta.get("page_no"),
                    "num_pages": meta.get("num_pages"),
                    "collection": meta.get("collection"),
                })
                for bbox, cid, area in zip(row["bboxes"], row["category_id"], row["area"]):
                    anns.append({"image_id": image_id, "category_id": int(cid),
                                 "bbox": [float(v) for v in bbox], "area": float(area)})
                boxes, texts = flatten_cells(row["pdf_cells"])
                if boxes:
                    cells[image_id] = (boxes, texts)
    for f in futures:
        f.result()
    pool.shutdown()
    return {"written": written, "skipped": skipped, "rows": pf.metadata.num_rows,
            "images": images, "annotations": anns, "cells": cells}


def complete_split(split: str, delete_raw: bool, prefetch: int) -> None:
    shards = list_shards(split)
    want_meta = split == "validation"
    pending = [s for s in shards if want_meta or not done_record(split, s).exists()]
    print(f"[{split}] {len(shards)} shard, cần xử lý {len(pending)}", flush=True)

    all_images, all_anns, all_cells = [], [], {}
    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=prefetch) as dl:
        futs = {s: dl.submit(download, s) for s in pending[:prefetch]}
        for i, shard in enumerate(pending):
            local = futs.pop(shard).result()
            nxt = i + prefetch
            if nxt < len(pending):
                futs[pending[nxt]] = dl.submit(download, pending[nxt])
            t0 = time.perf_counter()
            res = process_shard(split, local, want_meta)
            rec = done_record(split, shard)
            rec.parent.mkdir(parents=True, exist_ok=True)
            rec.write_text(json.dumps({k: res[k] for k in ("written", "skipped", "rows")}), encoding="utf-8")
            if want_meta:
                all_images += res["images"]
                all_anns += res["annotations"]
                all_cells.update(res["cells"])
            if delete_raw and split == "train":
                local.unlink(missing_ok=True)
            el = time.perf_counter() - t_start
            eta = el / (i + 1) * (len(pending) - i - 1)
            print(f"[{split}] {i + 1}/{len(pending)} {Path(shard).name}: +{res['written']} ảnh "
                  f"(đã có {res['skipped']}) trong {time.perf_counter() - t0:.0f}s | "
                  f"tổng {el / 60:.1f} phút, ETA {eta / 60:.1f} phút", flush=True)

    if want_meta and pending:
        ann_dir = processed(split) / "annotations"
        out = ann_dir / "validation.json"
        if out.exists():
            old = json.loads(out.read_text(encoding="utf-8"))
            backup = ann_dir / f"validation_{len(old['images'])}imgs_backup.json"
            if len(old["images"]) != len(all_images) and not backup.exists():
                shutil.copy2(out, backup)
                print(f"[validation] Sao lưu annotation cũ -> {backup.name}")
        all_images.sort(key=lambda im: im["id"])
        all_anns.sort(key=lambda a: a["image_id"])
        coco = {"images": all_images,
                "annotations": [dict(a, id=i + 1, iscrowd=0) for i, a in enumerate(all_anns)],
                "categories": CATEGORIES}
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(coco), encoding="utf-8")
        os.replace(tmp, out)
        print(f"[validation] validation.json: {len(all_images):,} ảnh, {len(all_anns):,} box")
        cache = RAW_DATA / ".pdf_cells_cache_validation.pkl"
        with open(cache, "wb") as f:
            pickle.dump({"num_files": len(shards), "cache": all_cells}, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[validation] {cache.name}: {len(all_cells):,} trang có pdf_cells")


def verify(split: str) -> None:
    ann_name = {"train": "train", "validation": "validation", "test": "test"}[split]
    ann = json.loads((processed(split) / "annotations" / f"{ann_name}.json").read_text(encoding="utf-8"))
    img_dir = processed(split) / "images"
    missing = [im["file_name"] for im in ann["images"] if not (img_dir / im["file_name"]).exists()]
    status = "ĐỦ" if not missing and len(ann["images"]) == EXPECTED[split] else "THIẾU"
    print(f"[verify] {split}: {len(ann['images']):,}/{EXPECTED[split]:,} trang trong annotation, "
          f"thiếu ảnh {len(missing)} -> {status}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", nargs="+", choices=list(SPLIT_DIRS), default=["validation", "train", "test"])
    ap.add_argument("--keep-raw", action="store_true", help="Giữ shard train sau khi trích (tốn ~33 GB)")
    ap.add_argument("--prefetch", type=int, default=3, help="Số shard tải song song phía trước")
    args = ap.parse_args()
    for split in args.splits:
        if split != "test":
            complete_split(split, delete_raw=not args.keep_raw, prefetch=args.prefetch)
        verify(split)


if __name__ == "__main__":
    main()
