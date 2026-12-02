"""Prepare the DocLayNet *train* data needed by Method 12 Stage 03.1.

Stage 03.1 runs DINO+M2Doc on 3-5 anchor pages per book of the train split. That needs
  1. the full train COCO json (all pages, so anchors can be sampled per book),
  2. the images of the anchor pages only,
  3. the PDF text cells (OCR input of M2Doc) of those pages.

The full train split is ~32 GB of parquet, and the parquet stores each row group's PNGs as one
~49 MB dictionary page, so single images cannot be range-read. This script therefore:
  phase "meta"   : range-reads only the metadata/bbox columns of the 72 train shards from the
                   HF Hub -> datasets/doclaynet/processed/annotations/train.json
  phase "anchors": range-reads the pdf_cells column of every shard ->
                   datasets/doclaynet/raw/data/.pdf_cells_cache_train.pkl (same format as
                   methods/m2doc/src/ocr_provider.py), then fetches only the anchor images from the
                   HF dataset viewer (1025x1025 JPEG) -> datasets/doclaynet/processed/images/<id>.jpg
Both phases are resumable (per-shard records in annotations/_shards*/).

Usage:
    python methods/method12/prepare_stage03_train_data.py --phase meta
    python methods/method12/prepare_stage03_train_data.py --phase anchors
"""

from __future__ import annotations

import argparse
import io
import json
import os
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

import pyarrow.parquet as pq

from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

REPO_ID = "docling-project/DocLayNet-v1.2"
N_SHARDS = 72
PROC_DIR = ROOT_DIR / "datasets" / "doclaynet" / "processed"
ANNO_DIR = PROC_DIR / "annotations"
IMG_DIR = PROC_DIR / "images"
RAW_DIR = ROOT_DIR / "datasets" / "doclaynet" / "raw"
PDF_CELLS_CACHE = RAW_DIR / "data" / ".pdf_cells_cache_train.pkl"
META_REC_DIR = ANNO_DIR / "_shards_meta"
ANCHOR_REC_DIR = ANNO_DIR / "_shards_anchor_cells"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

CATEGORIES = [
    {"id": i + 1, "name": n}
    for i, n in enumerate([
        "Caption", "Footnote", "Formula", "List-item", "Page-footer", "Page-header",
        "Picture", "Section-header", "Table", "Text", "Title",
    ])
]


def shard_name(i: int) -> str:
    return f"data/train-{i:05d}-of-{N_SHARDS:05d}.parquet"


def _image_record(meta: dict) -> dict:
    image_id = int(meta["image_id"])
    return {
        "id": image_id,
        "file_name": f"{image_id}.png",
        "width": int(meta["coco_width"]),
        "height": int(meta["coco_height"]),
        "doc_category": meta.get("doc_category"),
        "original_filename": meta.get("original_filename"),
        "page_no": int(meta["page_no"]) if meta.get("page_no") is not None else None,
        "num_pages": int(meta["num_pages"]) if meta.get("num_pages") is not None else None,
        "collection": meta.get("collection"),
    }


# ----------------------------------------------------------------------------- phase: meta
class _RangeFile(io.RawIOBase):
    """Read-only file over HTTP that only downloads the byte ranges pyarrow asks for.

    Column chunks of the small columns are prefetched in parallel, so a shard costs a few MB
    instead of ~450 MB of images.
    """

    def __init__(self, url: str, session):
        self.url, self.s, self.pos, self.pieces = url, session, 0, {}
        r = self.s.get(url, headers={"Range": "bytes=0-0"}, timeout=60)
        r.raise_for_status()
        self.size = int(r.headers["Content-Range"].split("/")[-1])
        self.url = r.url  # resolved CDN url

    def _get(self, start: int, end: int) -> bytes:  # inclusive end
        for attempt in range(6):
            try:
                r = self.s.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
                r.raise_for_status()
                if len(r.content) == end - start + 1:
                    return r.content
                raise IOError(f"short read {len(r.content)} != {end - start + 1}")
            except Exception as e:
                if attempt == 5:
                    raise
                time.sleep(3 * (attempt + 1))

    def prefetch(self, ranges, workers: int = 8):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for (st, ln), data in zip(ranges, pool.map(lambda r: self._get(r[0], r[0] + r[1] - 1), ranges)):
                self.pieces[st] = data

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        for st, data in self.pieces.items():
            if st <= self.pos and self.pos + n <= st + len(data):
                out = data[self.pos - st:self.pos - st + n]
                break
        else:
            out = self._get(self.pos, self.pos + n - 1)
            self.pieces[self.pos] = out
        self.pos += n
        return out

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


META_COLS = ["metadata", "bboxes", "category_id", "area"]


def read_shard_columns(i: int, cols: list, split: str = "train", n_shards: int = N_SHARDS, tag: str = "meta"):
    """Download only the column chunks of ``cols`` (top-level names) of one shard -> pyarrow Table."""
    from huggingface_hub import get_session

    url = f"https://huggingface.co/datasets/{REPO_ID}/resolve/main/data/{split}-{i:05d}-of-{n_shards:05d}.parquet"
    for attempt in range(5):
        try:
            f = _RangeFile(url, get_session())
            tail = f._get(f.size - 8, f.size - 1)
            flen = int.from_bytes(tail[:4], "little")
            f.pieces[f.size - 8 - flen] = f._get(f.size - 8 - flen, f.size - 1)
            pf = pq.ParquetFile(f)
            md = pf.metadata
            ranges = []
            for rg in range(md.num_row_groups):
                g = md.row_group(rg)
                for c in range(g.num_columns):
                    col = g.column(c)
                    if col.path_in_schema.split(".")[0] in cols:
                        st = col.dictionary_page_offset if col.has_dictionary_page else col.data_page_offset
                        ranges.append((st, col.total_compressed_size))
            f.prefetch(ranges)
            return pf.read(columns=cols)
        except Exception as e:  # network hiccups
            if attempt == 4:
                raise
            print(f"[{tag}] shard {i} retry {attempt + 1}: {e}", flush=True)
            time.sleep(10 * (attempt + 1))


def _meta_one(i: int) -> int:
    rec = META_REC_DIR / f"{i:05d}.json"
    if rec.exists():
        return -1
    tb = read_shard_columns(i, META_COLS)
    images, annotations = [], []
    for meta, bboxes, cats, areas in zip(*(tb[c].to_pylist() for c in META_COLS)):
        im = _image_record(meta)
        images.append(im)
        for b, c, a in zip(bboxes, cats, areas):
            annotations.append({"image_id": im["id"], "category_id": int(c), "bbox": [float(x) for x in b], "area": float(a)})
    tmp = rec.with_suffix(".tmp")
    tmp.write_text(json.dumps({"images": images, "annotations": annotations}), encoding="utf-8")
    os.replace(tmp, rec)
    return len(images)


def phase_meta(workers: int) -> None:
    META_REC_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, n in zip(range(N_SHARDS), pool.map(_meta_one, range(N_SHARDS))):
            print(f"[meta] shard {i:02d}: {'cached' if n < 0 else f'{n} pages'} ({time.time() - t0:.0f}s)", flush=True)

    coco = {"images": [], "annotations": [], "categories": CATEGORIES}
    for i in range(N_SHARDS):
        part = json.loads((META_REC_DIR / f"{i:05d}.json").read_text(encoding="utf-8"))
        coco["images"].extend(part["images"])
        for a in part["annotations"]:
            coco["annotations"].append({"id": len(coco["annotations"]) + 1, "iscrowd": 0, **a})
    out = ANNO_DIR / "train.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(coco), encoding="utf-8")
    os.replace(tmp, out)
    print(f"[meta] {out}: {len(coco['images']):,} pages, {len(coco['annotations']):,} boxes")


# -------------------------------------------------------------------------- phase: anchors
def _flatten_cells(cells) -> tuple[list, list]:
    """Same conversion as methods/m2doc/src/ocr_provider.py (xywh -> xyxy, COCO 1025px space)."""
    boxes, texts = [], []
    for grp in cells or []:
        for cell in grp or []:
            b = cell.get("bbox")
            t = (cell.get("text") or "").strip()
            if b and t:
                x1, y1 = max(0.0, float(b[0])), max(0.0, float(b[1]))
                x2, y2 = max(x1, float(b[0] + b[2])), max(y1, float(b[1] + b[3]))
                if x2 > x1 and y2 > y1:
                    boxes.append([x1, y1, x2, y2])
                    texts.append(t)
    return boxes, texts


def _cells_one(i: int) -> int:
    rec = ANCHOR_REC_DIR / f"{i:05d}.pkl"
    if rec.exists():
        return -1
    tb = read_shard_columns(i, ["metadata", "pdf_cells"], tag="cells")
    cells_out: dict = {}
    for meta, cells in zip(tb["metadata"].to_pylist(), tb["pdf_cells"].to_pylist()):
        entry = _flatten_cells(cells)
        cells_out[int(meta["image_id"])] = entry
        if meta.get("original_filename"):
            cells_out[meta["original_filename"]] = entry
    with open(rec.with_suffix(".tmp"), "wb") as f:
        pickle.dump(cells_out, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(rec.with_suffix(".tmp"), rec)
    return len(tb)


class ViewerImages:
    """Fetch single rows' images through the HF dataset-viewer API (/rows?offset=k&length=1).

    The viewer serves each image as a 1025x1025 JPEG (cached asset) instead of the parquet PNG:
    ~165 KB per page instead of the whole ~49 MB row-group dictionary page.
    """

    API = "https://datasets-server.huggingface.co/rows"

    def __init__(self, split: str = "train"):
        import threading

        import requests

        self.split, self.requests = split, requests
        self.lock = threading.Lock()
        # /rows is rate-limited for anonymous clients: pace calls with an adaptive interval
        self.interval, self.next_t, self.ok_streak, self.n429 = 0.8, 0.0, 0, 0

    def _api_slot(self):
        with self.lock:
            t = max(time.time(), self.next_t)
            self.next_t = t + self.interval
        time.sleep(max(0.0, t - time.time()))

    def _on_api(self, ok: bool):
        with self.lock:
            if ok:
                self.ok_streak += 1
                if self.ok_streak >= 10:
                    self.interval, self.ok_streak = max(0.3, self.interval * 0.9), 0
            else:
                self.n429 += 1
                self.ok_streak = 0
                self.interval = min(3.0, self.interval * 1.15 + 0.05)
                self.next_t = max(self.next_t, time.time() + 5.0)

    def _get(self, url, api: bool = False, **kw):
        delay = 3.0
        for attempt in range(40):
            if api:
                self._api_slot()
            try:
                r = self.requests.get(url, timeout=120, **kw)
                if r.status_code == 429 or r.status_code >= 500:
                    if api:
                        self._on_api(False)
                    else:
                        time.sleep(delay)
                        delay = min(delay * 2, 60)
                    continue
                r.raise_for_status()
                if api:
                    self._on_api(True)
                return r
            except self.requests.RequestException:
                time.sleep(delay)
                delay = min(delay * 2, 60)
        raise IOError(f"giving up on {url} {kw}")

    def fetch(self, offset: int, expect_id: int, out_path: Path) -> None:
        params = {"dataset": REPO_ID, "config": "default", "split": self.split, "offset": offset, "length": 1}
        row = self._get(self.API, api=True, params=params).json()["rows"][0]["row"]
        if int(row["metadata"]["image_id"]) != int(expect_id):
            raise ValueError(f"row {offset}: image_id {row['metadata']['image_id']} != {expect_id}")
        data = self._get(row["image"]["src"]).content
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
        tmp = out_path.with_suffix(".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, out_path)


def phase_anchors(workers: int) -> None:
    from methods.method12.common import load_coco, select_anchor_pages

    coco = load_coco(ANNO_DIR / "train.json")
    anchors = select_anchor_pages(coco["images"], min_pages=3, max_pages=5, ratio=0.10, seed=42)
    anchor_ids = {pid for pids in anchors.values() for pid in pids}
    print(f"[anchors] {len(anchor_ids):,} anchor pages across {len(anchors):,} books", flush=True)

    # (a) pdf_cells of every train page (column range-reads, ~4 MB/shard)
    ANCHOR_REC_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, n in zip(range(N_SHARDS), pool.map(_cells_one, range(N_SHARDS))):
            if n >= 0:
                print(f"[cells] shard {i:02d}: {n} pages ({time.time() - t0:.0f}s)", flush=True)
    cache: dict = {}
    for i in range(N_SHARDS):
        with open(ANCHOR_REC_DIR / f"{i:05d}.pkl", "rb") as f:
            cache.update(pickle.load(f))
    PDF_CELLS_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(PDF_CELLS_CACHE, "wb") as f:
        pickle.dump({"num_files": N_SHARDS, "cache": cache}, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[cells] {PDF_CELLS_CACHE}: {len(cache):,} keys", flush=True)

    # (b) anchor images via the dataset viewer; the row offset is the page's position in train.json
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    offset_of = {im["id"]: k for k, im in enumerate(coco["images"])}
    todo = sorted(pid for pid in anchor_ids if not (IMG_DIR / f"{pid}.jpg").exists())
    print(f"[images] {len(todo):,} anchor images to fetch -> {IMG_DIR} (*.jpg)", flush=True)
    viewer, t0, done, failed = ViewerImages("train"), time.time(), 0, []

    def job(pid):
        try:
            viewer.fetch(offset_of[pid], pid, IMG_DIR / f"{pid}.jpg")
            return None
        except Exception as e:
            return f"{pid}: {e}"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for err in pool.map(job, todo):
            done += 1
            if err:
                failed.append(err)
            if done % 50 == 0 or done == len(todo):
                el = time.time() - t0
                print(f"[images] {done:,}/{len(todo):,} ({el / 60:.1f} min, ETA {el / done * (len(todo) - done) / 60:.1f} min, failed {len(failed)}, api interval {viewer.interval:.2f}s, 429s {viewer.n429})", flush=True)
    missing = [pid for pid in anchor_ids if not (IMG_DIR / f"{pid}.jpg").exists()]
    print(f"[anchors] done; missing anchor images: {len(missing)}; errors: {failed[:5]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["meta", "anchors"], required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    phase_meta(args.workers) if args.phase == "meta" else phase_anchors(args.workers)
