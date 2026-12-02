"""Trich DocLayNet parquet -> anh PNG goc (1025px) + COCO json co original_filename (ten sach).

python extract_split.py <split> <parquet_glob> [out_root]
Ghi: <out_root>/<split>/images/<image_id>.png va <out_root>/<split>/<split>.json
"""
import glob, json, sys
from pathlib import Path
import pyarrow.parquet as pq

split, pattern = sys.argv[1], sys.argv[2]
out_root = Path(sys.argv[3] if len(sys.argv) > 3 else r"C:\doclaynet_raw\extracted")
img_dir = out_root / split / "images"; img_dir.mkdir(parents=True, exist_ok=True)
CATS = ["Caption", "Footnote", "Formula", "List-item", "Page-footer", "Page-header",
        "Picture", "Section-header", "Table", "Text", "Title"]
images, anns, seen = [], [], set()
for f in sorted(glob.glob(pattern)):
    pf = pq.ParquetFile(f)
    for batch in pf.iter_batches(batch_size=64, columns=["image", "bboxes", "category_id", "area", "metadata"]):
        for r in batch.to_pylist():
            m = r["metadata"]; iid = int(m["image_id"])
            if iid in seen:
                continue
            seen.add(iid)
            fn = f"{iid}.png"
            p = img_dir / fn
            if not p.exists():
                p.write_bytes(r["image"]["bytes"])
            images.append({"id": iid, "file_name": fn, "width": m["coco_width"], "height": m["coco_height"],
                           "doc_category": m["doc_category"], "original_filename": m["original_filename"],
                           "page_no": m["page_no"]})
            for bb, c, a in zip(r["bboxes"], r["category_id"], r["area"]):
                anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": int(c),
                             "bbox": [float(x) for x in bb], "area": float(a), "iscrowd": 0})
    print(f, len(images), flush=True)
images.sort(key=lambda x: x["id"])
json.dump({"images": images, "annotations": anns,
           "categories": [{"id": i + 1, "name": n} for i, n in enumerate(CATS)]},
          open(out_root / split / f"{split}.json", "w"))
print(split, len(images), "images", len(anns), "boxes", len({i["original_filename"] for i in images}), "books")
