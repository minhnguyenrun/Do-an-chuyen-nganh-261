"""Thong ke chat luong anh va hinh hoc nhan cua mot tap DocLayNet (COCO JSON).

Do cac dai luong phuc vu viec quyet dinh tien xu ly (deskew / denoise):
  - goc nghieng uoc luong bang projection profile (tim kiem tho -> tinh)
  - ty le muc (ink ratio), do sang nen, anh xam/mau
  - do lech chuan nhieu (phuong phap Immerkaer 1996) va so thanh phan lien thong rat nho
  - thong ke hop nhan: dien tich tuong doi, hop nho (< 32x32 px), ty le w/h theo lop

Vi du:
  python eda/data_quality_stats.py \
      --ann datasets/doclaynet_test/processed/annotations/test.json \
      --img-dir datasets/doclaynet_test/processed/images \
      --out outputs/reports/data_quality_test.json
"""
import argparse
import json
import math
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

COARSE = np.arange(-5.0, 5.0001, 0.25)
LAPLACE = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)


def _profile_score(ink, angle):
    h, w = ink.shape
    m = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, 1.0)
    rot = cv2.warpAffine(ink, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    prof = rot.sum(axis=1, dtype=np.float64)
    return float(np.sum(np.diff(prof) ** 2))


def estimate_skew(ink):
    # Khi diem bang nhau (goc qua nho so voi do phan giai 512 px), uu tien goc gan 0 nhat.
    def pick(angles):
        scores = [_profile_score(ink, a) for a in angles]
        return float(max(zip(scores, -np.abs(angles), angles))[2])

    best = pick(COARSE)
    return round(pick(np.round(np.arange(best - 0.25, best + 0.2501, 0.05), 2)), 2)


def noise_sigma(gray):
    # Immerkaer (1996): sigma = sqrt(pi/2) / (6 (W-2)(H-2)) * sum |I * L|
    h, w = gray.shape
    conv = cv2.filter2D(gray.astype(np.float32), -1, LAPLACE, borderType=cv2.BORDER_REFLECT)
    return float(math.sqrt(math.pi / 2) * np.abs(conv[1:-1, 1:-1]).sum() / (6.0 * (w - 2) * (h - 2)))


def analyze(path):
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    b, g, r = cv2.split(img)
    is_gray = bool(np.array_equal(b, g) and np.array_equal(g, r))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thr, binv = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink_ratio = float(binv.mean())
    bg = gray[binv == 0]
    bg_median = float(np.median(bg)) if bg.size else 255.0
    n, _, stats, _ = cv2.connectedComponentsWithStats(binv.astype(np.uint8), connectivity=8)
    tiny = int(np.sum(stats[1:, cv2.CC_STAT_AREA] <= 4)) if n > 1 else 0
    small = cv2.resize(binv.astype(np.uint8), (512, 512), interpolation=cv2.INTER_AREA)
    skew = estimate_skew(small) if ink_ratio >= 0.005 else None
    return {
        "h": int(img.shape[0]), "w": int(img.shape[1]), "is_gray": is_gray,
        "otsu": float(thr), "ink_ratio": ink_ratio, "bg_median": bg_median,
        "noise_sigma": noise_sigma(gray), "tiny_cc": tiny, "n_cc": int(n - 1), "skew_deg": skew,
    }


def pct(values, qs=(5, 25, 50, 75, 95, 99)):
    a = np.asarray(values, dtype=float)
    return {f"p{q}": round(float(np.percentile(a, q)), 4) for q in qs} | {
        "mean": round(float(a.mean()), 4), "min": round(float(a.min()), 4), "max": round(float(a.max()), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    coco = json.load(open(args.ann, encoding="utf-8"))
    images = coco["images"][: args.limit] if args.limit else coco["images"]
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    paths = [str(Path(args.img_dir) / im["file_name"]) for im in images]

    with Pool(args.workers) as pool:
        per_img = pool.map(analyze, paths, chunksize=16)

    rows = []
    for im, r in zip(images, per_img):
        if r is not None:
            rows.append({"id": im["id"], "doc_category": im.get("doc_category", ""), **r})

    skews = [r["skew_deg"] for r in rows if r["skew_deg"] is not None]
    abs_skew = np.abs(skews)
    by_dom = defaultdict(list)
    for r in rows:
        if r["skew_deg"] is not None:
            by_dom[r["doc_category"]].append(abs(r["skew_deg"]))

    # hinh hoc nhan
    ids = {im["id"] for im in images}
    size = {im["id"]: (im["width"], im["height"]) for im in images}
    per_cls = defaultdict(lambda: {"area_rel": [], "h_px": [], "aspect": [], "small": 0, "n": 0})
    for a in coco["annotations"]:
        if a["image_id"] not in ids:
            continue
        x, y, w, h = a["bbox"]
        W, H = size[a["image_id"]]
        c = per_cls[cats[a["category_id"]]]
        c["n"] += 1
        c["area_rel"].append(w * h / (W * H))
        c["h_px"].append(h)
        c["aspect"].append(w / max(h, 1e-6))
        c["small"] += int(w * h < 32 * 32)
    cls_stats = {
        k: {"n": v["n"], "small_lt_32x32": v["small"], "small_ratio": round(v["small"] / v["n"], 4),
            "area_rel_median": round(float(np.median(v["area_rel"])), 5),
            "h_px_median": round(float(np.median(v["h_px"])), 1),
            "aspect_median": round(float(np.median(v["aspect"])), 2)}
        for k, v in sorted(per_cls.items(), key=lambda kv: -kv[1]["n"])}

    summary = {
        "annotation": args.ann, "n_images": len(rows),
        "resolution": dict(Counter(f'{r["w"]}x{r["h"]}' for r in rows)),
        "grayscale_ratio": round(sum(r["is_gray"] for r in rows) / len(rows), 4),
        "doc_category": dict(Counter(r["doc_category"] for r in rows)),
        "skew": {
            "n_estimated": len(skews), "abs_deg": pct(abs_skew),
            "ratio_abs_ge_0.5": round(float(np.mean(abs_skew >= 0.5)), 4),
            "ratio_abs_ge_1.0": round(float(np.mean(abs_skew >= 1.0)), 4),
            "ratio_abs_ge_2.0": round(float(np.mean(abs_skew >= 2.0)), 4),
            "by_domain_ratio_ge_0.5": {k: round(float(np.mean(np.asarray(v) >= 0.5)), 4) for k, v in by_dom.items()},
            "by_domain_median_abs": {k: round(float(np.median(v)), 3) for k, v in by_dom.items()},
        },
        "ink_ratio": pct([r["ink_ratio"] for r in rows]),
        "bg_median": pct([r["bg_median"] for r in rows]),
        "ratio_bg_lt_235": round(float(np.mean([r["bg_median"] < 235 for r in rows])), 4),
        "noise_sigma": pct([r["noise_sigma"] for r in rows]),
        "tiny_cc_per_page": pct([r["tiny_cc"] for r in rows]),
        "class_geometry": cls_stats,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"summary": summary, "per_image": rows}, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
