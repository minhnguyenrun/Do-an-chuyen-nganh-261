"""End-to-end inference benchmark (time + memory) for the report's pipelines on the full DocLayNet TEST split.

One pipeline per process (fresh CUDA context, same machine state), batch size 1, fp32 (as in the evaluated runs),
pages streamed book by book in the same order for every pipeline. Nothing is skipped: per page the timed path is

  io     read + decode the page image, fetch the page text layer (pdf_cells)
  m1     Module 1: conditional OpenCV pre-processing (orientation / deskew / denoise) -- measurements on every
         page, corrections only where triggered; text cells moved into the corrected frame
  ctx    document context: P3 = pre-pass of the base DINO+M2Doc over every page of the book + LOO 22-ch prior
         map; P4 = book typography statistics from the book's text layer + 12-ch grid. (Book-level work is
         split evenly over the book's pages.)  0 for P1/P2.
  prep   resize / tensor / DetDataSample / host->device / model data_preprocessor
  model  model.predict (GPU synchronised)
  post   Module 3: pipeline post-processing (P2 class-wise NMS 0.5, P4 cell-snap), score filtering, rescale and
         inverse Module-1 transform to the original page frame, XY-cut reading order, write the page JSON

Not timed: process start/imports, model load (reported separately), loading the split's text-layer cache
(reported separately), and the accuracy evaluation run after the loop to check that the run reproduces the report.

Usage (docling_env):
  python scripts/benchmark_e2e/bench_pipeline.py --pipeline p1 [--limit 50]
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import pickle
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

T_PROC0 = time.perf_counter()
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402

import module1_preproc as m1  # noqa: E402

PIPELINES: Dict[str, Dict[str, Any]] = {
    "p1": dict(title="Pipeline 1 - DFINE-DINO", method="method20", ckpt="methods/method20/weights/best.pth",
               post_nms=None, cell_snap=False, ctx=None),
    "p2": dict(title="Pipeline 2 - DEIM-Align-DINO", method="method21", ckpt="methods/method21/weights/best.pth",
               post_nms=(0.5, False), cell_snap=False, ctx=None),
    "p3": dict(title="Pipeline 3 - BookMap-DINO", method="method26", ckpt="methods/method26/weights/best.pth",
               post_nms=None, cell_snap=False, ctx="book_map"),
    "p4": dict(title="Pipeline 4 - BookTypo-DINO + cell-snap", method="method30",
               ckpt="methods/method30/weights/best.pth", post_nms=None, cell_snap=True, ctx="book_typo"),
}
IMG_SIZE = (1025, 1025)
COCO_THR = 0.001     # COCO mAP list
F1_THR = 0.30        # final output / Strict F1
BASE_THR = 0.30      # base-pass boxes kept for the P3 book prior (same as build_base_preds.py)

PROC = psutil.Process()


def sync() -> None:
    torch.cuda.synchronize()


def now() -> float:
    return time.perf_counter()


# ----------------------------------------------------------------------------------------------- reading order
def _groups_by_gaps(boxes: np.ndarray, idxs: List[int], axis: int, min_gap: float) -> List[List[int]]:
    lo, hi = (0, 2) if axis == 0 else (1, 3)
    order = sorted(idxs, key=lambda i: boxes[i][lo])
    groups, cur, cur_end = [], [order[0]], boxes[order[0]][hi]
    for i in order[1:]:
        if boxes[i][lo] > cur_end + min_gap:
            groups.append(cur)
            cur, cur_end = [i], boxes[i][hi]
        else:
            cur.append(i)
            cur_end = max(cur_end, boxes[i][hi])
    groups.append(cur)
    return groups


def xy_cut(boxes: np.ndarray, idxs: Optional[List[int]] = None, depth: int = 0) -> List[int]:
    """Recursive XY-cut: split on horizontal gaps first (top->bottom), then vertical gaps (left->right)."""
    if idxs is None:
        idxs = list(range(len(boxes)))
    if len(idxs) <= 1 or depth > 40:
        return sorted(idxs, key=lambda i: (boxes[i][1], boxes[i][0]))
    for axis in (1, 0):
        g = _groups_by_gaps(boxes, idxs, axis, min_gap=1.0)
        if len(g) > 1:
            out: List[int] = []
            for sub in g:
                out += xy_cut(boxes, sub, depth + 1)
            return out
    return sorted(idxs, key=lambda i: (boxes[i][1], boxes[i][0]))


# ----------------------------------------------------------------------------------------------- helpers
def book_typo_stats(raw_cells_per_page: List[Any]) -> Dict[str, float]:
    """Identical to BookContextStore._precompute_book_typo_stats, for one book."""
    heights, lefts, top_ys, bot_ys = [], [], [], []
    for cells in raw_cells_per_page:
        if not cells:
            continue
        for b in cells[0]:
            x1, y1, x2, y2 = b[0] / 1025.0, b[1] / 1025.0, b[2] / 1025.0, b[3] / 1025.0
            h = max(y2 - y1, 1e-4)
            cy = 0.5 * (y1 + y2)
            heights.append(h)
            lefts.append(x1)
            if cy < 0.12:
                top_ys.append(cy)
            elif cy > 0.88:
                bot_ys.append(cy)
    if not heights:
        return {"median_h": 0.014, "p90_h": 0.024, "left_margin": 0.10, "header_y": 0.05, "footer_y": 0.95}
    h_arr = np.asarray(heights, dtype=np.float32)
    return {
        "median_h": float(np.median(h_arr)),
        "p90_h": float(np.percentile(h_arr, 90)),
        "left_margin": float(np.percentile(lefts, 15)),
        "header_y": float(np.median(top_ys)) if top_ys else 0.05,
        "footer_y": float(np.median(bot_ys)) if bot_ys else 0.95,
    }


class Runner:
    def __init__(self, key: str, out_dir: Path, write_json: bool = True) -> None:
        from methods.dino_common.dino_loader import setup_dino_env

        setup_dino_env()
        from mmengine.structures import InstanceData
        from mmdet.structures import DetDataSample
        from methods.dino_common import DOCLAYNET_CLASSES, TEXT_BEARING_LABEL_INDICES
        from methods.dino_common.book_context import _render_pred_heatmap
        from methods.dino_common.full_train import METHODS, build_model
        from methods.dino_common.trainer import _apply_post_nms, _move_batch_to_device
        from methods.dino_common.typography_utils import snap_box_to_cells

        self.InstanceData, self.DetDataSample = InstanceData, DetDataSample
        self.CLASSES, self.TEXT_IDX = DOCLAYNET_CLASSES, set(TEXT_BEARING_LABEL_INDICES)
        self.render_hm = _render_pred_heatmap
        self.apply_nms, self.to_dev, self.snap = _apply_post_nms, _move_batch_to_device, snap_box_to_cells
        self.key, self.spec = key, PIPELINES[key]
        self.device = torch.device("cuda")
        self.out_dir = out_dir
        self.pred_dir = out_dir / "predictions"
        self.pred_dir.mkdir(parents=True, exist_ok=True)
        self.write_json = write_json

        torch.backends.cudnn.benchmark = True
        torch.zeros(1, device=self.device)  # CUDA context
        sync()
        self.vram_ctx_alloc = torch.cuda.memory_allocated()
        free0, total = torch.cuda.mem_get_info()
        self.dev_used_after_ctx = (total - free0)

        t0 = now()
        spec = METHODS[self.spec["method"]]
        model = build_model(self.spec["method"], self.device, load_pretrained=True, **dict(spec.get("extra", {})))
        ck = torch.load(str(ROOT / self.spec["ckpt"]), map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state_dict"], strict=True)
        del ck
        self.model = model.to(self.device).eval()
        self.base = None
        if self.spec["ctx"] == "book_map":
            self.base = build_model("dino_m2doc", self.device, load_pretrained=True).to(self.device).eval()
        gc.collect()
        sync()
        self.load_s = now() - t0
        self.n_params = sum(p.numel() for p in self.model.parameters())
        self.n_params_base = sum(p.numel() for p in self.base.parameters()) if self.base is not None else 0
        self.vram_weights = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()

    # --------------------------------------------------------------------------------------- per-page pieces
    def read(self, item, cells_store) -> tuple:
        data = np.fromfile(str(item["path"]), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        cells = cells_store.get(item["id"])
        return img, cells

    def module1(self, img, cells, decision: Optional[m1.Module1Result] = None):
        if decision is None:
            decision = m1.analyse(img, cells[0] if cells else None, cells[1] if cells else None)
        out = m1.apply(img, decision)
        if cells:
            boxes = m1.transform_boxes(cells[0], decision.affine)
            texts = [str(t) for t in cells[1]]
        else:
            boxes, texts = [], []
        return out, boxes, texts, decision

    def make_batch(self, img, boxes, texts, item, extra: Optional[Dict[str, Any]] = None):
        oh, ow = img.shape[:2]
        th, tw = IMG_SIZE
        sw, sh = tw / ow, th / oh
        resized = cv2.resize(img, (tw, th)) if (oh, ow) != (th, tw) else img
        ocr = [[round(b[0] * sw, 2), round(b[1] * sh, 2), round(b[2] * sw, 2), round(b[3] * sh, 2)] for b in boxes]
        t = torch.from_numpy(resized).permute(2, 0, 1).float()
        ds = self.DetDataSample()
        ds.set_metainfo({"img_id": item["id"], "img_path": str(item["path"]), "ori_shape": (oh, ow),
                         "img_shape": (th, tw), "scale_factor": (sw, sh)})
        gi = self.InstanceData()
        gi.bboxes = torch.zeros((0, 4), dtype=torch.float32)
        gi.labels = torch.zeros((0,), dtype=torch.long)
        ds.gt_instances = gi
        ti = self.InstanceData()
        if ocr:
            ti["text_bboxes"] = torch.tensor(ocr, dtype=torch.float32)
            ti["texts"] = texts
        else:
            ti["text_bboxes"] = torch.zeros((0, 4), dtype=torch.float32)
            ti["texts"] = []
        ds.text_instances = ti
        for k, v in (extra or {}).items():
            setattr(ds, k, v)
        return {"inputs": [t], "data_samples": [ds]}, ocr

    def ctx_extra(self, item, ocr, texts, book_ctx) -> Dict[str, Any]:
        mode = self.spec["ctx"]
        if mode == "book_map":
            return {"book_heatmap": self.loo_heatmap(item["id"], book_ctx)}
        if mode == "book_typo":
            return {"book_typo_grid": self.typo_grid(item, ocr, texts, book_ctx)}
        return {}

    def loo_heatmap(self, img_id: int, book_ctx) -> torch.Tensor:
        """Same arithmetic as BookContextStore.get_loo_book_heatmap (no flip at inference)."""
        from methods.dino_common.book_context import BookContextStore

        st = book_ctx["store"]
        return BookContextStore.get_loo_book_heatmap(st, img_id, flipped=False)

    def typo_grid(self, item, ocr, texts, book_ctx) -> torch.Tensor:
        from methods.dino_common.book_context import BookContextStore

        st = book_ctx["store"]
        return BookContextStore.get_book_typo_grid(st, item["id"], ocr, texts, img_size=IMG_SIZE, grid_size=(128, 128))

    @torch.no_grad()
    def predict(self, model, batch):
        b = self.to_dev(batch, self.device)
        prepped = model.data_preprocessor(b, training=False)
        return b, prepped

    # --------------------------------------------------------------------------------------- one book
    @torch.no_grad()
    def run_book(self, pages: List[dict], cells_store, book_name: str, records: list, collect: dict) -> None:
        mode = self.spec["ctx"]
        n = len(pages)
        rec = {p["id"]: defaultdict(float) for p in pages}
        decisions: Dict[int, m1.Module1Result] = {}
        cached: Dict[int, tuple] = {}
        book_ctx: Dict[str, Any] = {}

        if mode == "book_map":
            # ---- pass A: base DINO+M2Doc on every page of the book -> LOO prior map
            from methods.dino_common.book_context import BookContextStore

            st = BookContextStore.__new__(BookContextStore)
            st.id_to_book = {p["id"]: book_name for p in pages}
            st.base_preds, st.book_hm_sums, st.book_hm_counts = {}, {}, {}
            for p in pages:
                t = now()
                img, cells = self.read(p, cells_store)
                t1 = now()
                img2, boxes, texts, dec = self.module1(img, cells)
                t2 = now()
                decisions[p["id"]] = dec
                batch, _ = self.make_batch(img2, boxes, texts, p)
                b, prepped = self.predict(self.base, batch)
                res = self.base.predict(prepped["inputs"], prepped["data_samples"], rescale=False)[0]
                h, w = b["data_samples"][0].metainfo["img_shape"][:2]
                pi = res.pred_instances
                keep = pi.scores >= BASE_THR
                bb = pi.bboxes[keep].float().cpu().numpy()
                rows = np.zeros((len(bb), 6), dtype=np.float32)
                if len(bb):
                    rows[:, 0] = pi.labels[keep].cpu().numpy()
                    rows[:, 1] = pi.scores[keep].float().cpu().numpy()
                    rows[:, 2] = (bb[:, 0] + bb[:, 2]) / 2 / w
                    rows[:, 3] = (bb[:, 1] + bb[:, 3]) / 2 / h
                    rows[:, 4] = (bb[:, 2] - bb[:, 0]) / w
                    rows[:, 5] = (bb[:, 3] - bb[:, 1]) / h
                st.base_preds[p["id"]] = np.clip(rows, 0, None)
                t3 = now()
                r = rec[p["id"]]
                r["io"] += t1 - t
                r["m1"] += t2 - t1
                r["ctx"] += t3 - t2
                r["ctx_base_pass"] += t3 - t2
                del img, img2, batch, b, prepped, res
            t = now()
            s = np.zeros((11, 80, 80), dtype=np.float32)
            for p in pages:
                s += self.render_hm(st.base_preds[p["id"]])
            st.book_hm_sums[book_name] = s
            st.book_hm_counts[book_name] = n
            share = (now() - t) / n
            for p in pages:
                rec[p["id"]]["ctx"] += share
            book_ctx["store"] = st
        elif mode == "book_typo":
            from methods.dino_common.book_context import BookContextStore

            t = now()
            raw = [cells_store.get(p["id"]) for p in pages]
            stats = book_typo_stats(raw)
            st = BookContextStore.__new__(BookContextStore)
            st.id_to_book = {p["id"]: book_name for p in pages}
            st.id_to_page_no = {p["id"]: p["page_no"] for p in pages}
            st.book_typo_stats = {book_name: stats}
            book_ctx["store"] = st
            share = (now() - t) / n
            for p in pages:
                rec[p["id"]]["ctx"] += share

        # ---- main pass
        for p in pages:
            r = rec[p["id"]]
            t = now()
            img, cells = self.read(p, cells_store)
            t1 = now()
            img2, boxes, texts, dec = self.module1(img, cells, decisions.get(p["id"]))
            t2 = now()
            # context tensors (LOO prior map / typography grid) are built from the model-frame text boxes
            oh, ow = img2.shape[:2]
            sw, sh = IMG_SIZE[1] / ow, IMG_SIZE[0] / oh
            ocr = [[round(b[0] * sw, 2), round(b[1] * sh, 2), round(b[2] * sw, 2), round(b[3] * sh, 2)] for b in boxes]
            extra = self.ctx_extra(p, ocr, texts, book_ctx)
            t3 = now()
            batch, ocr = self.make_batch(img2, boxes, texts, p, extra)
            b, prepped = self.predict(self.model, batch)
            sync()
            t4 = now()
            res = self.model.predict(prepped["inputs"], prepped["data_samples"], rescale=False)[0]
            sync()
            t5 = now()
            self.postprocess(p, res, b["data_samples"][0], np.asarray(ocr, dtype=np.float32).reshape(-1, 4),
                             dec, collect)
            t6 = now()
            r["io"] += t1 - t
            r["m1"] += t2 - t1
            r["ctx"] += t3 - t2
            r["prep"] += t4 - t3
            r["model"] += t5 - t4
            r["post"] += t6 - t5
            collect["m1"][p["id"]] = dec.as_dict()
            del img, img2, batch, b, prepped, res
        for p in pages:
            r = rec[p["id"]]
            r["total"] = r["io"] + r["m1"] + r["ctx"] + r["prep"] + r["model"] + r["post"]
            records.append({"image_id": p["id"], "book": book_name, **{k: float(v) for k, v in r.items()}})

    def postprocess(self, item, res, ds, ocr_np, dec: m1.Module1Result, collect: dict) -> None:
        res = self.apply_nms(res, self.spec["post_nms"])
        pi = res.pred_instances
        boxes = pi.bboxes.detach().float().cpu().numpy()
        scores = pi.scores.detach().float().cpu().numpy()
        labels = pi.labels.detach().cpu().numpy()
        sw, sh = ds.metainfo["scale_factor"]
        keep = scores >= COCO_THR
        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        if self.spec["cell_snap"] and len(ocr_np):
            for i in range(len(boxes)):
                if int(labels[i]) in self.TEXT_IDX:
                    boxes[i] = self.snap(boxes[i], ocr_np)
        boxes = boxes / np.array([sw, sh, sw, sh], dtype=np.float32)       # -> Module-1 frame
        if dec.affine is not None:                                          # -> original page frame
            boxes = np.asarray(m1.transform_boxes(boxes.tolist(), m1.inverse(dec.affine)), dtype=np.float32)
        W, H = item["width"], item["height"]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, W)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, H)
        wh = np.stack([boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]], 1)
        ok = (wh[:, 0] > 0) & (wh[:, 1] > 0)
        boxes, scores, labels, wh = boxes[ok], scores[ok], labels[ok], wh[ok]
        coco = collect["coco"]
        f1 = []
        for bx, s, l, d in zip(boxes, scores, labels, wh):
            coco.append({"image_id": item["id"], "category_id": int(l) + 1,
                         "bbox": [float(bx[0]), float(bx[1]), float(d[0]), float(d[1])], "score": float(s)})
        final = np.where(scores >= F1_THR)[0]
        order = xy_cut(boxes[final]) if len(final) else []
        dets = []
        for rank, j in enumerate(order):
            i = int(final[j])
            bx = boxes[i]
            det = {"bbox": [float(bx[0]), float(bx[1]), float(wh[i][0]), float(wh[i][1])],
                   "bbox_xyxy": [float(v) for v in bx], "score": float(scores[i]),
                   "category_id": int(labels[i]) + 1, "label": self.CLASSES[int(labels[i])], "reading_order": rank}
            dets.append(det)
            f1.append({"category_id": det["category_id"], "bbox": det["bbox"], "score": det["score"]})
        collect["f1"][item["id"]] = f1
        if self.write_json:
            doc = {"image_id": item["id"], "file_name": item["file_name"], "width": W, "height": H,
                   "pipeline": self.spec["title"], "module1": dec.as_dict(), "detections": dets}
            with open(self.pred_dir / f"{item['id']}.json", "w", encoding="utf-8") as f:
                json.dump(doc, f, ensure_ascii=False)


# ----------------------------------------------------------------------------------------------- metrics
def compute_metrics(images, anns_by_img, coco_preds, f1_by_img) -> Dict[str, Any]:
    from methods.dino_common import DOCLAYNET_CLASSES
    from src.common.metrics import coco_map, error_analysis, evaluate as eval_f1
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import contextlib
    import io

    CAT = {i + 1: n for i, n in enumerate(DOCLAYNET_CLASSES)}
    gt_images, gt_anns, gt_by_image = [], [], {}
    aid = 1
    for im in images:
        W, H = im["width"], im["height"]
        gt_images.append({"id": im["id"], "width": W, "height": H})
        lst = []
        for a in anns_by_img.get(im["id"], []):
            c = int(a["category_id"])
            if c not in CAT:
                continue
            x, y, w, h = a["bbox"]
            if w <= 1 or h <= 1:
                continue
            x1, y1 = float(np.clip(x, 0, W)), float(np.clip(y, 0, H))
            x2, y2 = float(np.clip(x + w, 0, W)), float(np.clip(y + h, 0, H))
            bw, bh = x2 - x1, y2 - y1
            if bw <= 0 or bh <= 0:
                continue
            lst.append({"category_id": c, "bbox": [x1, y1, bw, bh]})
            gt_anns.append({"id": aid, "image_id": im["id"], "category_id": c, "bbox": [x1, y1, bw, bh],
                            "area": bw * bh, "iscrowd": 0})
            aid += 1
        gt_by_image[im["id"]] = lst
    cats = [{"id": k, "name": v} for k, v in CAT.items()]
    gt_coco = {"images": gt_images, "annotations": gt_anns, "categories": cats}
    cres = coco_map(gt_coco, coco_preds)
    strict = eval_f1(gt_by_image, f1_by_img, CAT, iou_threshold=0.5, require_same_category=True)
    loose = eval_f1(gt_by_image, f1_by_img, CAT, iou_threshold=0.5, require_same_category=False)
    err = error_analysis(gt_by_image, f1_by_img, CAT, iou_threshold=0.5)
    with contextlib.redirect_stdout(io.StringIO()):
        cgt = COCO()
        cgt.dataset = gt_coco
        cgt.createIndex()
        ev = COCOeval(cgt, cgt.loadRes(coco_preds), "bbox")
        ev.evaluate()
        ev.accumulate()
    p95 = ev.eval["precision"][9, :, :, 0, -1]
    p95 = p95[p95 > -1]
    macro = [strict["per_category"][c]["f1"] for c in CAT
             if c in strict["per_category"] and strict["per_category"][c]["support"] > 0]
    ov, eo = cres.get("overall", {}), err.get("overall", {})
    pages = eo.get("pages", {})
    n_gt = max(1, int(eo.get("n_gt", len(gt_anns))))
    return {
        "num_images": len(gt_images),
        "mAP": float(ov.get("map", 0)), "AP50": float(ov.get("map50", 0)), "AP75": float(ov.get("map75", 0)),
        "AP95": float(np.mean(p95)) if p95.size else 0.0, "AP_small": float(ov.get("map_small", 0)),
        "strict_micro_f1": float(strict["overall"]["f1"]), "strict_macro_f1": float(np.mean(macro)),
        "loose_micro_f1": float(loose["overall"]["f1"]), "cls_accuracy": float(eo.get("cls_accuracy", 0)),
        "merge_gt_rate": float(eo.get("merge", {}).get("gt", 0)) / n_gt,
        "split_gt_rate": float(eo.get("split", {}).get("gt", 0)) / n_gt,
        "perfect_page_rate": float(pages.get("perfect", 0)) / max(1, int(pages.get("images", len(gt_images)))),
    }


def pct(a, qs=(50, 90, 95, 99)) -> Dict[str, float]:
    a = np.asarray(a, dtype=np.float64)
    return {"mean": float(a.mean()), **{f"p{q}": float(np.percentile(a, q)) for q in qs},
            "min": float(a.min()), "max": float(a.max())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", required=True, choices=list(PIPELINES))
    ap.add_argument("--limit", type=int, default=0, help="first N books' pages (smoke test); 0 = full TEST")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "benchmark_e2e"))
    args = ap.parse_args()

    out_dir = Path(args.out) / args.pipeline
    out_dir.mkdir(parents=True, exist_ok=True)
    ram_start = PROC.memory_info().rss
    warm_peak_alloc = warm_peak_reserved = 0

    # ---- split metadata (GT is only used for the accuracy check after the timed loop)
    ann_dir = ROOT / "datasets" / "doclaynet_test" / "processed" / "annotations"
    coco = json.loads((ann_dir / "test.json").read_text(encoding="utf-8"))
    meta = json.loads((ann_dir / "test_book_meta.json").read_text(encoding="utf-8"))
    img_dir = ROOT / "datasets" / "doclaynet_test" / "processed" / "images"
    anns_by_img = defaultdict(list)
    for a in coco["annotations"]:
        anns_by_img[int(a["image_id"])].append(a)
    books = defaultdict(list)
    for im in coco["images"]:
        m = meta[str(im["id"])]
        books[m["original_filename"]].append({"id": int(im["id"]), "file_name": im["file_name"],
                                              "path": img_dir / im["file_name"], "width": int(im["width"]),
                                              "height": int(im["height"]), "page_no": int(m["page_no"])})
    book_list = sorted(books.items(), key=lambda kv: min(p["id"] for p in kv[1]))
    for _, pages in book_list:
        pages.sort(key=lambda p: (p["page_no"], p["id"]))
    if args.limit:
        sel, cnt = [], 0
        for b, pages in book_list:
            if cnt >= args.limit:
                break
            sel.append((b, pages[: args.limit - cnt]))
            cnt += len(sel[-1][1])
        book_list = sel
    n_pages = sum(len(p) for _, p in book_list)

    # ---- text layer of the split (DocLayNet ships it pre-extracted; loading it is a one-off setup cost)
    t = now()
    with open(ROOT / "datasets/doclaynet/raw/data/.pdf_cells_cache_test.pkl", "rb") as f:
        cells_store = {k: v for k, v in pickle.load(f)["cache"].items() if isinstance(k, int)}
    t_cells = now() - t

    t_imports = now() - T_PROC0
    runner = Runner(args.pipeline, out_dir)
    print(f"[{args.pipeline}] {runner.spec['title']}: load {runner.load_s:.1f}s, params {runner.n_params / 1e6:.1f}M"
          f" (+base {runner.n_params_base / 1e6:.1f}M), weights VRAM {runner.vram_weights / 2**20:.0f} MB", flush=True)

    # ---- warm-up (full path on the first pages, results discarded)
    if args.warmup:
        wb, wp = book_list[0][0], book_list[0][1][: args.warmup]
        runner.write_json = False
        runner.run_book(wp, cells_store, wb, [], {"coco": [], "f1": {}, "m1": {}})
        runner.write_json = True
        sync()
    warm_peak_alloc = torch.cuda.max_memory_allocated()
    warm_peak_reserved = torch.cuda.max_memory_reserved()
    torch.cuda.reset_peak_memory_stats()   # steady-state peaks below exclude cuDNN autotune trials

    # ---- timed run
    records: List[dict] = []
    collect = {"coco": [], "f1": {}, "m1": {}}
    rss_samples, priv_samples, sys_avail = [], [], []
    gc.collect()
    t_wall0 = now()
    done = 0
    for bi, (bname, pages) in enumerate(book_list):
        runner.run_book(pages, cells_store, bname, records, collect)
        done += len(pages)
        mi = PROC.memory_info()
        rss_samples.append(mi.rss)
        priv_samples.append(getattr(mi, "private", mi.rss))
        sys_avail.append(psutil.virtual_memory().available)
        if bi % 10 == 0 or done == n_pages:
            el = now() - t_wall0
            print(f"[{args.pipeline}] {done}/{n_pages} pages, {el / done:.3f} s/page, "
                  f"ETA {(n_pages - done) * el / done / 60:.1f} min", flush=True)
    sync()
    wall = now() - t_wall0

    mem = PROC.memory_info()
    peak_wset = getattr(mem, "peak_wset", None)
    free1, total = torch.cuda.mem_get_info()
    summary = {
        "pipeline": args.pipeline, "title": runner.spec["title"], "method": runner.spec["method"],
        "checkpoint": runner.spec["ckpt"], "post_nms": runner.spec["post_nms"], "cell_snap": runner.spec["cell_snap"],
        "context": runner.spec["ctx"], "pages": n_pages, "books": len(book_list), "warmup_pages": args.warmup,
        "precision": "fp32", "batch_size": 1,
        "time": {
            "wall_s": wall, "pages_per_s": n_pages / wall, "s_per_page_wall": wall / n_pages,
            "per_page_total": pct([r["total"] for r in records]),
            "stage_mean_s": {k: float(np.mean([r.get(k, 0.0) for r in records]))
                             for k in ("io", "m1", "ctx", "ctx_base_pass", "prep", "model", "post")},
            "model_load_s": runner.load_s, "text_layer_load_s": t_cells, "imports_s": t_imports,
        },
        "memory": {
            "params_main": runner.n_params, "params_base_prepass": runner.n_params_base,
            "vram_weights_mb": runner.vram_weights / 2**20,
            "vram_peak_allocated_mb": torch.cuda.max_memory_allocated() / 2**20,
            "vram_peak_reserved_mb": torch.cuda.max_memory_reserved() / 2**20,
            "device_used_by_others_at_start_mb": runner.dev_used_after_ctx / 2**20,
            "ram_rss_start_mb": ram_start / 2**20,
            "ram_rss_loop_mean_mb": float(np.mean(rss_samples)) / 2**20,
            "ram_rss_loop_max_mb": float(np.max(rss_samples)) / 2**20,
            "ram_peak_working_set_mb": (peak_wset / 2**20) if peak_wset else None,
            "system_ram_available_min_mb": float(np.min(sys_avail)) / 2**20,
            "ram_private_loop_mean_mb": float(np.mean(priv_samples)) / 2**20,
            "ram_private_loop_max_mb": float(np.max(priv_samples)) / 2**20,
            "ram_peak_commit_mb": (getattr(mem, "peak_pagefile", 0) / 2**20) or None,
            "vram_warmup_peak_allocated_mb": warm_peak_alloc / 2**20,
            "vram_warmup_peak_reserved_mb": warm_peak_reserved / 2**20,
        },
        "module1_triggers": {
            "rotated": sum(1 for v in collect["m1"].values() if v["rotate90"]),
            "deskewed": sum(1 for v in collect["m1"].values() if v["deskewed"]),
            "denoised": sum(1 for v in collect["m1"].values() if v["denoised"]),
        },
        "machine": {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cpu": platform.processor(),
                    "cpu_count": os.cpu_count(), "ram_total_gb": psutil.virtual_memory().total / 2**30,
                    "python": sys.version.split()[0]},
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "per_page_times.json").write_text(json.dumps(records), encoding="utf-8")
    (out_dir / "module1_decisions.json").write_text(json.dumps(collect["m1"]), encoding="utf-8")
    print(json.dumps(summary["time"], indent=1), json.dumps(summary["memory"], indent=1), flush=True)

    # ---- accuracy check (not timed)
    t = now()
    images = [{"id": p["id"], "width": p["width"], "height": p["height"]} for _, pages in book_list for p in pages]
    summary["accuracy"] = compute_metrics(images, anns_by_img, collect["coco"], collect["f1"])
    summary["accuracy_eval_s"] = now() - t
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary["accuracy"], indent=1), flush=True)
    print(f"[{args.pipeline}] DONE", flush=True)


if __name__ == "__main__":
    main()
