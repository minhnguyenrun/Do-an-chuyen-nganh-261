"""Inference script for Method 24 — CellGraph-DINO (refines coarse DINO predictions via learned GAT)."""

from __future__ import annotations

import os
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from methods.dino_common.doclaynet_dataset import SinglePageDocLayNetDataset
from methods.method24.models.cell_graph_dino import (
    TEXT_CLASS_IDS,
    CellGraphRefiner,
    build_cell_graph_features,
    reconstruct_blocks_from_graph,
)
from src.common.splits import resolve as resolve_split


def main() -> None:
    p = argparse.ArgumentParser(description="Run inference for Method 24 (CellGraph-DINO)")
    p.add_argument("--split", default="test", choices=["train", "valid", "test"])
    p.add_argument("--base-method", default="dino_m2doc", help="Coarse top-down predictions method folder")
    p.add_argument("--checkpoint", default=str(Path(__file__).resolve().parent / "weights" / "best.pth"))
    p.add_argument("--link-threshold", type=float, default=0.5)
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    device = torch.device(os.environ.get("M24_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))
    split_info = resolve_split(args.split)
    ds = SinglePageDocLayNetDataset(split=args.split, source="local", max_samples=args.limit, use_ocr=True, augment=False)

    model = CellGraphRefiner().to(device)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt))
    model.eval()

    base_dir = ROOT_DIR / "outputs" / "predictions" / args.base_method / split_info.dataset
    out_dir = ROOT_DIR / "outputs" / "predictions" / "method24" / split_info.dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for i in tqdm(range(len(ds)), desc=f"Method 24 CellGraph infer ({args.split})"):
            sample = ds[i]
            ds_item = sample["data_sample"]
            img_id = ds_item.metainfo["img_id"]
            oh, ow = ds_item.metainfo["ori_shape"]
            pfile = base_dir / f"{img_id}.json"
            base_rec = json.loads(pfile.read_text(encoding="utf-8")) if pfile.exists() else {"detections": []}
            base_dets = base_rec.get("detections", [])

            t0 = time.perf_counter()
            non_text_dets = [d for d in base_dets if (d["category_id"] - 1) not in TEXT_CLASS_IDS]
            if hasattr(ds_item, "text_instances") and len(ds_item.text_instances["text_bboxes"]) > 0:
                sh, sw = ds_item.metainfo["img_shape"]
                cb = ds_item.text_instances["text_bboxes"].numpy().copy()
                cb[:, [0, 2]] *= ow / float(sw)
                cb[:, [1, 3]] *= oh / float(sh)
                d_boxes = np.array([[d["bbox"][0], d["bbox"][1], d["bbox"][0] + d["bbox"][2], d["bbox"][1] + d["bbox"][3]] for d in base_dets], dtype=np.float32).reshape(-1, 4)
                d_lbls = np.array([d["category_id"] - 1 for d in base_dets], dtype=np.int64)
                d_sc = np.array([d.get("score", 0.5) for d in base_dets], dtype=np.float32)

                graph = build_cell_graph_features(cb, ds_item.text_instances.get("texts", []), d_boxes, d_lbls, d_sc, (oh, ow))
                n_log, e_log = model(graph["node_x"].to(device), graph["edge_index"].to(device), graph["edge_attr"].to(device))
                blocks = reconstruct_blocks_from_graph(cb, n_log, graph["edge_index"], e_log, args.link_threshold)
                text_dets = [
                    {"category_id": b["label"] + 1, "bbox": [round(v, 2) for v in b["bbox_xywh"]], "score": round(b["score"], 5)}
                    for b in blocks
                ]
            else:
                text_dets = [d for d in base_dets if (d["category_id"] - 1) in TEXT_CLASS_IDS]
            elapsed = time.perf_counter() - t0 + float(base_rec.get("inference_time_s", 0.0))

            rec = {"image_id": img_id, "inference_time_s": round(elapsed, 5), "detections": non_text_dets + text_dets}
            (out_dir / f"{img_id}.json").write_text(json.dumps(rec), encoding="utf-8")

    print(f"Exported {len(ds)} refined predictions to {out_dir}")


if __name__ == "__main__":
    main()
