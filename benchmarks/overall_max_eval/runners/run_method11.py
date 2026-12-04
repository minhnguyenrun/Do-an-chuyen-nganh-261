"""Max-setting TEST runner for Method 11 (RT-DETRv2 + Residual-Concat Book-Context, best_full_method11.pt)."""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[3]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.overall_max_eval.eval_engine import evaluate_and_save
from methods.method11.common import (
    BASE_MODEL,
    CACHE_DIR,
    TEST_ANNO,
    TEST_IMG_640,
    TEST_IMG_SRC,
    WEIGHTS_DIR,
    load_coco,
    to_coco_dets,
    topk_detections,
)
from methods.method11.dataset import (
    Method11FastDataset,
    collate_fn_m11,
    precompute_backbone_book_context,
)
from methods.method11.models.rtdetr_method11 import ResidualConcatRTDetrMethod11


@torch.no_grad()
def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_coco = load_coco(TEST_ANNO)

    model = ResidualConcatRTDetrMethod11(pretrained_model_path=BASE_MODEL, num_classes=17).to(device)
    ckpt = torch.load(WEIGHTS_DIR / "best_full_method11.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    memmap_path, index_dict = precompute_backbone_book_context(
        test_coco["images"], TEST_IMG_640, TEST_IMG_SRC, model,
        split="test", batch_size=16, prefix="full_", cache_dir=CACHE_DIR, device=device,
    )
    test_ds = Method11FastDataset(
        test_coco, img_640_dir=TEST_IMG_640, img_raw_dir=TEST_IMG_SRC,
        memmap_path=memmap_path, book_index=index_dict, augment=False,
    )
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=2, collate_fn=collate_fn_m11, pin_memory=True)

    full_preds: dict[int, list[dict]] = defaultdict(list)
    for pixs, book_means, book_counts, labels in tqdm(test_loader, desc="Method 11 max-setting TEST"):
        pixs = pixs.to(device, non_blocking=True)
        book_means = [m.to(device, non_blocking=True) for m in book_means]
        book_counts = book_counts.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(pixs, book_means, book_counts)
        probs = out["logits"].float().sigmoid()
        boxes = out["pred_boxes"].float()
        for i in range(pixs.shape[0]):
            img_id = int(labels[i]["image_id"].item())
            orig_h = int(labels[i]["orig_size"][0].item())
            orig_w = int(labels[i]["orig_size"][1].item())
            cls_ids, scores, det_boxes = topk_detections(probs[i], boxes[i], k=100)
            for d in to_coco_dets(img_id, cls_ids, scores, det_boxes, orig_h, orig_w):
                full_preds[img_id].append(
                    {"category_id": d["category_id"], "bbox": d["bbox"], "score": d["score"]}
                )

    evaluate_and_save(
        model_key="method11",
        full_preds_by_image=full_preds,
        f1_score_thr=0.30,
        setting_note="best_full_method11.pt, 640px + Residual-Concat Book Context, top-100 score>=0.001 / >=0.30",
    )


if __name__ == "__main__":
    main()
