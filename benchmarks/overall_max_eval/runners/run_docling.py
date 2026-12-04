"""Max-setting TEST runner for Docling (Flagship `docling-layout-heron-101` RT-DETRv2-R101).

Max setting:
- Uses Docling's highest-accuracy flagship layout model (`docling-project/docling-layout-heron-101`,
  corresponding to `DOCLING_LAYOUT_HERON_101` in `docling 2.138.0`).
- Runs directly in batch=16 GPU `bfloat16` returning ALL top-100 detections down to `score >= 0.001`
  for exact COCO mAP (without Docling's internal ~0.30 score clipping) + `f1_score_thr=0.30` for F1/EA.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoImageProcessor, RTDetrV2ForObjectDetection

ROOT_DIR = Path(__file__).resolve().parents[3]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.overall_max_eval.eval_engine import TEST_ANNO_PATH, evaluate_and_save

# Official Docling Heron 17-class -> DocLayNet 11-class mapping
HERON_LABEL_TO_DLN_ID = {
    "caption": 1,
    "footnote": 2,
    "formula": 3,
    "list-item": 4,
    "list_item": 4,
    "page-footer": 5,
    "page_footer": 5,
    "page-header": 6,
    "page_header": 6,
    "picture": 7,
    "section-header": 8,
    "section_header": 8,
    "table": 9,
    "text": 10,
    "title": 11,
}


class DoclingTestDataset(Dataset):
    def __init__(self, images: list[dict], img_dir: Path, size: int = 640) -> None:
        self.images = images
        self.img_dir = img_dir
        self.size = size

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        im = self.images[idx]
        with Image.open(self.img_dir / im["file_name"]) as pil:
            rgb = pil.convert("RGB")
            ow, oh = rgb.size
            arr = np.asarray(rgb.resize((self.size, self.size), Image.BILINEAR), dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous(), int(im["id"]), oh, ow


def _collate(batch):
    return (
        torch.stack([b[0] for b in batch], dim=0),
        [b[1] for b in batch],
        [b[2] for b in batch],
        [b[3] for b in batch],
    )


@torch.no_grad()
def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_id = "docling-project/docling-layout-heron-101"
    print(f"[docling] Loading flagship max-setting model: {model_id}", flush=True)
    model = RTDetrV2ForObjectDetection.from_pretrained(model_id).to(device).eval()

    # Build id2dln map directly from model.config.id2label
    id2dln: dict[int, int] = {}
    for cid, name in model.config.id2label.items():
        key = str(name).strip().lower().replace(" ", "-")
        if key in HERON_LABEL_TO_DLN_ID:
            id2dln[int(cid)] = HERON_LABEL_TO_DLN_ID[key]
    print(f"[docling] Mapped {len(id2dln)}/11 DocLayNet classes: {id2dln}", flush=True)

    raw_coco = json.loads(TEST_ANNO_PATH.read_text(encoding="utf-8"))
    img_dir = ROOT_DIR / "datasets" / "doclaynet_test" / "processed" / "images"
    ds = DoclingTestDataset(raw_coco["images"], img_dir, size=640)
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=2, collate_fn=_collate, pin_memory=True)

    full_preds: dict[int, list[dict]] = defaultdict(list)
    for pix, img_ids, ohs, ows in tqdm(loader, desc="Docling (Heron-101) max-setting TEST"):
        pix = pix.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(pixel_values=pix)
        probs = out.logits.float().sigmoid()  # [B, Q, C]
        boxes = out.pred_boxes.float()        # [B, Q, 4] cxcywh [0, 1]
        for i in range(pix.shape[0]):
            img_id, oh, ow = img_ids[i], ohs[i], ows[i]
            # Top-100 across all (query, class) pairs (standard COCO DETR decoding)
            p_flat = probs[i].reshape(-1)
            topk_scores, topk_idx = torch.topk(p_flat, k=min(100, p_flat.numel()))
            num_c = probs.shape[-1]
            q_idx = topk_idx // num_c
            c_idx = topk_idx % num_c
            sel_boxes = boxes[i, q_idx].cpu().numpy()
            for sc, ci, bx in zip(topk_scores.cpu().tolist(), c_idx.cpu().tolist(), sel_boxes):
                dln_id = id2dln.get(ci)
                if dln_id is None or sc < 0.001:
                    continue
                cx, cy, w, h = bx
                x1 = max(0.0, (cx - 0.5 * w) * ow)
                y1 = max(0.0, (cy - 0.5 * h) * oh)
                bw = max(0.0, min(ow - x1, w * ow))
                bh = max(0.0, min(oh - y1, h * oh))
                if bw > 0 and bh > 0:
                    full_preds[img_id].append(
                        {"category_id": dln_id, "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)], "score": round(sc, 6)}
                    )

    evaluate_and_save(
        model_key="docling",
        full_preds_by_image=full_preds,
        f1_score_thr=0.30,
        setting_note="Docling flagship DOCLING_LAYOUT_HERON_101 (RT-DETRv2-R101), top-100 score>=0.001 (COCO) / >=0.30 (F1/EA)",
    )


if __name__ == "__main__":
    main()
