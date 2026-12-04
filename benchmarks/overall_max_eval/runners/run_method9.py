"""Max-setting TEST runner for Method 9 (YOLO26 + 22ch Spatial Layout Sidecar, yolo26_sidecar_best.pt)."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from ultralytics import YOLO
from ultralytics.utils.nms import non_max_suppression

ROOT_DIR = Path(__file__).resolve().parents[3]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.overall_max_eval.eval_engine import TEST_ANNO_PATH, evaluate_and_save

IMAGE_SIZE = 640
HEATMAP_SIZE = 80
M9_DIR = ROOT_DIR / "methods" / "method9"


class SpatialLayoutSidecarCNN(nn.Module):
    def __init__(self, in_channels: int = 22) -> None:
        super().__init__()
        self.stage0 = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 256, 3, padding=1, bias=False),
            nn.GroupNorm(32, 256),
            nn.SiLU(inplace=True),
        )
        self.stage1 = nn.Sequential(
            nn.MaxPool2d(2, 2),
            nn.Conv2d(256, 512, 3, padding=1, bias=False),
            nn.GroupNorm(32, 512),
            nn.SiLU(inplace=True),
        )
        self.stage2 = nn.Sequential(
            nn.MaxPool2d(2, 2),
            nn.Conv2d(512, 512, 3, padding=1, bias=False),
            nn.GroupNorm(32, 512),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        s0 = self.stage0(x)
        s1 = self.stage1(s0)
        s2 = self.stage2(s1)
        return [s0, s1, s2]


class SpatialSidecarYOLO26(nn.Module):
    def __init__(self, pretrained_weights_path: str, device: torch.device) -> None:
        super().__init__()
        yolo_obj = YOLO(str(pretrained_weights_path))
        self.detector = yolo_obj.model.to(device)
        self.sidecar_cnn = SpatialLayoutSidecarCNN(in_channels=22).to(device)
        self.fusion_gates = nn.Parameter(torch.zeros(3, device=device))
        self._current_sidecar_feats = None

        def hook_p3(m, inp, out):
            return out + self.fusion_gates[0] * self._current_sidecar_feats[0] if self._current_sidecar_feats is not None else out

        def hook_p4(m, inp, out):
            return out + self.fusion_gates[1] * self._current_sidecar_feats[1] if self._current_sidecar_feats is not None else out

        def hook_p5(m, inp, out):
            return out + self.fusion_gates[2] * self._current_sidecar_feats[2] if self._current_sidecar_feats is not None else out

        self.detector.model[16].register_forward_hook(hook_p3)
        self.detector.model[19].register_forward_hook(hook_p4)
        self.detector.model[22].register_forward_hook(hook_p5)

    def forward(self, pixel_values: torch.Tensor, layout_heatmaps: torch.Tensor):
        self._current_sidecar_feats = self.sidecar_cnn(layout_heatmaps)
        out = self.detector(pixel_values)
        self._current_sidecar_feats = None
        return out


def _render_page_heatmap(preds: np.ndarray) -> np.ndarray:
    hm = np.zeros((11, HEATMAP_SIZE, HEATMAP_SIZE), dtype=np.float32)
    if preds is None or len(preds) == 0:
        return hm
    for row in preds:
        cls_id, sc, cx, cy, w, h = int(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[5])
        if 0 <= cls_id < 11:
            x1 = int(np.clip((cx - 0.5 * w) * HEATMAP_SIZE, 0, HEATMAP_SIZE - 1))
            y1 = int(np.clip((cy - 0.5 * h) * HEATMAP_SIZE, 0, HEATMAP_SIZE - 1))
            x2 = int(np.clip((cx + 0.5 * w) * HEATMAP_SIZE, x1 + 1, HEATMAP_SIZE))
            y2 = int(np.clip((cy + 0.5 * h) * HEATMAP_SIZE, y1 + 1, HEATMAP_SIZE))
            hm[cls_id, y1:y2, x1:x2] = np.maximum(hm[cls_id, y1:y2, x1:x2], sc)
    return hm


class Method9TestDataset(Dataset):
    def __init__(self, images: list[dict], img_640_dir: Path, img_raw_dir: Path, base_preds: dict, book_templates: dict):
        self.images = images
        self.img_640_dir = img_640_dir
        self.img_raw_dir = img_raw_dir
        self.base_preds = base_preds
        self.sums = book_templates["sums"]
        self.counts = book_templates["counts"]

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        im = self.images[idx]
        img_id = int(im["id"])
        p640 = self.img_640_dir / Path(im["file_name"]).with_suffix(".jpg").name
        p_use = p640 if p640.exists() else (self.img_raw_dir / im["file_name"])
        with Image.open(p_use) as pil:
            rgb = pil.convert("RGB")
            if rgb.size != (IMAGE_SIZE, IMAGE_SIZE):
                rgb = rgb.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
        pix = torch.from_numpy(arr).permute(2, 0, 1).contiguous()

        page_hm = _render_page_heatmap(self.base_preds.get(img_id))
        bname = im.get("original_filename") or "_".join(im["file_name"].split("_")[:-1])
        cnt = self.counts.get(bname, 0)
        if cnt > 1 and bname in self.sums:
            book_hm = np.maximum(0.0, (self.sums[bname] - page_hm) / float(cnt - 1)).astype(np.float32)
        else:
            book_hm = page_hm.copy()
        hm22 = torch.from_numpy(np.concatenate([page_hm, book_hm], axis=0))
        return pix, hm22, img_id, int(im["height"]), int(im["width"])


def _collate(batch):
    return (
        torch.stack([b[0] for b in batch], dim=0),
        torch.stack([b[1] for b in batch], dim=0),
        [(b[2], b[3], b[4]) for b in batch],
    )


@torch.no_grad()
def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_coco = json.loads(TEST_ANNO_PATH.read_text(encoding="utf-8"))
    base_preds = torch.load(M9_DIR / "cache" / "base_preds_test.pt", map_location="cpu", weights_only=False)
    book_templates = torch.load(M9_DIR / "cache" / "book_templates_test.pt", map_location="cpu", weights_only=False)

    # Locate base YOLO26 weights used to construct SpatialSidecarYOLO26
    base_w_candidates = list((M9_DIR / "weights").glob("*doclaynet*.pt")) + list((M9_DIR / "weights").glob("yolo26*.pt"))
    base_w = next(p for p in base_w_candidates if "sidecar" not in p.name)
    model = SpatialSidecarYOLO26(str(base_w), device=device)
    ckpt = torch.load(M9_DIR / "weights" / "yolo26_sidecar_best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()

    ds = Method9TestDataset(
        raw_coco["images"],
        ROOT_DIR / "datasets" / "doclaynet_640" / "test",
        ROOT_DIR / "datasets" / "doclaynet_test" / "processed" / "images",
        base_preds,
        book_templates,
    )
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=2, collate_fn=_collate, pin_memory=True)

    full_preds: dict[int, list[dict]] = defaultdict(list)
    for pix, hm22, metas in tqdm(loader, desc="Method 9 (YOLO26 + Sidecar) max-setting TEST"):
        pix = pix.to(device, non_blocking=True)
        hm22 = hm22.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(pix, hm22)
        raw = out[0] if isinstance(out, (tuple, list)) else out
        nms_out = non_max_suppression(raw.float(), conf_thres=0.001, iou_thres=0.65, max_det=100, max_time_img=0.5)
        for det, (img_id, oh, ow) in zip(nms_out, metas):
            if det is None or len(det) == 0:
                continue
            sx, sy = ow / float(IMAGE_SIZE), oh / float(IMAGE_SIZE)
            for row in det.cpu().tolist():
                x1, y1, x2, y2, sc, cls_id = row[:6]
                bw, bh = max(0.0, (x2 - x1) * sx), max(0.0, (y2 - y1) * sy)
                if bw > 0 and bh > 0:
                    full_preds[img_id].append(
                        {"category_id": int(cls_id) + 1, "bbox": [round(max(0.0, x1 * sx), 2), round(max(0.0, y1 * sy), 2), round(bw, 2), round(bh, 2)], "score": round(float(sc), 6)}
                    )

    evaluate_and_save(
        model_key="method9",
        full_preds_by_image=full_preds,
        f1_score_thr=0.30,
        setting_note="yolo26_sidecar_best.pt + 22ch book templates, conf>=0.001 NMS 0.65 top-100 / F1>=0.30",
    )


if __name__ == "__main__":
    main()
