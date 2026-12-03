"""Build Method 14 Colab Notebook: RT-DETRv2 Full-Backbone Fine-Tuning + Triple-Point Book-Context Fusion."""

import json
from pathlib import Path

NB_PATH = Path(__file__).resolve().parent / "method14_stage02_full_backbone_colab.ipynb"


def md_cell(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in source.splitlines()]}


def code_cell(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [line + "\n" for line in source.splitlines()]}


cells = [
    md_cell(
        """# Method 14 — RT-DETRv2 Full-Backbone Fine-Tuning + Triple-Point Book-Context Fusion (Colab)

Notebook này hiện thực **Method 14** (tương tự **Method 13 Stage 02** nhưng mở khóa **fine-tuning cả Backbone** với 3 mức Learning Rate riêng biệt), thiết kế tự chứa 100% để chạy trực tiếp trên **Google Colab** (Web hoặc VS Code Colab Kernel) và tái sử dụng cache `docling-project/DocLayNet-v1.2` đã tải sẵn như `rtdetr_finetuning_colab.ipynb`.

**Kiến trúc Method 14:**
1. **Base Model:** `docling-project/docling-layout-heron` (hoặc `heron-101`), giữ nguyên đầu phân lớp pretrained `17` lớp (cắt 11 lớp DocLayNet khi eval để không mất trọng số pretrained).
2. **Full-Backbone Fine-Tuning (`FREEZE_BACKBONE = False`):**
   - `Backbone`: `LR_BACKBONE = 5e-6` (`0.1×`)
   - `Transformer (Encoder + Decoder)`: `LR_DETECTOR = 5e-5`
   - `Fusion (Early + Late + Query Injector)`: `LR_FUSION = 1.5e-4`
3. **Triple-Point Book-Context Fusion (Zero-Leakage GT Anchors + OCR):**
   - **Early Fusion:** `19-ch` (`11-ch Book Heatmap` từ 3–5 trang Anchor/sách + `8-ch OCR Grid` từ `pdf_cells`) $\\rightarrow$ `EarlyRTDetrSidecarCNN` + `early_gates` trước Hybrid Encoder.
   - **Late Fusion:** `LateRTDetrAnchorCrossAttention` (8-head MHA trên `P5` với `64` Book Anchors) + `late_gate` sau Hybrid Encoder.
   - **Anchor-Guided Query Injection:** Chèn tối đa `32` Anchor Queries lên đầu Decoder queries.
   - **Chống Overfit:** `CTX_DROPOUT = 0.1` + `gpu_photometric_augment` + `RTDetrLoss` chuẩn (`VFL 1.0 + L1 5.0 + GIoU 2.0`)."""
    ),
    code_cell(
        """# 1. Kiểm tra GPU & cài đặt thư viện cần thiết trên Colab
!nvidia-smi
!pip install -q -U transformers accelerate datasets pycocotools safetensors"""
    ),
    code_cell(
        """# 2. Mount Google Drive để lưu checkpoint & báo cáo (tránh mất khi Colab disconnect)
from pathlib import Path

try:
    from google.colab import drive
    drive.mount('/content/drive')
    OUTPUT_ROOT = Path('/content/drive/MyDrive/DO_AN_261/method14')
except ImportError:
    OUTPUT_ROOT = Path('./outputs/method14')

WEIGHTS_DIR = OUTPUT_ROOT / 'weights'
REPORT_DIR = OUTPUT_ROOT / 'report'
PRED_DIR = OUTPUT_ROOT / 'predictions'
for d in [WEIGHTS_DIR, REPORT_DIR, PRED_DIR]:
    d.mkdir(parents=True, exist_ok=True)

print('OUTPUT_ROOT:', OUTPUT_ROOT)"""
    ),
    code_cell(
        """# 3. Cấu hình thí nghiệm & Tự động tối ưu Batch Size / AMP theo GPU Colab
import torch

BASE_MODEL = 'docling-project/docling-layout-heron'  # Đổi sang 'docling-project/docling-layout-heron-101' nếu dùng A100 40GB/80GB
HF_DATASET_ID = 'docling-project/DocLayNet-v1.2'     # Tái sử dụng trực tiếp cache HuggingFace đã tải trên Colab
IMAGE_SIZE = 640
HEATMAP_SIZE = 80
NUM_DLN_CLASSES = 11

# Mở khóa fine-tuning cả Backbone
FREEZE_BACKBONE = False

# Giới hạn số mẫu để test nhanh (đặt None để chạy full 100% DocLayNet)
MAX_TRAIN_SAMPLES = None   # None = full 69,375 trang
MAX_VAL_SAMPLES = None     # None = full 6,489 trang
MAX_TEST_SAMPLES = None    # None = full 4,999 trang

# Tự động chọn BATCH_SIZE theo dung lượng VRAM GPU Colab
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
TOTAL_VRAM_GB = (torch.cuda.get_device_properties(0).total_memory / 1e9) if DEVICE.type == 'cuda' else 0.0
USE_BF16 = DEVICE.type == 'cuda' and torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported()
AMP_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16

if TOTAL_VRAM_GB >= 35.0:       # A100 40GB/80GB
    BATCH_SIZE, GRAD_ACCUM = 16, 1
elif TOTAL_VRAM_GB >= 20.0:     # L4 24GB
    BATCH_SIZE, GRAD_ACCUM = 8, 2
else:                           # T4 15GB / Laptop 8GB (full-backbone cần batch nhỏ hơn)
    BATCH_SIZE, GRAD_ACCUM = 4, 4

EPOCHS = 6
LR_DETECTOR = 5e-5
BACKBONE_LR_MULT = 0.1          # LR Backbone = 5e-6 (0.1x Transformer LR)
LR_FUSION = 1.5e-4              # LR cho Early Sidecar + Late Cross-Attn + Query Injector
MIN_LR_RATIO = 0.05
WARMUP_RATIO = 0.05
WEIGHT_DECAY = 1e-4
CTX_DROPOUT = 0.10              # Ngẫu nhiên tắt Book-Context trên 10% mẫu lúc train để chống overfit
MAX_ANCHORS = 64
MAX_GUIDED_QUERIES = 32
NUM_WORKERS = 2                 # Giữ <= 2 trên Colab để tránh tràn System RAM
RESUME = True
SEED = 42

DOCLAYNET_CATEGORIES = [
    {'id': 1, 'name': 'Caption'},
    {'id': 2, 'name': 'Footnote'},
    {'id': 3, 'name': 'Formula'},
    {'id': 4, 'name': 'List-item'},
    {'id': 5, 'name': 'Page-footer'},
    {'id': 6, 'name': 'Page-header'},
    {'id': 7, 'name': 'Picture'},
    {'id': 8, 'name': 'Section-header'},
    {'id': 9, 'name': 'Table'},
    {'id': 10, 'name': 'Text'},
    {'id': 11, 'name': 'Title'},
]
NAME_TO_IDX = {c['name']: c['id'] - 1 for c in DOCLAYNET_CATEGORIES}

print(f'Device: {DEVICE} ({TOTAL_VRAM_GB:.1f} GB VRAM) | AMP: {AMP_DTYPE} | BS={BATCH_SIZE} x ACCUM={GRAD_ACCUM}')
print(f'BASE_MODEL: {BASE_MODEL} | FREEZE_BACKBONE={FREEZE_BACKBONE} | LR(bb={LR_DETECTOR*BACKBONE_LR_MULT:.1e}, det={LR_DETECTOR:.1e}, fuse={LR_FUSION:.1e})')"""
    ),
    code_cell(
        """# 4. Seed, tiện ích OCR Grid 8-ch, Book Anchor Heatmap 11-ch, Anchor Memory & Anchor Sampling
import contextlib
import gc
import io
import json
import math
import random
import re
import time
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
import matplotlib.pyplot as plt

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision('high')

_MATH_RE = re.compile(r"[=+\\-*/^_{}\\\\∑∫√≤≥≠≈α-ωΑ-Ω]")
_LIST_PREFIX_RE = re.compile(r"^(\\d+[\\.\\)]|[\\-\\*\\•\\◦\\▪]|[a-zA-Z][\\.\\)])\\s*")


def gpu_photometric_augment(pixs: torch.Tensor) -> torch.Tensor:
    b = pixs.shape[0]
    alpha = torch.empty((b, 1, 1, 1), device=pixs.device, dtype=pixs.dtype).uniform_(0.88, 1.12)
    beta = torch.empty((b, 1, 1, 1), device=pixs.device, dtype=pixs.dtype).uniform_(-0.06, 0.06)
    return torch.clamp(pixs * alpha + beta, 0.0, 1.0)


def extract_book_name_hf(ex: dict, fallback_idx: int) -> str:
    meta = ex.get('metadata')
    if isinstance(meta, dict):
        for k in ('original_filename', 'doc_name', 'filename'):
            if meta.get(k):
                return str(meta[k])
    for k in ('original_filename', 'doc_name', 'file_name'):
        if ex.get(k):
            v = str(ex[k])
            return '_'.join(v.split('_')[:-1]) if '_' in v else v
    return f'book_{fallback_idx}'


def extract_page_no_hf(ex: dict, fallback_idx: int) -> int:
    meta = ex.get('metadata')
    if isinstance(meta, dict) and meta.get('page_no') is not None:
        return int(meta['page_no'])
    if ex.get('page_no') is not None:
        return int(ex['page_no'])
    return fallback_idx


def extract_boxes_labels_hf(ex: dict, w_orig: float, h_orig: float) -> Tuple[List[List[float]], List[int]]:
    boxes, labels = [], []
    objs = ex.get('objects')
    if isinstance(objs, dict):
        raw_bboxes = objs.get('bbox', [])
        raw_cats = objs.get('category', objs.get('category_id', []))
    else:
        raw_bboxes = ex.get('bboxes', [])
        raw_cats = ex.get('category_id', [])

    for b, c in zip(raw_bboxes, raw_cats):
        if isinstance(c, str):
            if c not in NAME_TO_IDX:
                continue
            cls_idx = NAME_TO_IDX[c]
        else:
            cls_idx = int(c) - 1 if int(c) >= 1 else int(c)
        if not (0 <= cls_idx < NUM_DLN_CLASSES):
            continue
        x, y, bw, bh = map(float, b)
        if bw <= 1.0 or bh <= 1.0:
            continue
        cx = max(0.0, min(1.0, (x + bw / 2.0) / w_orig))
        cy = max(0.0, min(1.0, (y + bh / 2.0) / h_orig))
        nw = max(1e-4, min(1.0, bw / w_orig))
        nh = max(1e-4, min(1.0, bh / h_orig))
        boxes.append([cx, cy, nw, nh])
        labels.append(cls_idx)
    return boxes, labels


def render_ocr_grid_from_hf_cells(pdf_cells, src_size: Tuple[float, float] = (1025.0, 1025.0), grid: int = HEATMAP_SIZE) -> np.ndarray:
    out = np.zeros((8, grid, grid), dtype=np.float32)
    if pdf_cells is None:
        return out
    sw, sh = max(float(src_size[0]), 1.0), max(float(src_size[1]), 1.0)

    if isinstance(pdf_cells, dict):
        pairs = zip(pdf_cells.get('bbox', []), pdf_cells.get('text', []))
    elif isinstance(pdf_cells, (list, np.ndarray)):
        pairs = ((c.get('bbox'), c.get('text')) for c in pdf_cells if isinstance(c, dict))
    else:
        return out

    for box, text in pairs:
        if not box or len(box) < 4:
            continue
        x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        if x2 <= x1 or y2 <= y1:
            continue
        gx1 = max(0, min(grid - 1, int((x1 / sw) * grid)))
        gy1 = max(0, min(grid - 1, int((y1 / sh) * grid)))
        gx2 = max(gx1 + 1, min(grid, int(math.ceil((x2 / sw) * grid))))
        gy2 = max(gy1 + 1, min(grid, int(math.ceil((y2 / sh) * grid))))

        t = str(text or '').strip()
        n_chars = len(t)
        if n_chars == 0:
            continue
        n_digits = sum(ch.isdigit() for ch in t)
        n_upper = sum(ch.isupper() for ch in t)
        n_math = len(_MATH_RE.findall(t))
        is_list = 1.0 if _LIST_PREFIX_RE.match(t) else 0.0
        feats = np.array([
            1.0,
            min(1.0, math.log1p(n_chars) / 5.0),
            n_digits / n_chars,
            n_upper / n_chars,
            min(1.0, ((y2 - y1) / sh) * 10.0),
            min(1.0, (x2 - x1) / sw),
            is_list,
            min(1.0, (n_math / n_chars) * 3.0),
        ], dtype=np.float32)
        out[:, gy1:gy2, gx1:gx2] = np.maximum(out[:, gy1:gy2, gx1:gx2], feats[:, None, None])
    return out


def render_page_layout_heatmap(boxes_norm, classes_idx, scores=None, grid: int = HEATMAP_SIZE) -> np.ndarray:
    hm = np.zeros((NUM_DLN_CLASSES, grid, grid), dtype=np.float32)
    for idx, (b, c) in enumerate(zip(boxes_norm, classes_idx)):
        if c < 0 or c >= NUM_DLN_CLASSES:
            continue
        cx, cy, bw, bh = b
        sc = float(scores[idx]) if scores is not None else 1.0
        gx1 = max(0, min(grid - 1, int((cx - bw / 2.0) * grid)))
        gy1 = max(0, min(grid - 1, int((cy - bh / 2.0) * grid)))
        gx2 = max(gx1 + 1, min(grid, int(math.ceil((cx + bw / 2.0) * grid))))
        gy2 = max(gy1 + 1, min(grid, int(math.ceil((cy + bh / 2.0) * grid))))
        hm[c, gy1:gy2, gx1:gx2] = np.maximum(hm[c, gy1:gy2, gx1:gx2], sc)
    return hm


def build_book_anchor_heatmap(anchor_pages_boxes, grid: int = HEATMAP_SIZE) -> np.ndarray:
    if not anchor_pages_boxes:
        return np.zeros((NUM_DLN_CLASSES, grid, grid), dtype=np.float32)
    hms = [render_page_layout_heatmap(b, c, s, grid=grid) for (b, c, s) in anchor_pages_boxes]
    return np.mean(np.stack(hms, axis=0), axis=0).astype(np.float32)


def pack_anchor_memory(anchor_pages_boxes, max_anchors: int = MAX_ANCHORS) -> Tuple[np.ndarray, np.ndarray]:
    items = []
    for boxes, classes, scores in anchor_pages_boxes:
        for b, c, s in zip(boxes, classes, scores):
            if 0 <= c < NUM_DLN_CLASSES:
                items.append((float(s), b, int(c)))
    items.sort(key=lambda x: -x[0])
    items = items[:max_anchors]
    mem = np.zeros((max_anchors, 4 + NUM_DLN_CLASSES + 1), dtype=np.float32)
    mask = np.zeros((max_anchors,), dtype=bool)
    for i, (s, b, c) in enumerate(items):
        mem[i, 0:4] = b
        mem[i, 4 + c] = 1.0
        mem[i, 4 + NUM_DLN_CLASSES] = s
        mask[i] = True
    return mem, mask"""
    ),
    code_cell(
        """# 5. Tải DocLayNet-v1.2 từ cache Colab HuggingFace & Xây dựng Book Anchors (Zero-Leakage)
from datasets import load_dataset

print(f'Loading {HF_DATASET_ID} (reusing Colab HuggingFace cache)...')
hf_train = load_dataset(HF_DATASET_ID, split='train')
hf_val = load_dataset(HF_DATASET_ID, split='validation')
hf_test = load_dataset(HF_DATASET_ID, split='test')

if MAX_TRAIN_SAMPLES:
    hf_train = hf_train.select(range(min(MAX_TRAIN_SAMPLES, len(hf_train))))
if MAX_VAL_SAMPLES:
    hf_val = hf_val.select(range(min(MAX_VAL_SAMPLES, len(hf_val))))
if MAX_TEST_SAMPLES:
    hf_test = hf_test.select(range(min(MAX_TEST_SAMPLES, len(hf_test))))


def prepare_split_book_anchors(hf_split, split_name: str, min_pages: int = 3, max_pages: int = 5, ratio: float = 0.10, seed: int = 42):
    \"\"\"Quét metadata (bỏ cột 'image' nên chạy chỉ vài giây) để chọn 3-5 trang GT Anchor/sách.\"\"\"
    t0 = time.time()
    cols_to_drop = [c for c in ['image', 'pdf_cells'] if c in hf_split.column_names]
    meta_ds = hf_split.remove_columns(cols_to_drop)

    book_to_rows = defaultdict(list)
    row_to_book = {}
    for idx in range(len(meta_ds)):
        ex = meta_ds[idx]
        bname = extract_book_name_hf(ex, idx)
        pno = extract_page_no_hf(ex, idx)
        book_to_rows[bname].append((pno, idx))
        row_to_book[idx] = bname

    rng = random.Random(seed)
    anchor_indices = set()
    book_heatmaps = {}
    book_memories = {}

    for bname in sorted(book_to_rows.keys()):
        pages = sorted(book_to_rows[bname], key=lambda x: x[0])
        n = len(pages)
        if n <= 1:
            chosen_rows = [pages[0][1]] if n == 1 else []
        else:
            k = max(1, min(min_pages, n // 2)) if n < 10 else min(n - 1, max(min_pages, min(max_pages, round(ratio * n))))
            chosen_rows = []
            for seg_idx in range(k):
                lo = (seg_idx * n) // k
                hi = max(((seg_idx + 1) * n) // k, lo + 1)
                chosen_rows.append(pages[rng.randrange(lo, min(hi, n))][1])

        pages_data = []
        for r_idx in chosen_rows:
            anchor_indices.add(r_idx)
            ex = meta_ds[r_idx]
            w_orig = float(ex.get('width', 1025) or 1025)
            h_orig = float(ex.get('height', 1025) or 1025)
            boxes, labels = extract_boxes_labels_hf(ex, w_orig, h_orig)
            pages_data.append((boxes, labels, [1.0] * len(boxes)))

        book_heatmaps[bname] = build_book_anchor_heatmap(pages_data, grid=HEATMAP_SIZE).astype(np.float16)
        book_memories[bname] = pack_anchor_memory(pages_data, max_anchors=MAX_ANCHORS)

    remaining_indices = [i for i in range(len(hf_split)) if i not in anchor_indices]
    print(f'[{split_name}] {len(book_to_rows):,} books | {len(anchor_indices):,} anchors excluded | {len(remaining_indices):,} remaining pages ({time.time()-t0:.1f}s)')
    return remaining_indices, row_to_book, book_heatmaps, book_memories


train_rem_idx, train_row_book, train_hms, train_mems = prepare_split_book_anchors(hf_train, 'Train', seed=SEED)
val_rem_idx, val_row_book, val_hms, val_mems = prepare_split_book_anchors(hf_val, 'Val', seed=SEED)
test_rem_idx, test_row_book, test_hms, test_mems = prepare_split_book_anchors(hf_test, 'Test', seed=SEED)"""
    ),
    code_cell(
        """# 6. Dataset & DataLoader (đọc trực tiếp ảnh + pdf_cells từ HuggingFace Arrow cache)
class Method14HFFusionDataset(Dataset):
    def __init__(self, hf_split, indices, row_to_book, book_heatmaps, book_memories, image_size=IMAGE_SIZE):
        self.ds = hf_split
        self.indices = indices
        self.row_to_book = row_to_book
        self.book_heatmaps = book_heatmaps
        self.book_memories = book_memories
        self.image_size = image_size
        self._zero_hm = np.zeros((NUM_DLN_CLASSES, HEATMAP_SIZE, HEATMAP_SIZE), dtype=np.float32)
        self._zero_mem = (
            np.zeros((MAX_ANCHORS, 4 + NUM_DLN_CLASSES + 1), dtype=np.float32),
            np.zeros((MAX_ANCHORS,), dtype=bool),
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        raw_idx = self.indices[i]
        ex = self.ds[raw_idx]
        img = ex['image'].convert('RGB')
        w_orig, h_orig = img.size
        img_res = img.resize((self.image_size, self.image_size), Image.BILINEAR)
        pix = torch.from_numpy(np.asarray(img_res, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()

        boxes, labels = extract_boxes_labels_hf(ex, float(w_orig), float(h_orig))
        bname = self.row_to_book[raw_idx]
        book_hm = self.book_heatmaps.get(bname, self._zero_hm).astype(np.float32)
        ocr_grid = render_ocr_grid_from_hf_cells(ex.get('pdf_cells'), src_size=(float(w_orig), float(h_orig)), grid=HEATMAP_SIZE)
        early_19 = torch.from_numpy(np.concatenate([book_hm, ocr_grid], axis=0))

        mem, mask = self.book_memories.get(bname, self._zero_mem)
        target = {
            'boxes': torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32),
            'class_labels': torch.tensor(labels, dtype=torch.long) if labels else torch.zeros((0,), dtype=torch.long),
        }
        meta = (int(raw_idx), int(h_orig), int(w_orig))
        return pix, early_19, torch.from_numpy(mem.copy()), torch.from_numpy(mask.copy()), target, meta


def collate_fn_m14(batch):
    return (
        torch.stack([b[0] for b in batch], dim=0),
        torch.stack([b[1] for b in batch], dim=0),
        torch.stack([b[2] for b in batch], dim=0),
        torch.stack([b[3] for b in batch], dim=0),
        [b[4] for b in batch],
        [b[5] for b in batch],
    )


train_ds = Method14HFFusionDataset(hf_train, train_rem_idx, train_row_book, train_hms, train_mems)
val_ds = Method14HFFusionDataset(hf_val, val_rem_idx, val_row_book, val_hms, val_mems)
test_ds = Method14HFFusionDataset(hf_test, test_rem_idx, test_row_book, test_hms, test_mems)

dl_kwargs = dict(num_workers=NUM_WORKERS, pin_memory=True, collate_fn=collate_fn_m14, prefetch_factor=(2 if NUM_WORKERS > 0 else None))
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, **dl_kwargs)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE * 2, shuffle=False, **dl_kwargs)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE * 2, shuffle=False, **dl_kwargs)
print(f'DataLoaders ready -> Train: {len(train_loader)} | Val: {len(val_loader)} | Test: {len(test_loader)} batches')"""
    ),
    code_cell(
        """# 7. Kiến trúc Method 14: RT-DETRv2 (Full-Backbone Fine-Tuning) + Early + Late + Anchor-Guided Queries
from transformers import RTDetrV2ForObjectDetection
from transformers.loss.loss_rt_detr import RTDetrLoss, _set_aux_loss


class EarlyRTDetrSidecarCNN(nn.Module):
    def __init__(self, in_channels: int = 19, d_model: int = 256):
        super().__init__()
        self.stage0 = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, d_model, 3, padding=1, bias=False),
            nn.GroupNorm(32, d_model),
            nn.SiLU(inplace=True),
        )
        self.stage1 = nn.Sequential(
            nn.MaxPool2d(2, 2),
            nn.Conv2d(d_model, d_model, 3, padding=1, bias=False),
            nn.GroupNorm(32, d_model),
            nn.SiLU(inplace=True),
        )
        self.stage2 = nn.Sequential(
            nn.MaxPool2d(2, 2),
            nn.Conv2d(d_model, d_model, 3, padding=1, bias=False),
            nn.GroupNorm(32, d_model),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        s0 = self.stage0(x)
        s1 = self.stage1(s0)
        s2 = self.stage2(s1)
        return [s0, s1, s2]


class LateRTDetrAnchorCrossAttention(nn.Module):
    def __init__(self, anchor_dim: int = 16, feat_dim: int = 256, num_heads: int = 8):
        super().__init__()
        self.anchor_proj = nn.Sequential(
            nn.Linear(anchor_dim, feat_dim),
            nn.LayerNorm(feat_dim),
            nn.SiLU(inplace=True),
            nn.Linear(feat_dim, feat_dim),
        )
        self.attn = nn.MultiheadAttention(embed_dim=feat_dim, num_heads=num_heads, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(feat_dim)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, feat_p5: torch.Tensor, anchor_mem: torch.Tensor, anchor_mask: torch.Tensor) -> torch.Tensor:
        has_any = anchor_mask.any(dim=1)
        if not has_any.any():
            return feat_p5
        bs, c, h, w = feat_p5.shape
        q = feat_p5.flatten(2).transpose(1, 2)
        kv = self.anchor_proj(anchor_mem.to(feat_p5.dtype))

        safe_mask = anchor_mask.clone()
        empty_rows = ~has_any
        if empty_rows.any():
            safe_mask[empty_rows, 0] = True

        attn_out, _ = self.attn(q, kv, kv, key_padding_mask=~safe_mask, need_weights=False)
        row_valid = has_any.view(-1, 1, 1).to(feat_p5.dtype)
        fused_q = q + (self.gate * row_valid) * self.norm(attn_out)
        return fused_q.transpose(1, 2).view(bs, c, h, w)


class AnchorGuidedQueryInjector(nn.Module):
    def __init__(self, anchor_dim: int = 16, d_model: int = 256, max_guided: int = 32):
        super().__init__()
        self.max_guided = max_guided
        self.query_proj = nn.Sequential(
            nn.Linear(anchor_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(inplace=True),
            nn.Linear(d_model, d_model),
        )
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, orig_embeds, orig_refs_unact, anchor_mem, anchor_mask):
        bs, q_len, _ = orig_embeds.shape
        m = min(self.max_guided, anchor_mem.shape[1], q_len)
        if m <= 0 or not anchor_mask[:, :m].any():
            return orig_embeds, orig_refs_unact

        anc_slice = anchor_mem[:, :m, :].to(orig_embeds.dtype)
        mask_slice = anchor_mask[:, :m]
        anc_boxes = anc_slice[..., :4].float().clamp(1e-4, 1.0 - 1e-4)
        anc_refs_unact = torch.logit(anc_boxes).to(orig_refs_unact.dtype)
        anc_embeds = self.scale.to(orig_embeds.dtype) * self.query_proj(anc_slice)

        new_embeds = orig_embeds.clone()
        new_refs = orig_refs_unact.clone()
        for b in range(bs):
            valid_idx = torch.nonzero(mask_slice[b], as_tuple=False).squeeze(-1)
            k_valid = int(valid_idx.numel())
            if k_valid == 0:
                continue
            keep_orig = q_len - k_valid
            new_embeds[b, :k_valid] = anc_embeds[b, valid_idx]
            new_refs[b, :k_valid] = anc_refs_unact[b, valid_idx]
            if keep_orig > 0:
                new_embeds[b, k_valid:] = orig_embeds[b, :keep_orig]
                new_refs[b, k_valid:] = orig_refs_unact[b, :keep_orig]
        return new_embeds, new_refs


class Method14FullBackboneFusionDetector(nn.Module):
    def __init__(
        self,
        pretrained_model_path: str = BASE_MODEL,
        freeze_backbone: bool = False,
        max_guided_queries: int = MAX_GUIDED_QUERIES,
        ctx_dropout: float = CTX_DROPOUT,
    ):
        super().__init__()
        self.rtdetr = RTDetrV2ForObjectDetection.from_pretrained(pretrained_model_path)
        self.config = self.rtdetr.config
        self.freeze_backbone = freeze_backbone
        self.ctx_dropout = ctx_dropout

        if freeze_backbone:
            for p in self.rtdetr.model.backbone.parameters():
                p.requires_grad = False
            self.rtdetr.model.backbone.eval()

        d_model = self.config.d_model
        enc_dim = getattr(self.config, 'encoder_hidden_dim', d_model)
        self.early_sidecar = EarlyRTDetrSidecarCNN(in_channels=19, d_model=enc_dim)
        self.early_gates = nn.Parameter(torch.zeros(3))
        self.late_fusion = LateRTDetrAnchorCrossAttention(anchor_dim=16, feat_dim=enc_dim, num_heads=8)
        self.query_injector = AnchorGuidedQueryInjector(anchor_dim=16, d_model=d_model, max_guided=max_guided_queries)
        self.criterion = RTDetrLoss(self.config)

        self._current_early_feats = None
        self._current_anchor_mem = None
        self._current_anchor_mask = None

        def encoder_pre_hook(module, inputs):
            if self._current_early_feats is not None:
                proj_feats = inputs[0]
                return ([
                    proj_feats[i] + self.early_gates[i] * self._current_early_feats[i].to(proj_feats[i].dtype)
                    for i in range(len(proj_feats))
                ],)
            return inputs

        def encoder_post_hook(module, inputs, output):
            if self._current_anchor_mem is None or self._current_anchor_mask is None:
                return output
            if hasattr(output, 'last_hidden_state'):
                feats = list(output.last_hidden_state)
                feats[-1] = self.late_fusion(feats[-1], self._current_anchor_mem, self._current_anchor_mask)
                output.last_hidden_state = tuple(feats) if isinstance(output.last_hidden_state, tuple) else feats
                return output
            return output

        def decoder_pre_hook(module, args, kwargs):
            if self._current_anchor_mem is None or self._current_anchor_mask is None:
                return args, kwargs
            embeds = kwargs.get('inputs_embeds')
            refs = kwargs.get('reference_points')
            if embeds is None or refs is None:
                return args, kwargs
            num_q = self.config.num_queries
            dn_len = embeds.shape[1] - num_q
            if dn_len < 0:
                return args, kwargs
            new_embeds, new_refs = self.query_injector(
                embeds[:, dn_len:, :], refs[:, dn_len:, :], self._current_anchor_mem, self._current_anchor_mask
            )
            if dn_len > 0:
                kwargs['inputs_embeds'] = torch.cat([embeds[:, :dn_len, :], new_embeds], dim=1)
                kwargs['reference_points'] = torch.cat([refs[:, :dn_len, :], new_refs], dim=1)
            else:
                kwargs['inputs_embeds'] = new_embeds
                kwargs['reference_points'] = new_refs
            return args, kwargs

        self.rtdetr.model.encoder.register_forward_pre_hook(encoder_pre_hook)
        self.rtdetr.model.encoder.register_forward_hook(encoder_post_hook)
        self.rtdetr.model.decoder.register_forward_pre_hook(decoder_pre_hook, with_kwargs=True)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.rtdetr.model.backbone.eval()
        return self

    def compute_loss(self, outputs, labels):
        self.criterion.to(outputs.intermediate_logits.device)
        dn_meta = outputs.denoising_meta_values if self.training else None
        out_cls = outputs.intermediate_logits
        out_box = outputs.intermediate_reference_points
        outputs_loss = {'logits': out_cls[:, -1], 'pred_boxes': out_box[:, -1]}
        if self.config.auxiliary_loss:
            if dn_meta is not None:
                dn_box, out_box = torch.split(out_box, dn_meta['dn_num_split'], dim=2)
                dn_cls, out_cls = torch.split(out_cls, dn_meta['dn_num_split'], dim=2)
                outputs_loss['logits'] = out_cls[:, -1]
                outputs_loss['pred_boxes'] = out_box[:, -1]
            aux = _set_aux_loss(out_cls[:, :-1].transpose(0, 1), out_box[:, :-1].transpose(0, 1))
            aux.extend(_set_aux_loss([outputs.enc_topk_logits], [outputs.enc_topk_bboxes]))
            outputs_loss['auxiliary_outputs'] = aux
            if dn_meta is not None:
                outputs_loss['dn_auxiliary_outputs'] = _set_aux_loss(dn_cls.transpose(0, 1), dn_box.transpose(0, 1))
                outputs_loss['denoising_meta_values'] = dn_meta
        loss_dict = self.criterion(outputs_loss, labels)
        return sum(loss_dict.values()), loss_dict

    def forward(self, pixel_values, early_map_19ch, anchor_mem, anchor_mask, labels=None):
        if self.training and self.ctx_dropout > 0.0:
            bs = pixel_values.shape[0]
            keep = torch.rand((bs,), device=pixel_values.device) >= self.ctx_dropout
            if not keep.all():
                early_map_19ch = early_map_19ch.clone()
                early_map_19ch[~keep, :NUM_DLN_CLASSES] = 0.0
                anchor_mask = anchor_mask & keep.unsqueeze(1)

        self._current_early_feats = self.early_sidecar(early_map_19ch)
        self._current_anchor_mem = anchor_mem
        self._current_anchor_mask = anchor_mask
        try:
            outputs = self.rtdetr.model(pixel_values, labels=labels)
        finally:
            self._current_early_feats = None
            self._current_anchor_mem = None
            self._current_anchor_mask = None

        out_cls = outputs.intermediate_logits[:, -1]
        out_box = outputs.intermediate_reference_points[:, -1]
        res = {'logits': out_cls, 'pred_boxes': out_box, 'loss': None, 'loss_dict': None}
        if labels is not None:
            loss, loss_dict = self.compute_loss(outputs, labels)
            res['loss'] = loss
            res['loss_dict'] = loss_dict
        return res


model = Method14FullBackboneFusionDetector(
    pretrained_model_path=BASE_MODEL,
    freeze_backbone=FREEZE_BACKBONE,
    max_guided_queries=MAX_GUIDED_QUERIES,
    ctx_dropout=CTX_DROPOUT,
).to(DEVICE)

bb_total = sum(p.numel() for p in model.rtdetr.model.backbone.parameters())
bb_train = sum(p.numel() for p in model.rtdetr.model.backbone.parameters() if p.requires_grad)
tot = sum(p.numel() for p in model.parameters())
trn = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f'Total: {tot:,} | Trainable: {trn:,} ({100*trn/tot:.1f}%) | Backbone Trainable: {bb_train:,}/{bb_total:,}')"""
    ),
    code_cell(
        """# 8. Hàm đánh giá COCO mAP + Strict/Loose F1 chuẩn (giống Method 13)
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def topk_detections(probs: torch.Tensor, boxes: torch.Tensor, k: int = 100):
    p = probs[:, :NUM_DLN_CLASSES]
    q, c = p.shape
    topk_v, topk_idx = torch.topk(p.reshape(-1), min(k, q * c))
    return topk_idx % c, topk_v, boxes[topk_idx // c]


@torch.no_grad()
def evaluate_method14(loader, desc='Evaluating'):
    model.eval()
    gt_images, gt_annotations, preds = [], [], []
    ann_id = 1
    t0 = time.time()
    n_imgs = 0

    for pixs, early_19, anchor_mem, anchor_mask, targets, metas in tqdm(loader, desc=desc, leave=False):
        pixs = pixs.to(DEVICE, non_blocking=True)
        early_19 = early_19.to(DEVICE, non_blocking=True)
        anchor_mem = anchor_mem.to(DEVICE, non_blocking=True)
        anchor_mask = anchor_mask.to(DEVICE, non_blocking=True)

        with torch.amp.autocast('cuda', dtype=AMP_DTYPE, enabled=(DEVICE.type == 'cuda')):
            out = model(pixs, early_19, anchor_mem, anchor_mask)

        probs = out['logits'].float().sigmoid()
        boxes = out['pred_boxes'].float()
        for i in range(pixs.shape[0]):
            img_id, orig_h, orig_w = metas[i]
            gt_images.append({'id': img_id, 'width': orig_w, 'height': orig_h})
            for c_idx, b in zip(targets[i]['class_labels'].tolist(), targets[i]['boxes'].tolist()):
                cx, cy, nw, nh = b
                bw, bh = nw * orig_w, nh * orig_h
                x1, y1 = (cx - nw / 2.0) * orig_w, (cy - nh / 2.0) * orig_h
                gt_annotations.append({
                    'id': ann_id, 'image_id': img_id, 'category_id': int(c_idx) + 1,
                    'bbox': [x1, y1, bw, bh], 'area': bw * bh, 'iscrowd': 0,
                })
                ann_id += 1

            c_ids, scores, det_boxes = topk_detections(probs[i], boxes[i], k=100)
            for c, s, b in zip(c_ids.tolist(), scores.tolist(), det_boxes.tolist()):
                cx, cy, bw, bh = b
                preds.append({
                    'image_id': img_id,
                    'category_id': int(c) + 1,
                    'bbox': [round(max(0.0, (cx - bw / 2.0) * orig_w), 2), round(max(0.0, (cy - bh / 2.0) * orig_h), 2), round(max(0.0, bw * orig_w), 2), round(max(0.0, bh * orig_h), 2)],
                    'score': round(float(s), 5),
                })
        n_imgs += pixs.shape[0]

    infer_sec = max(time.time() - t0, 1e-6)
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = {'images': gt_images, 'annotations': gt_annotations, 'categories': DOCLAYNET_CATEGORIES}
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(preds)
        ev = COCOeval(coco_gt, coco_dt, 'bbox')
        ev.evaluate()
        ev.accumulate()
        ev.summarize()

    precisions = ev.eval['precision']
    per_cat = {}
    for idx, cat in enumerate(DOCLAYNET_CATEGORIES):
        p_all = precisions[:, :, idx, 0, 2]
        p_50 = precisions[0, :, idx, 0, 2]
        per_cat[cat['name']] = {
            'ap': float(np.mean(p_all[p_all > -1])) if np.any(p_all > -1) else 0.0,
            'ap50': float(np.mean(p_50[p_50 > -1])) if np.any(p_50 > -1) else 0.0,
        }

    return {
        'mAP': float(ev.stats[0]),
        'AP50': float(ev.stats[1]),
        'AP75': float(ev.stats[2]),
        'AP_small': float(ev.stats[3]),
        'AP_medium': float(ev.stats[4]),
        'AP_large': float(ev.stats[5]),
        'per_category': per_cat,
        'infer_time_sec': round(infer_sec, 2),
        'fps': round(n_imgs / infer_sec, 2),
        'num_images': n_imgs,
    }, preds"""
    ),
    code_cell(
        """# 9. Vòng lặp Full-Backbone Fine-Tuning với 3-tier Differential LR + Auto-Resume trên Drive
fusion_params = list(model.early_sidecar.parameters()) + [model.early_gates] + list(model.late_fusion.parameters()) + list(model.query_injector.parameters())
fusion_ids = {id(p) for p in fusion_params}
backbone_params = [p for p in model.rtdetr.model.backbone.parameters() if p.requires_grad]
backbone_ids = {id(p) for p in backbone_params}
det_params = [p for p in model.parameters() if p.requires_grad and id(p) not in fusion_ids and id(p) not in backbone_ids]

param_groups = [
    {'params': det_params, 'lr': LR_DETECTOR, 'weight_decay': WEIGHT_DECAY},
    {'params': fusion_params, 'lr': LR_FUSION, 'weight_decay': WEIGHT_DECAY},
]
if backbone_params:
    param_groups.append({'params': backbone_params, 'lr': LR_DETECTOR * BACKBONE_LR_MULT, 'weight_decay': WEIGHT_DECAY})

optimizer = torch.optim.AdamW(param_groups)
steps_per_epoch = math.ceil(len(train_loader) / GRAD_ACCUM)
total_steps = steps_per_epoch * EPOCHS
warmup_steps = max(1, int(total_steps * WARMUP_RATIO))

def lr_lambda(step: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return MIN_LR_RATIO + (1.0 - MIN_LR_RATIO) * 0.5 * (1.0 + math.cos(math.pi * progress))

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
scaler = torch.amp.GradScaler('cuda', enabled=(DEVICE.type == 'cuda' and not USE_BF16))

ckpt_last = WEIGHTS_DIR / 'last_method14.pt'
ckpt_best = WEIGHTS_DIR / 'best_method14.pt'
history_path = REPORT_DIR / 'method14_history.json'

start_epoch = 1
best_val_map = -1.0
history = []

if RESUME and ckpt_last.exists():
    ckpt = torch.load(ckpt_last, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model'])
    optimizer.load_state_dict(ckpt['optimizer'])
    scheduler.load_state_dict(ckpt['scheduler'])
    start_epoch = ckpt['epoch'] + 1
    best_val_map = ckpt.get('best_val_map', -1.0)
    history = ckpt.get('history', [])
    print(f'Resumed Method 14 from epoch {ckpt[\"epoch\"]} | best_val_mAP={best_val_map:.4f}')

all_trainable = det_params + fusion_params + backbone_params
for epoch in range(start_epoch, EPOCHS + 1):
    t_ep = time.time()
    model.train()
    if DEVICE.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()

    optimizer.zero_grad(set_to_none=True)
    running_loss = 0.0
    n_batches = 0

    pbar = tqdm(enumerate(train_loader, 1), total=len(train_loader), desc=f'Method14 Epoch {epoch}/{EPOCHS}')
    for step, (pixs, early_19, anchor_mem, anchor_mask, targets, _) in pbar:
        pixs = gpu_photometric_augment(pixs.to(DEVICE, non_blocking=True))
        early_19 = early_19.to(DEVICE, non_blocking=True)
        anchor_mem = anchor_mem.to(DEVICE, non_blocking=True)
        anchor_mask = anchor_mask.to(DEVICE, non_blocking=True)
        labels_dev = [
            {'boxes': lb['boxes'].to(DEVICE, non_blocking=True), 'class_labels': lb['class_labels'].to(DEVICE, non_blocking=True)}
            for lb in targets
        ]

        with torch.amp.autocast('cuda', dtype=AMP_DTYPE, enabled=(DEVICE.type == 'cuda')):
            out = model(pixs, early_19, anchor_mem, anchor_mask, labels=labels_dev)
            loss = out['loss'] / GRAD_ACCUM

        scaler.scale(loss).backward()
        running_loss += float(out['loss'].item())
        n_batches += 1

        if step % GRAD_ACCUM == 0 or step == len(train_loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        if step == 1 or step % 200 == 0 or step == len(train_loader):
            pbar.set_postfix({'loss': f'{running_loss / max(n_batches, 1):.4f}', 'lr': f'{optimizer.param_groups[0][\"lr\"]:.2e}'})

    avg_loss = running_loss / max(n_batches, 1)
    peak_vram_gb = (torch.cuda.max_memory_allocated() / 1e9) if DEVICE.type == 'cuda' else 0.0
    val_m, _ = evaluate_method14(val_loader, desc=f'Val Epoch {epoch}')
    ep_sec = time.time() - t_ep

    print(
        f"[Epoch {epoch:02d}/{EPOCHS}] loss={avg_loss:.4f} | val_mAP={val_m['mAP']:.4f} | "
        f"AP50={val_m['AP50']:.4f} | AP75={val_m['AP75']:.4f} | "
        f"early={model.early_gates.detach().cpu().numpy().round(3).tolist()} | "
        f"late={float(model.late_fusion.gate.item()):.3f} | VRAM={peak_vram_gb:.2f}GB | {ep_sec/60:.1f}m"
    )

    history.append({'epoch': epoch, 'train_loss': round(avg_loss, 5), 'peak_vram_gb': round(peak_vram_gb, 2), 'epoch_time_sec': round(ep_sec, 1), 'val': val_m})
    if val_m['mAP'] > best_val_map:
        best_val_map = val_m['mAP']
        torch.save({'model': model.state_dict(), 'epoch': epoch, 'val_mAP': best_val_map}, ckpt_best)
        print(f'  -> Saved NEW BEST Method 14 checkpoint -> {ckpt_best}')

    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'epoch': epoch, 'best_val_map': best_val_map, 'history': history}, ckpt_last)
    with open(history_path, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2)"""
    ),
    code_cell(
        """# 10. Đánh giá cuối cùng trên 100% Val & Test bằng checkpoint tốt nhất + Vẽ đồ thị
best_ckpt = torch.load(ckpt_best, map_location='cpu', weights_only=False)
model.load_state_dict(best_ckpt['model'])
model.to(DEVICE)

val_final, _ = evaluate_method14(val_loader, desc='Final Val Eval')
test_final, test_preds = evaluate_method14(test_loader, desc='Final Test Eval')

summary = {
    'method': 'method14_rtdetr_full_backbone_triple_fusion',
    'base_model': BASE_MODEL,
    'freeze_backbone': FREEZE_BACKBONE,
    'best_epoch': best_ckpt['epoch'],
    'val': val_final,
    'test': test_final,
}
with open(REPORT_DIR / 'method14_eval_results.json', 'w', encoding='utf-8') as f:
    json.dump(summary, f, indent=2)
with open(PRED_DIR / 'doclaynet_test_predictions.json', 'w', encoding='utf-8') as f:
    json.dump(test_preds, f)

print('=== METHOD 14 (FULL-BACKBONE + TRIPLE FUSION) FINAL RESULTS ===')
print(f"Val  -> mAP: {val_final['mAP']:.4f} | AP50: {val_final['AP50']:.4f} | AP75: {val_final['AP75']:.4f} | FPS: {val_final['fps']:.1f}")
print(f"Test -> mAP: {test_final['mAP']:.4f} | AP50: {test_final['AP50']:.4f} | AP75: {test_final['AP75']:.4f} | FPS: {test_final['fps']:.1f}")
print('\\nPer-Class Test AP@[.50:.95]:')
for cname, info in test_final['per_category'].items():
    print(f"  {cname:<16}: AP={info['ap']:.4f} | AP50={info['ap50']:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
eps = [h['epoch'] for h in history]
axes[0].plot(eps, [h['train_loss'] for h in history], marker='o', label='Train Loss')
axes[0].set_title('Method 14 Training Loss')
axes[0].set_xlabel('Epoch')
axes[0].grid(True, alpha=0.3)
axes[0].legend()

axes[1].plot(eps, [h['val']['mAP'] for h in history], marker='o', label='Val mAP')
axes[1].plot(eps, [h['val']['AP50'] for h in history], marker='s', label='Val AP50')
axes[1].plot(eps, [h['val']['AP75'] for h in history], marker='^', label='Val AP75')
axes[1].set_title('Method 14 Validation COCO Metrics')
axes[1].set_xlabel('Epoch')
axes[1].grid(True, alpha=0.3)
axes[1].legend()

plt.tight_layout()
plt.savefig(REPORT_DIR / 'method14_charts.png', dpi=150, bbox_inches='tight')
plt.show()"""
    ),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12.0"},
        "accelerator": "GPU",
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
NB_PATH.parent.mkdir(parents=True, exist_ok=True)
with open(NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2, ensure_ascii=False)
print(f"Generated Colab notebook: {NB_PATH}")
