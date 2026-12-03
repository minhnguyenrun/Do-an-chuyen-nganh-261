"""Shared single-page DINO infrastructure for Methods 15-19 (No Book-Context).

Provides:
- `dino_loader`: Load pretrained `DINO_w_M2Doc` (`dino_m2doc_r50.pth`) with pure-PyTorch `mmcv_shim`.
- `typography_utils`: Single-page 8-ch Typography & Geometric Grid, OCR line-cluster proposals, and cell-snapping.
- `doclaynet_dataset`: Unified local + HuggingFace DocLayNet single-page dataset returning `DetDataSample`.
- `trainer`: Differential-LR training loop, resume, COCO evaluation, and standard prediction JSON export.
"""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

DOCLAYNET_CLASSES = (
    "Caption",
    "Footnote",
    "Formula",
    "List-item",
    "Page-footer",
    "Page-header",
    "Picture",
    "Section-header",
    "Table",
    "Text",
    "Title",
)

CLASS_TO_CAT_ID = {name: idx + 1 for idx, name in enumerate(DOCLAYNET_CLASSES)}
CAT_ID_TO_LABEL_IDX = {idx + 1: idx for idx in range(len(DOCLAYNET_CLASSES))}
TEXT_BEARING_LABEL_INDICES = (0, 1, 3, 4, 5, 7, 9, 10)  # Caption, Footnote, List-item, Page-footer/header, Section-header, Text, Title
