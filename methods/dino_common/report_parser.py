"""Parser for DocLayNet TEST evaluation outputs of DINO+M2Doc and Methods 15-19.

Reads all artifacts in `methods/<method>/report/`:
  - `test_full_eval.json` (and optional `test_full_eval_raw.json`)
  - `evaluation_doclaynet_test.txt` (full output of `scripts/evaluate_predictions.py`)
  - `full_train_state.json`
  - `full_train_steps.csv`
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

METHOD_META: dict[str, dict[str, Any]] = {
    "dino_m2doc": {
        "short": "DINO+M2Doc",
        "label": "DINO+M2Doc (Baseline)",
        "arch": "DINO DETR + M2Doc Early/Late Fusion (Pretrained)",
        "color": "#64748b",
        "drive_file": "dino_m2doc_r50.pth",
        "infer_note": "Pretrained baseline (không tinh chỉnh)",
    },
    "method15": {
        "short": "M15 Relation",
        "label": "Method 15 — Relation-DINO",
        "arch": "Progressive 2D Geometric Relation Self-Attention (8D bias, zero-init)",
        "color": "#2563eb",
        "drive_file": "method15_relation_dino_best.pth",
        "infer_note": "Suy luận thô, không hậu xử lý",
    },
    "method16": {
        "short": "M16 Align",
        "label": "Method 16 — Align-DINO",
        "arch": "IoU-Aware VFL + Hybrid One-to-Many (k=4) + Merge/Split Suppression",
        "color": "#d97706",
        "drive_file": "method16_align_dino_best.pth",
        "infer_note": "Bắt buộc NMS class-wise IoU 0.5 lúc suy luận",
    },
    "method17": {
        "short": "M17 TypoOCR",
        "label": "Method 17 — TypoOCR-DINO",
        "arch": "8-ch Typography Grid Sidecar + OCR-Cluster Queries + Cell-Snap",
        "color": "#059669",
        "drive_file": "method17_typoocr_dino_best.pth",
        "infer_note": "Cell-snap theo ô text PDF lúc suy luận (--cell-snap)",
    },
    "method18": {
        "short": "M18 HiRes5S",
        "label": "Method 18 — HiRes5S-DINO",
        "arch": "5-Scale P2 Stride-4 Decoder Cross-Attention (resnet50_p2dec)",
        "color": "#7c3aed",
        "drive_file": "method18_hires5s_p2dec_dino_best.pth",
        "infer_note": "backbone_mode=resnet50_p2dec (P2 chỉ ở decoder)",
    },
    "method19": {
        "short": "M19 StructRel",
        "label": "Method 19 — StructRel-DINO",
        "arch": "Multi-Task Intra-Page Structural Relation Head + 2D Geo Bias",
        "color": "#dc2626",
        "drive_file": "method19_structrel_dino_best.pth",
        "infer_note": "with_geo_bias=True, rel_loss_weight=0.5",
    },
    "method20": {
        "short": "M20 DFINE",
        "label": "Method 20 — DFINE-DINO",
        "arch": "FDR Edge-Distribution Refinement + GO-LSD + P2 Decoder",
        "color": "#0284c7",
        "drive_file": "method20_dfine_dino_best.pth",
        "infer_note": "Suy luận thô (không cell-snap), P2 decoder + FDR",
    },
    "method21": {
        "short": "M21 DEIM-Align",
        "label": "Method 21 — DEIM-Align-DINO",
        "arch": "DEIM Matchability-Aware Loss (MAL) + Merge/Split Suppression",
        "color": "#ea580c",
        "drive_file": "method21_deim_align_dino_best.pth",
        "infer_note": "Post-hoc NMS class-wise IoU 0.5 (chọn trên valid)",
    },
    "method22": {
        "short": "M22 Synergy",
        "label": "Method 22 — Synergy-DINO",
        "arch": "P2-Dec (M18) + TypoSidecar (M17) + StructRel (M19) + Merge/Split (M16)",
        "color": "#16a34a",
        "drive_file": "method22_synergy_dino_best.pth",
        "infer_note": "Cell-snap theo ô text PDF lúc suy luận",
    },
    "method23": {
        "short": "M23 PureVision",
        "label": "Method 23 — DEIM-DFINE-DocLayout",
        "arch": "Pure-Vision D-FINE-Large (640px, 0 mBERT) + DEIM MAL + Reading-Order",
        "color": "#0d9488",
        "drive_file": "method23_deim_dfine_best.pth",
        "infer_note": "Thuần thị giác 640px (không mBERT, không pdf_cells)",
    },
    "method24": {
        "short": "M24 CellGraph",
        "label": "Method 24 — CellGraph-DINO",
        "arch": "Top-Down DINO + Bottom-Up 3-Layer Edge-Conditioned GAT trên pdf_cells",
        "color": "#9333ea",
        "drive_file": "method24_cellgraph_gat_best.pth",
        "infer_note": "Hậu tinh chỉnh đồ thị GAT trên pdf_cells (link_thr=0.5)",
    },
    "method25": {
        "short": "M25 Axial-RoDLA",
        "label": "Method 25 — Axial-RoDLA-DINO",
        "arch": "Zero-Gated Horizontal/Vertical Strip Attention (4-Scale Neck) + RoDLA",
        "color": "#e11d48",
        "drive_file": "method25_axial_rodla_dino_best.pth",
        "infer_note": "Suy luận thô, không hậu xử lý",
    },
    "method26": {
        "short": "M26 BookMap",
        "label": "Method 26 — BookMap-DINO",
        "arch": "22-ch LOO Book Layout Prior Heatmap Sidecar CNN (Zero-Gate, 4-Scale Neck)",
        "color": "#0369a1",
        "drive_file": "method26_book_map_dino_best.pth",
        "infer_note": "Zero-Leakage LOO BookMap 22-ch, suy luận thô (không cell-snap)",
    },
    "method27": {
        "short": "M27 BookProto",
        "label": "Method 27 — BookProto-DINO",
        "arch": "11-Class LOO Book Style Prototypes [11,16] + Zero-Gated Decoder Cross-Attn",
        "color": "#4f46e5",
        "drive_file": "method27_book_proto_dino_best.pth",
        "infer_note": "Zero-Leakage LOO Prototypes (~11 KB/book), suy luận thô",
    },
    "method28": {
        "short": "M28 BookFeat",
        "label": "Method 28 — BookFeat-DINO",
        "arch": "LOO Frozen-Backbone P4/P5 Residual-Concat + Context Dropout (0.1)",
        "color": "#0f766e",
        "drive_file": "method28_book_feat_dino_best.pth",
        "infer_note": "Zero-Leakage LOO memmap P4/P5, suy luận thô",
    },
    "method29": {
        "short": "M29 AnchorQuery",
        "label": "Method 29 — AnchorQuery-DINO",
        "arch": "Few-Shot 3–5 LOO Anchor Pages → Pre-Decoder Query Injection + Cross-Attn",
        "color": "#b45309",
        "drive_file": "method29_anchor_query_dino_best.pth",
        "infer_note": "Zero-Leakage LOO Anchor Queries (K≤48), suy luận thô",
    },
    "method30": {
        "short": "M30 BookTypo",
        "label": "Method 30 — BookTypo-DINO",
        "arch": "12-ch Book-Normalized Typography & Page-Parity Sidecar + Cell-Snap (0% Prior Labels)",
        "color": "#15803d",
        "drive_file": "method30_book_typo_dino_best.pth",
        "infer_note": "Book-Normalized Typography + Parity + Cell-Snap (0% nhãn trước)",
    },
    "method31": {
        "short": "M31 BookConsist",
        "label": "Method 31 — BookConsist-DINO",
        "arch": "D-FINE (FDR+GO-LSD) + Neighbor Window (t±1,2) Cross-Attn + Consistency Loss",
        "color": "#be123c",
        "drive_file": "method31_book_consist_dino_best.pth",
        "infer_note": "Flagship LOO Neighbor Window + D-FINE, suy luận thô",
    },
}

ALL_METHODS = ["dino_m2doc", "method15", "method16", "method17", "method18", "method19"]
METHODS_15_19 = ["method15", "method16", "method17", "method18", "method19"]
METHODS_20_25 = ["method20", "method21", "method22", "method23", "method24", "method25"]
METHODS_26_31 = ["method26", "method27", "method28", "method29", "method30", "method31"]
ALL_METHODS_15_25 = ["dino_m2doc", *METHODS_15_19, *METHODS_20_25]
ALL_METHODS_15_31 = ["dino_m2doc", *METHODS_15_19, *METHODS_20_25, *METHODS_26_31]
DOCLAYNET_CLASSES = [
    "Text", "List-item", "Section-header", "Page-footer", "Picture",
    "Page-header", "Table", "Formula", "Caption", "Footnote", "Title",
]


def _int(s: str) -> int:
    return int(s.replace(",", "").strip())


def _float(s: str) -> float:
    return float(s.replace(",", "").replace("%", "").replace("px", "").strip())


def parse_eval_txt(path: Path) -> dict[str, Any]:
    """Parse the full stdout saved by `scripts/evaluate_predictions.py`."""
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    out: dict[str, Any] = {}

    # Header line: Evaluation: method15 on doclaynet_test/test | 4999 images | GT=66,531 boxes | Predictions=69,880 boxes | IoU >= 0.5
    m = re.search(
        r"(\d+)\s+images\s*\|\s*GT=([\d,]+)\s+boxes\s*\|\s*Predictions=([\d,]+)\s+boxes",
        text,
    )
    if m:
        out["num_images"] = int(m.group(1))
        out["n_gt"] = _int(m.group(2))
        out["n_pred"] = _int(m.group(3))
        out["pred_gt_ratio"] = out["n_pred"] / out["n_gt"]

    def _parse_strict_or_loose(section_header: str) -> dict[str, Any]:
        idx = next(i for i, l in enumerate(lines) if section_header in l)
        sec: dict[str, Any] = {"per_class": {}}
        m_micro = re.search(
            r"Precision=([\d.]+)\s+Recall=([\d.]+)\s+F1=([\d.]+)\s+TP=(\d+)\s+FP=(\d+)\s+FN=(\d+)\s+mean IoU=([\d.]+)",
            lines[idx + 1],
        )
        if m_micro:
            sec["micro"] = {
                "precision": float(m_micro.group(1)),
                "recall": float(m_micro.group(2)),
                "f1": float(m_micro.group(3)),
                "tp": int(m_micro.group(4)),
                "fp": int(m_micro.group(5)),
                "fn": int(m_micro.group(6)),
                "mean_iou": float(m_micro.group(7)),
            }
        m_macro = re.search(
            r"Precision=([\d.]+)\s+Recall=([\d.]+)\s+F1=([\d.]+)",
            lines[idx + 2],
        )
        if m_macro:
            sec["macro"] = {
                "precision": float(m_macro.group(1)),
                "recall": float(m_macro.group(2)),
                "f1": float(m_macro.group(3)),
            }
        for line in lines[idx + 4 :]:
            if not line.strip():
                break
            parts = line.split()
            if len(parts) == 9:
                cls = parts[0]
                sec["per_class"][cls] = {
                    "gt": int(parts[1]),
                    "pred": int(parts[2]),
                    "tp": int(parts[3]),
                    "fp": int(parts[4]),
                    "fn": int(parts[5]),
                    "precision": float(parts[6]),
                    "recall": float(parts[7]),
                    "f1": float(parts[8]),
                }
        return sec

    out["strict"] = _parse_strict_or_loose("=== Strict (location and class) ===")
    out["loose"] = _parse_strict_or_loose("=== Localization-only (class ignored) ===")

    # 2-stage error analysis at IoU >= 0.95
    ea95: dict[str, Any] = {}
    m_det = re.search(
        r"Det-TP=([\d,]+)\s+Det-FP=([\d,]+)\s+Det-FN=([\d,]+)\s*\|\s*Det-P=\s*([\d.]+)%\s+Det-R=\s*([\d.]+)%\s+Det-F1=([\d.]+)",
        text,
    )
    if m_det:
        ea95.update(
            {
                "det_tp": _int(m_det.group(1)),
                "det_fp": _int(m_det.group(2)),
                "det_fn": _int(m_det.group(3)),
                "det_precision": float(m_det.group(4)) / 100.0,
                "det_recall": float(m_det.group(5)) / 100.0,
                "det_f1": float(m_det.group(6)),
            }
        )
    m_iou = re.search(
        r"IoU các cặp khớp:\s*mean=([\d.]+)\s+median=([\d.]+)\s+P10=([\d.]+)",
        text,
    )
    if m_iou:
        ea95.update(
            {
                "iou_mean": float(m_iou.group(1)),
                "iou_median": float(m_iou.group(2)),
                "iou_p10": float(m_iou.group(3)),
            }
        )
    m_cls = re.search(
        r"Gán nhãn đúng=([\d,]+)\s+Gán nhãn sai=([\d,]+)\s+Cls-Accuracy=\s*([\d.]+)%",
        text,
    )
    if m_cls:
        ea95.update(
            {
                "cls_correct": _int(m_cls.group(1)),
                "cls_wrong": _int(m_cls.group(2)),
                "cls_accuracy": float(m_cls.group(3)) / 100.0,
            }
        )
    m_e2e = re.search(
        r"E2E-P=\s*([\d.]+)%\s+E2E-R=\s*([\d.]+)%\s+E2E-F1=([\d.]+)",
        text,
    )
    if m_e2e:
        ea95.update(
            {
                "e2e_precision": float(m_e2e.group(1)) / 100.0,
                "e2e_recall": float(m_e2e.group(2)) / 100.0,
                "e2e_f1": float(m_e2e.group(3)),
            }
        )
    m_split = re.search(
        r"Tách\s*:\s*([\d,]+)\s+GT bị tách thành\s*([\d,]+)\s+mảnh\s*\(TB\s*([\d.]+)\s+mảnh/GT\)\s*\|\s*Split rate=\s*([\d.]+)%",
        text,
    )
    if m_split:
        ea95["split"] = {
            "gt": _int(m_split.group(1)),
            "fragments": _int(m_split.group(2)),
            "mean_fragments": float(m_split.group(3)),
            "rate": float(m_split.group(4)) / 100.0,
        }
    m_merge = re.search(
        r"Gộp\s*:\s*([\d,]+)\s+box gộp chứa\s*([\d,]+)\s+GT\s*\(TB\s*([\d.]+)\s+GT/box\)\s*\|\s*Merge rate=\s*([\d.]+)%\s*\|\s*cùng lớp=([\d,]+)\s+khác lớp=([\d,]+)",
        text,
    )
    if m_merge:
        ea95["merge"] = {
            "boxes": _int(m_merge.group(1)),
            "gt": _int(m_merge.group(2)),
            "mean_gt_per_box": float(m_merge.group(3)),
            "rate": float(m_merge.group(4)) / 100.0,
            "same_class": _int(m_merge.group(5)),
            "cross_class": _int(m_merge.group(6)),
        }
    m_complex = re.search(
        r"Phức tạp \(m GT – n pred\):\s*([\d,]+)\s+nhóm,\s*([\d,]+)\s+GT,\s*([\d,]+)\s+pred",
        text,
    )
    if m_complex:
        ea95["complex"] = {
            "groups": _int(m_complex.group(1)),
            "gt": _int(m_complex.group(2)),
            "pred": _int(m_complex.group(3)),
        }

    # Merge combos
    combos = []
    idx_mc = next((i for i, l in enumerate(lines) if "Các tổ hợp lớp bị gộp nhiều nhất:" in l), None)
    if idx_mc is not None:
        for line in lines[idx_mc + 1 :]:
            if not line.strip() or line.startswith("["):
                break
            m_c = re.match(r"\s+(.+?)\s+([\d,]+)\s*$", line)
            if m_c:
                combos.append((m_c.group(1).strip(), _int(m_c.group(2))))
    ea95["merge_combos"] = combos

    # Table A: GT fates
    table_a = []
    idx_a = next(i for i, l in enumerate(lines) if "[Bảng A – Số phận GT theo lớp" in l)
    for line in lines[idx_a + 2 :]:
        if line.strip().startswith("(") or not line.strip():
            break
        parts = line.split()
        if len(parts) == 14:
            table_a.append(
                {
                    "class": parts[0],
                    "gt": _int(parts[1]),
                    "correct": _int(parts[2]),
                    "cls_wrong": _int(parts[3]),
                    "loc": _int(parts[4]),
                    "both": _int(parts[5]),
                    "split": _int(parts[6]),
                    "merged": _int(parts[7]),
                    "complex": _int(parts[8]),
                    "missed": _int(parts[9]),
                    "split_fragments": _int(parts[10]),
                    "det_recall": float(parts[11]),
                    "cls_accuracy": float(parts[12]),
                    "e2e_recall": float(parts[13]),
                }
            )
    ea95["table_a"] = table_a

    # Table B: Pred fates
    table_b = []
    idx_b = next(i for i, l in enumerate(lines) if "[Bảng B – Nguồn gốc Pred theo lớp" in l)
    for line in lines[idx_b + 2 :]:
        if line.strip().startswith("(") or not line.strip():
            break
        parts = line.split()
        if len(parts) == 14:
            table_b.append(
                {
                    "class": parts[0],
                    "pred": _int(parts[1]),
                    "correct": _int(parts[2]),
                    "cls_wrong": _int(parts[3]),
                    "loc": _int(parts[4]),
                    "both": _int(parts[5]),
                    "duplicate": _int(parts[6]),
                    "split_fragment": _int(parts[7]),
                    "merge_box": _int(parts[8]),
                    "complex": _int(parts[9]),
                    "background": _int(parts[10]),
                    "merged_gt": _int(parts[11]),
                    "det_precision": float(parts[12]),
                    "e2e_precision": float(parts[13]),
                }
            )
    ea95["table_b"] = table_b

    # Table C: Confusion matrix + top confused pairs
    idx_c = next(i for i, l in enumerate(lines) if "[Bảng C – Confusion matrix" in l)
    conf_rows = {}
    conf_cols = []
    for line in lines[idx_c + 3 :]:
        if "Các cặp nhầm nhãn nhiều nhất" in line or not line.strip():
            break
        if line.startswith("GT \\ Pred"):
            conf_cols = line.split()[3:]
            continue
        m_row = re.match(r"^\s*(\S+)\s+(\S+)\s+(.+)$", line)
        if m_row:
            row_name = m_row.group(2)
            vals = [0 if v == "-" else _int(v) for v in m_row.group(3).split()]
            conf_rows[row_name] = vals
    ea95["confusion_cols"] = conf_cols
    ea95["confusion_rows"] = conf_rows

    top_wrong = []
    idx_w = next((i for i, l in enumerate(lines) if "Các cặp nhầm nhãn nhiều nhất" in l), None)
    if idx_w is not None:
        for line in lines[idx_w + 1 :]:
            if not line.strip() or line.startswith("["):
                break
            m_w = re.match(r"\s+(.+?)\s+→\s+(.+?)\s+([\d,]+)\s*$", line)
            if m_w:
                top_wrong.append((m_w.group(1).strip(), m_w.group(2).strip(), _int(m_w.group(3))))
    ea95["top_confused_pairs"] = top_wrong

    # Page-level stats at IoU 0.95
    m_pg = re.search(r"Trang hoàn hảo.*:\s*([\d,]+)/([\d,]+)\s*=\s*([\d.]+)%", text)
    if m_pg:
        ea95["perfect_pages"] = _int(m_pg.group(1))
        ea95["perfect_page_rate"] = float(m_pg.group(3)) / 100.0
    m_pge = re.search(r"TB mỗi trang:\s*([\d.]+)\s+GT không đúng,\s*([\d.]+)\s+pred không đúng", text)
    if m_pge:
        ea95["mean_gt_errors_per_page"] = float(m_pge.group(1))
        ea95["mean_pred_errors_per_page"] = float(m_pge.group(2))

    out["error_analysis_95"] = ea95

    # Localization reference scale (IoU >= 0.95)
    loc_ref = []
    idx_lr = next(i for i, l in enumerate(lines) if "[Thang đo tham chiếu độ khít box" in l)
    for line in lines[idx_lr + 7 :]:
        if not line.strip() or line.startswith("["):
            break
        parts = line.split()
        if len(parts) >= 13:
            eq_str = " ".join(parts[12:])
            eq_val = 0.25 if "<0.5px" in eq_str else (float("inf") if "lớn" in eq_str else _float(eq_str))
            loc_ref.append(
                {
                    "class": parts[0],
                    "pairs": _int(parts[1]),
                    "tolerance_px": _float(parts[2]),
                    "edge_err_median_px": _float(parts[3]),
                    "edge_err_p90_px": _float(parts[4]),
                    "le_1px_pct": _float(parts[5]),
                    "le_2px_pct": _float(parts[6]),
                    "pass_95_pct": _float(parts[7]),
                    "ceil_1px_pct": _float(parts[8]),
                    "ceil_2px_pct": _float(parts[9]),
                    "ceil_3px_pct": _float(parts[10]),
                    "ceil_5px_pct": _float(parts[11]),
                    "equiv_jitter_str": eq_str,
                    "equiv_jitter_px": eq_val,
                }
            )
    out["loc_reference"] = loc_ref

    # Multi-IoU summary (0.50, 0.75, 0.95)
    multi_iou = []
    idx_mi = next(i for i, l in enumerate(lines) if "[Tóm tắt theo ngưỡng IoU]" in l)
    for line in lines[idx_mi + 2 :]:
        if not line.strip().startswith("≥"):
            break
        parts = line.split()
        if len(parts) == 14:
            multi_iou.append(
                {
                    "iou": float(parts[0].replace("≥", "")),
                    "det_p": float(parts[1]),
                    "det_r": float(parts[2]),
                    "det_f1": float(parts[3]),
                    "cls_acc": float(parts[4]),
                    "e2e_p": float(parts[5]),
                    "e2e_r": float(parts[6]),
                    "e2e_f1": float(parts[7]),
                    "loc_err": _int(parts[8]),
                    "split": _int(parts[9]),
                    "merged": _int(parts[10]),
                    "missed": _int(parts[11]),
                    "background": _int(parts[12]),
                    "perfect_page_pct": _float(parts[13]),
                }
            )
    out["multi_iou"] = multi_iou

    # COCO-style mAP (score >= 0.30 exported predictions)
    coco_exp: dict[str, Any] = {"per_class": {}}
    idx_cc = next(i for i, l in enumerate(lines) if "=== COCO-style mAP (maxDets=100) ===" in l)
    m_c1 = re.search(r"mAP@\[\.5:\.95\]=([\d.]+)\s+mAP@\.5=([\d.]+)\s+mAP@\.75=([\d.]+)", lines[idx_cc + 1])
    if m_c1:
        coco_exp["map"] = float(m_c1.group(1))
        coco_exp["map50"] = float(m_c1.group(2))
        coco_exp["map75"] = float(m_c1.group(3))
    m_c2 = re.search(
        r"mAP small/medium/large=([\d.]+)/([\d.]+)/([\d.]+)\s+"
        r"AR@1/10/100=([\d.]+)/([\d.]+)/([\d.]+)\s+"
        r"AR small/medium/large=([\d.]+)/([\d.]+)/([\d.]+)",
        lines[idx_cc + 2],
    )
    if m_c2:
        coco_exp.update(
            {
                "map_small": float(m_c2.group(1)),
                "map_medium": float(m_c2.group(2)),
                "map_large": float(m_c2.group(3)),
                "ar1": float(m_c2.group(4)),
                "ar10": float(m_c2.group(5)),
                "ar100": float(m_c2.group(6)),
                "ar_small": float(m_c2.group(7)),
                "ar_medium": float(m_c2.group(8)),
                "ar_large": float(m_c2.group(9)),
            }
        )
    for line in lines[idx_cc + 4 :]:
        if not line.strip() or line.startswith("==="):
            break
        parts = line.split()
        if len(parts) == 3:
            coco_exp["per_class"][parts[0]] = {"ap": float(parts[1]), "ap50": float(parts[2])}
    out["coco_exported"] = coco_exp

    # Runtime
    m_rt = re.search(
        r"Time/page \((\d+) pages\):\s*mean=([\d.]+)s\s+median=([\d.]+)s\s+p95=([\d.]+)s",
        text,
    )
    if m_rt:
        out["runtime"] = {
            "pages": int(m_rt.group(1)),
            "mean_s": float(m_rt.group(2)),
            "median_s": float(m_rt.group(3)),
            "p95_s": float(m_rt.group(4)),
            "fps_mean": 1.0 / float(m_rt.group(2)),
            "fps_median": 1.0 / float(m_rt.group(3)),
        }

    return out


def load_method_report(root: Path, method: str) -> dict[str, Any]:
    """Load all saved report artifacts for a single method."""
    rep_dir = root / "methods" / method / "report"
    data: dict[str, Any] = {
        "method": method,
        "meta": METHOD_META[method],
        "report_dir": rep_dir,
    }
    eval_json = rep_dir / "test_full_eval.json"
    if eval_json.exists():
        data["test_json"] = json.loads(eval_json.read_text(encoding="utf-8"))
    elif (rep_dir / "test_eval_from_exports.json").exists():
        raw_exp = json.loads((rep_dir / "test_eval_from_exports.json").read_text(encoding="utf-8"))
        data["test_json"] = raw_exp.get(method, raw_exp)
    raw_json = rep_dir / "test_full_eval_raw.json"
    if raw_json.exists():
        data["test_raw_json"] = json.loads(raw_json.read_text(encoding="utf-8"))
    state_json = rep_dir / "full_train_state.json"
    if state_json.exists():
        data["train_state"] = json.loads(state_json.read_text(encoding="utf-8"))
    elif (rep_dir / "train_state.json").exists():
        data["train_state"] = json.loads((rep_dir / "train_state.json").read_text(encoding="utf-8"))
    else:
        data["train_state"] = {}
    eval_txt = rep_dir / "evaluation_doclaynet_test.txt"
    if eval_txt.exists():
        data["eval_txt"] = parse_eval_txt(eval_txt)
        data["eval_txt_raw"] = eval_txt.read_text(encoding="utf-8")
    steps_csv = rep_dir / "full_train_steps.csv"
    if steps_csv.exists():
        data["train_steps"] = pd.read_csv(steps_csv)
    return data


def load_all_reports(root: Path, methods: list[str] | None = None) -> dict[str, dict[str, Any]]:
    methods = methods or ALL_METHODS
    return {m: load_method_report(root, m) for m in methods}
