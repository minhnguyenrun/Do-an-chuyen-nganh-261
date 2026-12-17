"""Build comprehensive Overall Max-Setting Benchmark Comparison Notebook.

Reads ALL available models in `benchmarks/overall_max_eval/results/<model>/`
(`test_full_eval.json` + `evaluation_doclaynet_test.txt`) and generates
`benchmarks/overall_max_eval/overall_max_comparison.ipynb` covering EVERY
metric from `src/common/metrics.py` & `scripts/evaluate_predictions.py`
(excluding runtime timing, which will be benchmarked separately).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent


def md_cell(text: str) -> dict[str, Any]:
    lines = text.strip("\n").splitlines()
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in lines[:-1]] + ([lines[-1]] if lines else []),
    }


def code_cell(code: str) -> dict[str, Any]:
    lines = code.strip("\n").splitlines()
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in lines[:-1]] + ([lines[-1]] if lines else []),
    }


def build_notebook() -> dict[str, Any]:
    cells: list[dict[str, Any]] = []

    cells.append(
        md_cell(
            """# Đánh Giá Tổng Thể Max-Setting — Toàn Bộ Các Mô Hình & Phương Pháp trên DocLayNet TEST (4,999 trang)

Notebook tổng hợp kết quả đánh giá chuẩn hóa ở **cấu hình tối đa (Max Setting)** trên toàn bộ **4,999 trang DocLayNet TEST (66,531 GT boxes)** cho tất cả các nhóm mô hình của đồ án:
- **Nhóm Baseline công nghiệp / học thuật**: `M2Doc` (Cascade Mask R-CNN R50), `DINO+M2Doc`, `Docling` (Flagship Heron-101), `PaddleOCR-VL` (PP-DocLayoutV2).
- **Nhóm Phương pháp 2-Stage & Book-Context (Methods 1, 8, 9, 10, 11, 12 Stage 02)**: `Method 1` (YOLOv8n + Multimodal Transformer), `Method 8` (RT-DETRv2 + 22ch Sidecar), `Method 9` (YOLO26 + 22ch Sidecar), `Method 10` (RT-DETRv2 + Frozen Book-Context), `Method 11` (RT-DETRv2 + Residual-Concat Book-Context), `Method 12 s02` (YOLO26 + Early 19ch + Late Anchor).
- **Nhóm Single-Page DINO (Methods 15–19)**: `M15 Relation-DINO`, `M16 Align-DINO (+NMS)`, `M17 TypoOCR-DINO (+Cell-Snap)`, `M18 HiRes5S-DINO (P2-Dec)`, `M19 StructRel-DINO`.
- **Nhóm Thế hệ mới 2024–2026 (Methods 20–25)**: `M20 DFINE-DINO`, `M21 DEIM-Align-DINO`, `M22 Synergy-DINO (+Cell-Snap)`, `M23 PureVision D-FINE`, `M24 CellGraph GAT`, `M25 Axial-RoDLA-DINO`.
- **Nhóm Book-Context Zero-Leakage LOO trên DINO+M2Doc (Methods 26–31)**: `M26 BookMap-DINO`, `M27 BookProto-DINO`, `M28 BookFeat-DINO`, `M29 AnchorQuery-DINO`, `M30 BookTypo-DINO (+Cell-Snap)`, `M31 BookConsist-DINO`.
- **Nhóm Kiến trúc đa tầng độc lập (`method_uni` — Colab 4,999 trang)**: `DocLayout-YOLO` (Nhánh A), `Class-Aware WBF`, và `GraphCascade-DINO` (`Cascade-3.0 M2-DINO`, `thr=0.30` & `tau_keep=0.55`).

### Giao thức đánh giá thống nhất (100% đồng nhất với Methods 15–19)
- **COCO mAP đầy đủ (`score ≥ 0.001`, `maxDets=100`)**: `mAP@[.5:.95]`, `AP50`, `AP75`, `AP95`, `AP_small/medium/large`, Per-class `AP`/`AP50`.
- **COCO Exported & Average Recall (`score ≥ 0.30`)**: `AR@1/10/100`, `AR_small/medium/large`.
- **Strict & Loose Evaluation (`IoU ≥ 0.50`, `score ≥ 0.30`)**: Micro/Macro Precision, Recall, F1, TP/FP/FN, Mean IoU, Pred/GT ratio.
- **Phân tích lỗi 2 giai đoạn & Đa ngưỡng IoU (`≥0.50 / 0.75 / 0.95`)**: `Det-F1`, `Cls-Acc`, `E2E-F1`, `Merge` (cùng lớp vs khác lớp), `Split`, `Complex`, `Missed`, `Background`, `Perfect-Page`, Bảng A (8 số phận GT) & Bảng B (9 nguồn gốc Pred).
- **Thang đo tham chiếu độ khít biên (`jitter_ceiling` & `equivalent_jitter_px` @ IoU ≥ 0.95)**: Lệch biên median & P90 (px), `≤1px`, `≤2px`, `Đạt ≥0.95 (%)`, `Equivalent jitter (px)`.
- *(Ghi chú: Không bao gồm đo thời gian / FPS — sẽ benchmark độc lập ở bước sau.)*"""
        )
    )

    cells.append(
        code_cell(
            """from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

ROOT = Path.cwd().resolve()
while ROOT != ROOT.parent and not (ROOT / "methods" / "dino_common").is_dir():
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from methods.dino_common.report_parser import DOCLAYNET_CLASSES, parse_eval_txt

RESULTS_DIR = ROOT / "benchmarks" / "overall_max_eval" / "results"

MODEL_ORDER = [
    ("docling",      "Docling (Heron-101)",     "Baseline",    "#0ea5e9"),
    ("paddleocr_vl", "PaddleOCR-VL (PP-V2)",    "Baseline",    "#14b8a6"),
    ("m2doc",        "M2Doc (Cascade R50)",     "Baseline",    "#64748b"),
    ("dino_m2doc",   "DINO+M2Doc (Base)",       "Baseline",    "#475569"),
    ("method1",      "Method 1 (YOLO+Trans)",   "Custom M1–12","#a855f7"),
    ("method8",      "Method 8 (RTDETR+Side)",  "Custom M1–12","#f97316"),
    ("method9",      "Method 9 (YOLO26+Side)",  "Custom M1–12","#eab308"),
    ("method10",     "Method 10 (BookCtx)",     "Custom M1–12","#ec4899"),
    ("method11",     "Method 11 (ResConcat)",   "Custom M1–12","#f43f5e"),
    ("method12_s02", "Method 12 (Stage 02)",    "Custom M1–12","#84cc16"),
    ("method15",     "M15 Relation-DINO",       "DINO M15–19", "#2563eb"),
    ("method16",     "M16 Align-DINO (+NMS)",   "DINO M15–19", "#d97706"),
    ("method17",     "M17 TypoOCR (+Snap)",     "DINO M15–19", "#059669"),
    ("method18",     "M18 HiRes5S (P2-Dec)",    "DINO M15–19", "#7c3aed"),
    ("method19",     "M19 StructRel-DINO",      "DINO M15–19", "#dc2626"),
    ("method20",     "M20 DFINE-DINO (Raw)",    "NextGen M20–25", "#0284c7"),
    ("method21",     "M21 DEIM-Align (+NMS)",   "NextGen M20–25", "#ea580c"),
    ("method22",     "M22 Synergy (+Snap)",     "NextGen M20–25", "#16a34a"),
    ("method23",     "M23 PureVision D-FINE",   "NextGen M20–25", "#0d9488"),
    ("method24",     "M24 CellGraph GAT",       "NextGen M20–25", "#9333ea"),
    ("method25",     "M25 Axial-RoDLA-DINO",    "NextGen M20–25", "#e11d48"),
    ("method26",     "M26 BookMap-DINO (LOO)",  "BookCtx M26–31", "#0369a1"),
    ("method27",     "M27 BookProto-DINO",      "BookCtx M26–31", "#4f46e5"),
    ("method28",     "M28 BookFeat-DINO",       "BookCtx M26–31", "#0f766e"),
    ("method29",     "M29 AnchorQuery-DINO",    "BookCtx M26–31", "#b45309"),
    ("method30",     "M30 BookTypo (+Snap)",    "BookCtx M26–31", "#15803d"),
    ("method31",     "M31 BookConsist-DINO",    "BookCtx M26–31", "#be123c"),
]

plt.rcParams.update({
    "figure.dpi": 125,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "font.size": 9.5,
})

data = {}
active_models = []
for key, label, group, color in MODEL_ORDER:
    d = RESULTS_DIR / key
    jf = d / "test_full_eval.json"
    tf = d / "evaluation_doclaynet_test.txt"
    if jf.exists() and tf.exists():
        data[key] = {
            "label": label, "group": group, "color": color,
            "json": json.loads(jf.read_text(encoding="utf-8")),
            "txt": parse_eval_txt(tf),
        }
        active_models.append((key, label, group, color))

print(f"Loaded {len(active_models)}/{len(MODEL_ORDER)} evaluated models from {RESULTS_DIR}:")
for k, lbl, grp, _ in active_models:
    j = data[k]["json"]
    print(f"  - {lbl:26s} [{grp:12s}] | mAP={j['mAP']*100:5.2f}% | AP95={j['AP95']*100:5.2f}% | StrictF1={j['strict_micro_f1']*100:5.2f}% | Merge={j['merge_gt_rate']*100:4.2f}%")"""
        )
    )

    # Section 1: COCO mAP & AR
    cells.append(
        md_cell(
            """## Phần 1 — COCO-style mAP (`score ≥ 0.001`) & Average Recall (`score ≥ 0.30`)"""
        )
    )
    cells.append(
        code_cell(
            """rows_coco = []
for k, lbl, grp, _ in active_models:
    j = data[k]["json"]
    ce = data[k]["txt"]["coco_exported"]
    rows_coco.append({
        "Model": lbl, "Nhóm": grp,
        "mAP (%)": j["mAP"]*100, "AP50 (%)": j["AP50"]*100, "AP75 (%)": j["AP75"]*100, "AP95 (%)": j["AP95"]*100,
        "AP_S (%)": j["AP_small"]*100, "AP_M (%)": j["AP_medium"]*100, "AP_L (%)": j["AP_large"]*100,
        "AR@1 (%)": ce["ar1"]*100, "AR@10 (%)": ce["ar10"]*100, "AR@100 (%)": ce["ar100"]*100,
        "AR_S (%)": ce["ar_small"]*100, "AR_M (%)": ce["ar_medium"]*100, "AR_L (%)": ce["ar_large"]*100,
    })
df_coco = pd.DataFrame(rows_coco).sort_values("mAP (%)", ascending=False)
num_cols = [c for c in df_coco.columns if "(%)" in c]
display(Markdown("### Bảng 1.1 — Xếp hạng toàn bộ mô hình theo Full COCO mAP@[.5:.95] (Max Setting)"))
display(df_coco.style.format({c: "{:.2f}" for c in num_cols}).highlight_max(subset=num_cols, color="#dcfce7").hide(axis="index"))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.2), sharey=True)
y = np.arange(len(df_coco))
colors_sorted = [next(c for _, l, _, c in active_models if l == m) for m in df_coco["Model"]]
ax1.barh(y, df_coco["mAP (%)"], color=colors_sorted, height=0.68)
ax1.set_yticks(y)
ax1.set_yticklabels(df_coco["Model"])
ax1.invert_yaxis()
ax1.set_xlim(0, 102)
ax1.set_xlabel("Full COCO mAP@[.5:.95] (%)")
ax1.set_title("Xếp hạng Full COCO mAP (score ≥ 0.001)", fontweight="bold")
for i, v in enumerate(df_coco["mAP (%)"]):
    ax1.text(v + 0.6, i, f"{v:.2f}%", va="center", fontsize=8.5, fontweight="bold")

ax2.barh(y - 0.18, df_coco["AP50 (%)"], 0.34, label="AP50", color="#3b82f6", alpha=0.85)
ax2.barh(y + 0.18, df_coco["AP95 (%)"], 0.34, label="AP95", color="#f59e0b", alpha=0.9)
ax2.set_xlim(0, 105)
ax2.set_xlabel("Điểm (%)")
ax2.set_title("So sánh AP50 vs AP95 (độ khít biên siêu cao)", fontweight="bold")
ax2.legend(loc="lower right")
for i, (v50, v95) in enumerate(zip(df_coco["AP50 (%)"], df_coco["AP95 (%)"])):
    ax2.text(v95 + 0.6, i + 0.18, f"{v95:.1f}", va="center", fontsize=7.8, color="#92400e")
plt.tight_layout()
plt.show()"""
        )
    )

    # Section 2: Strict vs Loose
    cells.append(
        md_cell(
            """## Phần 2 — Đánh giá Strict & Loose (`evaluate`, IoU ≥ 0.50, score ≥ 0.30)"""
        )
    )
    cells.append(
        code_cell(
            """rows_sl = []
for k, lbl, grp, _ in active_models:
    j = data[k]["json"]
    et = data[k]["txt"]
    s_mi, s_ma = et["strict"]["micro"], et["strict"]["macro"]
    l_mi, l_ma = et["loose"]["micro"], et["loose"]["macro"]
    rows_sl.append({
        "Model": lbl, "Pred/GT": et["pred_gt_ratio"],
        "Strict P (%)": j["strict_micro_precision"]*100,
        "Strict R (%)": j["strict_micro_recall"]*100,
        "Strict Micro F1 (%)": j["strict_micro_f1"]*100,
        "Strict Macro F1 (%)": j["strict_macro_f1"]*100,
        "Mean IoU (%)": s_mi["mean_iou"]*100,
        "Loose Micro F1 (%)": j["loose_micro_f1"]*100,
        "Loose Macro F1 (%)": l_ma["f1"]*100,
        "Cls-Acc (%)": j["cls_accuracy"]*100,
    })
df_sl = pd.DataFrame(rows_sl).sort_values("Strict Micro F1 (%)", ascending=False)
pct_cols = [c for c in df_sl.columns if "(%)" in c]
display(Markdown("### Bảng 2.1 — Tổng hợp Strict vs Loose Precision/Recall/F1 & Classification Accuracy"))
display(df_sl.style.format({**{c: "{:.2f}" for c in pct_cols}, "Pred/GT": "{:.3f}"})
        .highlight_max(subset=pct_cols, color="#dcfce7").hide(axis="index"))"""
        )
    )

    # Section 3: Per-class AP & F1
    cells.append(
        md_cell(
            """## Phần 3 — Ma trận Per-Class COCO AP & Strict F1 (11 lớp DocLayNet)"""
        )
    )
    cells.append(
        code_cell(
            """ordered_keys = [next(k for k, l, _, _ in active_models if l == m) for m in df_coco["Model"]]
ordered_labels = list(df_coco["Model"])

df_ap_cls = pd.DataFrame(
    {data[k]["label"]: [data[k]["json"]["per_category"][c]["ap"]*100 for c in DOCLAYNET_CLASSES] for k in ordered_keys},
    index=DOCLAYNET_CLASSES,
)
df_f1_cls = pd.DataFrame(
    {data[k]["label"]: [data[k]["json"]["per_class_f1"][c]*100 for c in DOCLAYNET_CLASSES] for k in ordered_keys},
    index=DOCLAYNET_CLASSES,
)
display(Markdown("### Bảng 3.1 — Per-Class COCO AP@[.5:.95] (%)"))
display(df_ap_cls.style.format("{:.2f}").highlight_max(axis=1, color="#dcfce7"))
display(Markdown("### Bảng 3.2 — Per-Class Strict F1 (%)"))
display(df_f1_cls.style.format("{:.2f}").highlight_max(axis=1, color="#dcfce7"))

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15.5, 10.5))
im1 = ax1.imshow(df_ap_cls.values, cmap="YlGn", vmin=50, vmax=98, aspect="auto")
ax1.set_xticks(range(len(ordered_labels)))
ax1.set_xticklabels(ordered_labels, rotation=28, ha="right", fontsize=8.5)
ax1.set_yticks(range(len(DOCLAYNET_CLASSES)))
ax1.set_yticklabels(DOCLAYNET_CLASSES)
for i in range(df_ap_cls.shape[0]):
    for j in range(df_ap_cls.shape[1]):
        v = df_ap_cls.values[i, j]
        ax1.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7.5, color="white" if v > 84 else "#0f172a")
ax1.set_title("Heatmap Per-Class COCO AP@[.5:.95] (%)", fontweight="bold")
plt.colorbar(im1, ax=ax1, fraction=0.02, pad=0.02)

im2 = ax2.imshow(df_f1_cls.values, cmap="YlGnBu", vmin=50, vmax=96, aspect="auto")
ax2.set_xticks(range(len(ordered_labels)))
ax2.set_xticklabels(ordered_labels, rotation=28, ha="right", fontsize=8.5)
ax2.set_yticks(range(len(DOCLAYNET_CLASSES)))
ax2.set_yticklabels(DOCLAYNET_CLASSES)
for i in range(df_f1_cls.shape[0]):
    for j in range(df_f1_cls.shape[1]):
        v = df_f1_cls.values[i, j]
        ax2.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7.5, color="white" if v > 84 else "#0f172a")
ax2.set_title("Heatmap Per-Class Strict F1 (%)", fontweight="bold")
plt.colorbar(im2, ax=ax2, fraction=0.02, pad=0.02)
plt.tight_layout()
plt.show()"""
        )
    )

    # Section 4: 2-stage Error Analysis & Multi-IoU
    cells.append(
        md_cell(
            """## Phần 4 — Phân tích lỗi 2 giai đoạn, Tách/Gộp & Đa ngưỡng IoU (`error_analysis`)"""
        )
    )
    cells.append(
        code_cell(
            """rows_err = []
for k in ordered_keys:
    j = data[k]["json"]
    et = data[k]["txt"]
    ea = et["error_analysis_95"]
    mi50, mi75, mi95 = et["multi_iou"][0], et["multi_iou"][1], et["multi_iou"][2]
    rows_err.append({
        "Model": data[k]["label"],
        "Merge @0.50 (%) ↓": j["merge_gt_rate"]*100,
        "Split @0.50 (%) ↓": j["split_gt_rate"]*100,
        "Missed @0.50 (%) ↓": j["missed_rate"]*100,
        "BG @0.50 (%) ↓": j["bg_rate"]*100,
        "Perfect @0.50 (%)": j["perfect_page_rate"]*100,
        "E2E-F1 @0.50 (%)": mi50["e2e_f1"]*100,
        "E2E-F1 @0.75 (%)": mi75["e2e_f1"]*100,
        "E2E-F1 @0.95 (%)": mi95["e2e_f1"]*100,
        "Perfect @0.95 (%)": ea["perfect_page_rate"]*100,
        "TB GT lỗi/tr @0.95 ↓": ea["mean_gt_errors_per_page"],
    })
df_err = pd.DataFrame(rows_err)
low_c = [c for c in df_err.columns if "↓" in c]
high_c = [c for c in df_err.columns if c != "Model" and "↓" not in c]
display(Markdown("### Bảng 4.1 — Phân tích lỗi cấu trúc & độ bền đa ngưỡng IoU (0.50 → 0.75 → 0.95)"))
display(df_err.style.format({c: "{:.2f}" for c in df_err.columns if c != "Model"})
        .highlight_min(subset=low_c, color="#dcfce7")
        .highlight_max(subset=high_c, color="#dcfce7").hide(axis="index"))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.5))
y = np.arange(len(df_err))
ax1.barh(y - 0.18, df_err["Merge @0.50 (%) ↓"], 0.34, label="Merge GT (%)", color="#ef4444")
ax1.barh(y + 0.18, df_err["Missed @0.50 (%) ↓"], 0.34, label="Missed GT (%)", color="#64748b")
ax1.set_yticks(y)
ax1.set_yticklabels(df_err["Model"])
ax1.invert_yaxis()
ax1.set_xlabel("Tỷ lệ lỗi (%) — càng thấp càng tốt")
ax1.set_title("So sánh lỗi Gộp (Merge) & Bỏ sót (Missed) tại IoU ≥ 0.50", fontweight="bold")
ax1.legend()

for k in ordered_keys:
    mi = data[k]["txt"]["multi_iou"]
    ax2.plot([0.50, 0.75, 0.95], [r["e2e_f1"]*100 for r in mi], marker="o", lw=1.9,
             color=data[k]["color"], label=data[k]["label"])
ax2.set_xticks([0.50, 0.75, 0.95])
ax2.set_xlabel("Ngưỡng IoU")
ax2.set_ylabel("End-to-End F1 (%)")
ax2.set_title("Độ bền E2E-F1 khi tăng ngưỡng IoU (0.50 → 0.95)", fontweight="bold")
ax2.legend(fontsize=7.3, ncol=2, loc="lower left")
plt.tight_layout()
plt.show()"""
        )
    )

    # Section 5: Localization Reference (jitter_ceiling & equivalent_jitter_px)
    cells.append(
        md_cell(
            """## Phần 5 — Thang đo tham chiếu độ khít biên (`jitter_ceiling` & `equivalent_jitter_px` @ IoU ≥ 0.95)"""
        )
    )
    cells.append(
        code_cell(
            """rows_lr = []
for k in ordered_keys:
    lr = data[k]["txt"]["loc_reference"]
    tot = next(r for r in lr if r["class"] == "TỔNG")
    rows_lr.append({
        "Model": data[k]["label"],
        "#Cặp khớp": tot["pairs"],
        "Lệch biên Med (px) ↓": tot["edge_err_median_px"],
        "P90 (px) ↓": tot["edge_err_p90_px"],
        "≤1px (%)": tot["le_1px_pct"],
        "≤2px (%)": tot["le_2px_pct"],
        "Đạt IoU ≥ 0.95 (%)": tot["pass_95_pct"],
        "Tương đương jitter": tot["equiv_jitter_str"],
    })
df_lr = pd.DataFrame(rows_lr)
display(Markdown("### Bảng 5.1 — Độ khít biên theo pixel & Equivalent Jitter trên tất cả mô hình"))
display(df_lr.style.format({
    "#Cặp khớp": "{:,}", "Lệch biên Med (px) ↓": "{:.2f}", "P90 (px) ↓": "{:.1f}",
    "≤1px (%)": "{:.1f}", "≤2px (%)": "{:.1f}", "Đạt IoU ≥ 0.95 (%)": "{:.1f}",
}).highlight_min(subset=["Lệch biên Med (px) ↓", "P90 (px) ↓"], color="#dcfce7")
  .highlight_max(subset=["≤1px (%)", "≤2px (%)", "Đạt IoU ≥ 0.95 (%)"], color="#dcfce7")
  .hide(axis="index"))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.5), sharey=True)
y = np.arange(len(df_lr))
colors_sorted = [data[k]["color"] for k in ordered_keys]
ax1.barh(y, df_lr["Lệch biên Med (px) ↓"], color=colors_sorted, height=0.65)
ax1.set_yticks(y)
ax1.set_yticklabels(df_lr["Model"])
ax1.invert_yaxis()
ax1.set_xlabel("Median Edge Error (px) — càng nhỏ càng tốt")
ax1.set_title("Sai lệch biên trung vị (px) trên 4 cạnh", fontweight="bold")
for i, v in enumerate(df_lr["Lệch biên Med (px) ↓"]):
    ax1.text(v + 0.04, i, f"{v:.2f} px", va="center", fontsize=8)

ax2.barh(y, df_lr["Đạt IoU ≥ 0.95 (%)"], color=colors_sorted, height=0.65)
ax2.axvline(61.8, color="#10b981", ls="--", lw=1.3, label="Trần ±1 px (61.8%)")
ax2.axvline(40.5, color="#f59e0b", ls="--", lw=1.3, label="Trần ±2 px (40.5%)")
ax2.set_xlim(0, 102)
ax2.set_xlabel("Tỷ lệ cặp box đạt IoU ≥ 0.95 (%)")
ax2.set_title("Tỷ lệ đạt độ khít IoU ≥ 0.95 so với Trần nhiễu", fontweight="bold")
ax2.legend(loc="lower right")
for i, v in enumerate(df_lr["Đạt IoU ≥ 0.95 (%)"]):
    ax2.text(v + 0.8, i, f"{v:.1f}%", va="center", fontsize=8)
plt.tight_layout()
plt.show()"""
        )
    )

    # Section 6: method_uni (GraphCascade-DINO / Cascade-3.0 M2-DINO) Colab 4999-page results
    cells.append(
        md_cell(
            """## Phần 6 — Kết quả nhánh kiến trúc đa tầng độc lập `method_uni` (`GraphCascade-DINO`, Colab, 4.999 trang DocLayNet TEST)

Nguồn dữ liệu: `method2/Kết quả/Cascade_3_0_M2_DINO_EndToEnd.ipynb` (Cell 35 — chạy trên toàn bộ **4.999 trang DocLayNet TEST** trên Google Colab GPU NVIDIA L4, `tau_keep_coco=0.05`)."""
        )
    )
    cells.append(
        code_cell(
            """uni_summary = [
    {
        "Mốc / Cấu hình": "Mốc 1: Nhánh A (DocLayout-YOLO)",
        "mAP (%)": 73.71, "AP50 (%)": 87.15, "AP75 (%)": 78.25, "AP95 (%)": 39.17, "AP_S (%)": 60.57,
        "Strict F1 (%)": 87.97, "Macro F1 (%)": 85.56, "Merge (%) ↓": 3.47, "Split (%) ↓": 0.47,
        "Cls-Acc (%)": 95.94, "Perfect (%)": 32.57, "s/trang ↓": 0.054,
    },
    {
        "Mốc / Cấu hình": "Mốc 2: Class-Aware WBF",
        "mAP (%)": 73.50, "AP50 (%)": 89.76, "AP75 (%)": 80.66, "AP95 (%)": 27.80, "AP_S (%)": 53.70,
        "Strict F1 (%)": 79.83, "Macro F1 (%)": 80.86, "Merge (%) ↓": 1.39, "Split (%) ↓": 0.33,
        "Cls-Acc (%)": 95.43, "Perfect (%)": 23.22, "s/trang ↓": 0.155,
    },
    {
        "Mốc / Cấu hình": "Mốc 3: GraphCascade-DINO (thr=0.30)",
        "mAP (%)": 71.09, "AP50 (%)": 89.34, "AP75 (%)": 81.10, "AP95 (%)": 16.94, "AP_S (%)": 52.73,
        "Strict F1 (%)": 89.94, "Macro F1 (%)": 86.94, "Merge (%) ↓": 4.28, "Split (%) ↓": 0.41,
        "Cls-Acc (%)": 95.93, "Perfect (%)": 46.31, "s/trang ↓": 0.186,
    },
    {
        "Mốc / Cấu hình": "Mốc 3: GraphCascade-DINO (tau_keep=0.55)",
        "mAP (%)": 68.31, "AP50 (%)": 85.23, "AP75 (%)": 78.03, "AP95 (%)": 16.60, "AP_S (%)": 49.90,
        "Strict F1 (%)": 89.91, "Macro F1 (%)": 86.79, "Merge (%) ↓": 4.36, "Split (%) ↓": 0.39,
        "Cls-Acc (%)": 95.85, "Perfect (%)": 47.21, "s/trang ↓": 0.186,
    },
]
df_uni = pd.DataFrame(uni_summary)
uni_hi = [c for c in df_uni.columns if c != "Mốc / Cấu hình" and "↓" not in c]
uni_lo = [c for c in df_uni.columns if "↓" in c]
display(Markdown("### Bảng 6.1 — Kết quả 3 mốc của `method_uni` trên toàn bộ 4.999 trang DocLayNet TEST (Colab)"))
display(
    df_uni.style.format({c: "{:.3f}" if "s/trang" in c else "{:.2f}" for c in df_uni.columns if c != "Mốc / Cấu hình"})
    .highlight_max(subset=uni_hi, color="#dcfce7")
    .highlight_min(subset=uni_lo, color="#dcfce7")
    .hide(axis="index")
)

uni_per_class = [
    ("Caption",        72.29, 70.51, 87.84, 87.75, 78.06, 86.25),
    ("Footnote",       66.44, 68.24, 82.82, 85.16, 80.15, 74.45),
    ("Formula",        72.15, 75.19, 93.72, 94.98, 89.14, 91.59),
    ("List-item",      82.25, 77.98, 93.45, 91.29, 86.15, 90.60),
    ("Page-footer",    57.80, 62.68, 90.74, 94.94, 76.87, 92.44),
    ("Page-header",    70.02, 63.91, 88.35, 86.69, 80.74, 88.55),
    ("Picture",        76.84, 58.39, 86.80, 85.51, 68.42, 82.40),
    ("Section-header", 66.78, 71.32, 92.23, 91.72, 81.16, 88.15),
    ("Table",          85.45, 80.71, 91.54, 88.67, 85.22, 88.03),
    ("Text",           84.17, 83.44, 94.15, 92.22, 78.39, 91.52),
    ("Title",          74.32, 69.64, 85.72, 83.84, 85.11, 82.40),
]
df_uni_cls = pd.DataFrame(
    uni_per_class,
    columns=["Class", "WBF AP (%)", "GraphCascade AP (%)", "WBF AP50 (%)", "GraphCascade AP50 (%)", "WBF St-F1 (%)", "GraphCascade St-F1 (%)"],
)
df_uni_cls["Δ St-F1 (%)"] = df_uni_cls["GraphCascade St-F1 (%)"] - df_uni_cls["WBF St-F1 (%)"]
display(Markdown("### Bảng 6.2 — Chi tiết 11 lớp DocLayNet (WBF vs GraphCascade-DINO, 4.999 trang TEST)"))
display(
    df_uni_cls.style.format({c: "{:+.2f}" if "Δ" in c else "{:.2f}" for c in df_uni_cls.columns if c != "Class"})
    .highlight_max(subset=["GraphCascade AP (%)", "GraphCascade AP50 (%)", "GraphCascade St-F1 (%)", "Δ St-F1 (%)"], color="#dcfce7")
    .hide(axis="index")
)

ref_keys = ["method30", "method18", "dino_m2doc", "m2doc", "docling", "method23"]
rows_cmp = []
for k in ref_keys:
    if k in data:
        j = data[k]["json"]
        rows_cmp.append({
            "Model": data[k]["label"],
            "mAP (%)": j["mAP"]*100, "AP50 (%)": j["AP50"]*100, "AP75 (%)": j["AP75"]*100,
            "AP95 (%)": j["AP95"]*100, "Strict F1 (%)": j["strict_micro_f1"]*100,
            "Macro F1 (%)": j["strict_macro_f1"]*100, "Perfect (%)": j["perfect_page_rate"]*100,
            "Ghi chú": "Max-Setting (4.999 trang)",
        })
rows_cmp.append({
    "Model": "GraphCascade-DINO (thr=0.30)",
    "mAP (%)": 71.09, "AP50 (%)": 89.34, "AP75 (%)": 81.10,
    "AP95 (%)": 16.94, "Strict F1 (%)": 89.94,
    "Macro F1 (%)": 86.94, "Perfect (%)": 46.31,
    "Ghi chú": "Colab 4.999 trang (tau_keep_coco=0.05, 0.186 s/tr)",
})
rows_cmp.append({
    "Model": "GraphCascade-DINO (tau_keep=0.55)",
    "mAP (%)": 68.31, "AP50 (%)": 85.23, "AP75 (%)": 78.03,
    "AP95 (%)": 16.60, "Strict F1 (%)": 89.91,
    "Macro F1 (%)": 86.79, "Perfect (%)": 47.21,
    "Ghi chú": "Colab 4.999 trang (tối ưu F1/Perfect, 0.186 s/tr)",
})
df_cmp = pd.DataFrame(rows_cmp).sort_values("Strict F1 (%)", ascending=False)
display(Markdown("### Bảng 6.3 — Đối chiếu `GraphCascade-DINO` với các mốc đại diện trong `overall_max_eval`"))
display(
    df_cmp.style.format({c: "{:.2f}" for c in df_cmp.columns if "(%)" in c})
    .highlight_max(subset=[c for c in df_cmp.columns if "(%)" in c], color="#dcfce7")
    .hide(axis="index")
)

fig, ax = plt.subplots(figsize=(11.5, 4.6))
metrics_plot = ["Strict F1 (%)", "Macro F1 (%)", "AP75 (%)", "Perfect (%)"]
x = np.arange(len(metrics_plot))
w = 0.20
bars = [
    ("Nhánh A (YOLO)", [87.97, 85.56, 78.25, 32.57], "#64748b"),
    ("Class-Aware WBF", [79.83, 80.86, 80.66, 23.22], "#f59e0b"),
    ("GraphCascade-DINO (0.30)", [89.94, 86.94, 81.10, 46.31], "#2563eb"),
]
if "dino_m2doc" in data:
    jd = data["dino_m2doc"]["json"]
    bars.append(("DINO+M2Doc (Base)", [jd["strict_micro_f1"]*100, jd["strict_macro_f1"]*100, jd["AP75"]*100, jd["perfect_page_rate"]*100], "#16a34a"))
for idx, (lbl, vals, col) in enumerate(bars):
    ax.bar(x + (idx - (len(bars)-1)/2)*w, vals, w, label=lbl, color=col)
    for xi, v in zip(x + (idx - (len(bars)-1)/2)*w, vals):
        ax.text(xi, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8)
ax.set_xticks(x)
ax.set_xticklabels(metrics_plot)
ax.set_ylim(0, 102)
ax.set_ylabel("Điểm (%)")
ax.set_title("So sánh GraphCascade-DINO (4.999 trang Colab) với các mốc nền", fontweight="bold")
ax.legend()
plt.tight_layout()
plt.show()"""
        )
    )

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    nb = build_notebook()
    out = BENCH_DIR / "overall_max_comparison.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
