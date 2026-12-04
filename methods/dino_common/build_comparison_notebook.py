"""Build comprehensive comparison notebook `notebooks/methods_15_19_comparison.ipynb`.

Compares DINO+M2Doc (Baseline) and Methods 15-19 across ALL evaluation criteria
defined in `src/common/metrics.py` and `scripts/evaluate_predictions.py` on the
full DocLayNet TEST split (4,999 pages, 66,531 GT boxes).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]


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


def build_comparison_notebook() -> dict[str, Any]:
    cells: list[dict[str, Any]] = []

    cells.append(
        md_cell(
            """# So Sánh Toàn Diện: DINO+M2Doc (Baseline) & Methods 15 – 19 trên DocLayNet TEST (4,999 trang)

Notebook tổng hợp và đối chiếu **toàn bộ các tiêu chí đánh giá** có trong `src/common/metrics.py` và `scripts/evaluate_predictions.py` cho 6 mô hình đơn trang (Single-Page DINO, **không dùng Book-Context**):

1. **DINO+M2Doc (Baseline)** — Pretrained `dino_m2doc_r50.pth`
2. **Method 15 — Relation-DINO** — Progressive 2D Geometric Relation Self-Attention (8D bias, zero-init)
3. **Method 16 — Align-DINO** — IoU-Aware VFL + Hybrid One-to-Many ($k=4$) + Merge/Split Suppression (+ NMS 0.5)
4. **Method 17 — TypoOCR-DINO** — 8-ch Typography Grid Sidecar + OCR-Cluster Queries + Cell-Snapped Boundary (`--cell-snap`)
5. **Method 18 — HiRes5S-DINO** — 5-Scale P2 Stride-4 Decoder Cross-Attention (`resnet50_p2dec`)
6. **Method 19 — StructRel-DINO** — Multi-Task Intra-Page Structural Relation Head + 2D Geo Bias

### Danh mục tiêu chí đánh giá (100% khớp `src/common/metrics.py` & `scripts/evaluate_predictions.py`)
- **Nhóm 1 — COCO mAP & Average Recall (`coco_map`)**: `mAP@[.5:.95]`, `AP50`, `AP75`, `AP95`, `AP_small/medium/large` (cả full `score ≥ 0.001` và exported `score ≥ 0.30`), `AR@1/10/100`, `AR_small/medium/large`, và Per-class `AP`/`AP50`.
- **Nhóm 2 — Strict & Loose Evaluation (`evaluate`, IoU ≥ 0.50)**: Micro & Macro Precision, Recall, F1, TP/FP/FN, Mean IoU, Pred/GT ratio, và Per-class Strict/Loose F1.
- **Nhóm 3 — Phân tích lỗi 2 giai đoạn & Đa ngưỡng IoU (`error_analysis`, `error_analysis_multi_iou`)**: Detection P/R/F1, Classification Accuracy, End-to-End P/R/F1 tại `IoU ≥ 0.50 / 0.75 / 0.95`; Split / Merge (cùng lớp vs khác lớp) / Complex / Missed / Background / Duplicate; Bảng A (8 số phận GT), Bảng B (9 nguồn gốc Pred), Perfect-page rate & số lỗi TB/trang.
- **Nhóm 4 — Thang đo tham chiếu độ khít biên (`jitter_ceiling`, `equivalent_jitter_px` ở IoU ≥ 0.95)**: Dung sai (px), Lệch biên median & P90 (px), tỷ lệ `≤1px`, `≤2px`, tỷ lệ `Đạt ≥0.95`, Trần nhiễu `±1/±2/±3/±5 px`, và `Equivalent jitter (px)`.
- **Nhóm 5 — Động học huấn luyện, Ablation (NMS / Cell-Snap) & Runtime (`page_time_stats`)**: Training loss curves, Valid subset selection, Mean/Median/P95 s/page, FPS."""
        )
    )

    cells.append(
        code_cell(
            """from pathlib import Path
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

from methods.dino_common.report_parser import (
    ALL_METHODS, METHODS_15_19, DOCLAYNET_CLASSES, METHOD_META, load_all_reports
)

plt.rcParams.update({
    "figure.dpi": 125,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "font.size": 10,
})

reports = load_all_reports(ROOT, ALL_METHODS)
NAMES = [METHOD_META[m]["short"] for m in ALL_METHODS]
COLORS = [METHOD_META[m]["color"] for m in ALL_METHODS]

# Bảng tổng quan kiến trúc & cấu hình suy luận
meta_rows = []
for m in ALL_METHODS:
    st = reports[m]["train_state"]
    meta_rows.append({
        "Method": METHOD_META[m]["short"],
        "Kiến trúc / Cải tiến cốt lõi": METHOD_META[m]["arch"],
        "Checkpoint": st.get("best", {}).get("tag", "pretrained"),
        "Train (phút)": st.get("train_minutes", 0.0),
        "Tùy chọn suy luận": METHOD_META[m]["infer_note"],
    })
display(pd.DataFrame(meta_rows).style.format({"Train (phút)": "{:.1f}"}).hide(axis="index"))"""
        )
    )

    # Section 1: COCO mAP & AR
    cells.append(
        md_cell(
            """## Phần 1 — Đánh giá COCO-style mAP & Average Recall (`coco_map`)

> **Lưu ý phân biệt hai chế độ tính COCO mAP trong dự án**:
> - **Full COCO mAP (`score ≥ 0.001`)**: Tính trong `full_train.py` trên toàn bộ dự đoán thô (tối đa 100 box/trang) — phản ánh chuẩn xác nhất ranking của mô hình theo đúng chuẩn COCO.
> - **Exported COCO mAP & AR (`score ≥ 0.30`)**: Tính trong `scripts/evaluate_predictions.py` từ các file JSON dự đoán đã lọc ngưỡng `score ≥ 0.30`."""
        )
    )

    cells.append(
        code_cell(
            """# Bảng 1.1: Full COCO mAP (score >= 0.001)
coco_full_specs = [
    ("mAP", "mAP@[.5:.95] (%)"),
    ("AP50", "AP50 (%)"),
    ("AP75", "AP75 (%)"),
    ("AP95", "AP95 (%)"),
    ("AP_small", "AP small (%)"),
    ("AP_medium", "AP medium (%)"),
    ("AP_large", "AP large (%)"),
]
df_coco_full = pd.DataFrame({
    METHOD_META[m]["short"]: [reports[m]["test_json"][k] * 100 for k, _ in coco_full_specs]
    for m in ALL_METHODS
}, index=[lbl for _, lbl in coco_full_specs])

display(Markdown("### Bảng 1.1 — COCO mAP đầy đủ (`score ≥ 0.001`, maxDets=100) — Highlight giá trị cao nhất"))
display(df_coco_full.style.format("{:.2f}").highlight_max(axis=1, color="#dcfce7"))

# Bảng 1.2: Exported COCO mAP & AR (score >= 0.30)
coco_exp_specs = [
    ("map", "mAP@[.5:.95] export (%)"),
    ("map50", "AP50 export (%)"),
    ("map75", "AP75 export (%)"),
    ("map_small", "AP small export (%)"),
    ("map_medium", "AP medium export (%)"),
    ("map_large", "AP large export (%)"),
    ("ar1", "AR@1 (%)"),
    ("ar10", "AR@10 (%)"),
    ("ar100", "AR@100 (%)"),
    ("ar_small", "AR small (%)"),
    ("ar_medium", "AR medium (%)"),
    ("ar_large", "AR large (%)"),
]
df_coco_exp = pd.DataFrame({
    METHOD_META[m]["short"]: [reports[m]["eval_txt"]["coco_exported"][k] * 100 for k, _ in coco_exp_specs]
    for m in ALL_METHODS
}, index=[lbl for _, lbl in coco_exp_specs])

display(Markdown("### Bảng 1.2 — COCO mAP & Average Recall trên file dự đoán xuất (`score ≥ 0.30`)"))
display(df_coco_exp.style.format("{:.2f}").highlight_max(axis=1, color="#dcfce7"))

# Biểu đồ 1: Grouped bar COCO mAP & Scale AP
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.0))
keys1 = ["mAP@[.5:.95] (%)", "AP50 (%)", "AP75 (%)", "AP95 (%)"]
x1 = np.arange(len(keys1))
w = 0.13
for i, m in enumerate(ALL_METHODS):
    vals = df_coco_full.loc[keys1, METHOD_META[m]["short"]].values
    bars = ax1.bar(x1 + (i - 2.5) * w, vals, w, label=METHOD_META[m]["short"], color=COLORS[i])
    for b in bars:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width()/2, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=6.8, rotation=90)
ax1.set_xticks(x1)
ax1.set_xticklabels(["mAP@[.5:.95]", "AP50", "AP75", "AP95"])
ax1.set_ylabel("Điểm (%)")
ax1.set_ylim(25, 108)
ax1.set_title("So sánh COCO mAP theo ngưỡng IoU (score ≥ 0.001)", fontweight="bold")
ax1.legend(ncol=3, fontsize=8, loc="lower left")

keys2 = ["AP small (%)", "AP medium (%)", "AP large (%)"]
x2 = np.arange(len(keys2))
for i, m in enumerate(ALL_METHODS):
    vals = df_coco_full.loc[keys2, METHOD_META[m]["short"]].values
    bars = ax2.bar(x2 + (i - 2.5) * w, vals, w, label=METHOD_META[m]["short"], color=COLORS[i])
    for b in bars:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width()/2, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=7, rotation=90)
ax2.set_xticks(x2)
ax2.set_xticklabels(["AP Small", "AP Medium", "AP Large"])
ax2.set_ylabel("Điểm (%)")
ax2.set_ylim(55, 100)
ax2.set_title("So sánh COCO AP theo kích thước đối tượng (S / M / L)", fontweight="bold")
ax2.legend(ncol=3, fontsize=8, loc="lower right")

plt.tight_layout()
plt.show()"""
        )
    )

    # Section 2: Strict vs Loose
    cells.append(
        md_cell(
            """## Phần 2 — Đánh giá Strict vs Loose (Localization-only) tại IoU ≥ 0.50 (`evaluate`)"""
        )
    )

    cells.append(
        code_cell(
            """sl_rows = {}
for m in ALL_METHODS:
    et = reports[m]["eval_txt"]
    tj = reports[m]["test_json"]
    s_mi, s_ma = et["strict"]["micro"], et["strict"]["macro"]
    l_mi, l_ma = et["loose"]["micro"], et["loose"]["macro"]
    sl_rows[METHOD_META[m]["short"]] = {
        "GT boxes": et["n_gt"],
        "Pred boxes": et["n_pred"],
        "Pred/GT ratio": et["pred_gt_ratio"],
        "Strict TP": s_mi["tp"],
        "Strict FP ↓": s_mi["fp"],
        "Strict FN ↓": s_mi["fn"],
        "Strict Micro P (%)": tj["strict_micro_precision"] * 100,
        "Strict Micro R (%)": tj["strict_micro_recall"] * 100,
        "Strict Micro F1 (%)": tj["strict_micro_f1"] * 100,
        "Strict Macro P (%)": s_ma["precision"] * 100,
        "Strict Macro R (%)": s_ma["recall"] * 100,
        "Strict Macro F1 (%)": tj["strict_macro_f1"] * 100,
        "Mean IoU matched (%)": s_mi["mean_iou"] * 100,
        "Loose Micro P (%)": l_mi["precision"] * 100,
        "Loose Micro R (%)": l_mi["recall"] * 100,
        "Loose Micro F1 (%)": tj["loose_micro_f1"] * 100,
        "Loose Macro F1 (%)": l_ma["f1"] * 100,
    }

df_sl = pd.DataFrame(sl_rows)
display(Markdown("### Bảng 2.1 — Tổng hợp chỉ số Strict & Loose tại IoU ≥ 0.50"))
higher_rows = [r for r in df_sl.index if not any(x in r for x in ("↓", "GT boxes", "Pred boxes", "Pred/GT"))]
lower_rows = [r for r in df_sl.index if "↓" in r]
fmt_dict = {r: "{:,.0f}" for r in ["GT boxes", "Pred boxes", "Strict TP", "Strict FP ↓", "Strict FN ↓"]}
styler = df_sl.style.format("{:.2f}")
for r in ["GT boxes", "Pred boxes", "Strict TP", "Strict FP ↓", "Strict FN ↓"]:
    styler = styler.format("{:,.0f}", subset=pd.IndexSlice[r, :])
styler = styler.format("{:.3f}", subset=pd.IndexSlice["Pred/GT ratio", :])
styler = styler.highlight_max(subset=pd.IndexSlice[higher_rows, :], axis=1, color="#dcfce7")
styler = styler.highlight_min(subset=pd.IndexSlice[lower_rows, :], axis=1, color="#dcfce7")
display(styler)

# Biểu đồ 2: Strict Micro/Macro F1, Loose Micro F1 & Precision-Recall scatter
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 4.8))
metrics_sl = ["Strict Micro F1 (%)", "Strict Macro F1 (%)", "Loose Micro F1 (%)", "Loose Macro F1 (%)"]
x = np.arange(len(metrics_sl))
w = 0.13
for i, m in enumerate(ALL_METHODS):
    vals = df_sl.loc[metrics_sl, METHOD_META[m]["short"]].values
    ax1.bar(x + (i - 2.5) * w, vals, w, label=METHOD_META[m]["short"], color=COLORS[i])
ax1.set_xticks(x)
ax1.set_xticklabels(["Strict Micro F1", "Strict Macro F1", "Loose Micro F1", "Loose Macro F1"])
ax1.set_ylim(85, 93.5)
ax1.set_ylabel("F1-Score (%)")
ax1.set_title("So sánh Strict vs Loose F1 (IoU ≥ 0.50)", fontweight="bold")
ax1.legend(ncol=3, fontsize=8, loc="lower right")

for i, m in enumerate(ALL_METHODS):
    p = df_sl.loc["Strict Micro P (%)", METHOD_META[m]["short"]]
    r = df_sl.loc["Strict Micro R (%)", METHOD_META[m]["short"]]
    ax2.scatter(r, p, s=140, color=COLORS[i], edgecolor="black", lw=0.8, zorder=5, label=METHOD_META[m]["short"])
    offset_y = 0.25 if m not in ("method15", "method19") else (-0.42 if m == "method15" else 0.35)
    offset_x = -0.35 if m == "method16" else 0.06
    ax2.annotate(METHOD_META[m]["short"], (r, p), xytext=(r + offset_x, p + offset_y), fontsize=8.5, fontweight="bold")
ax2.set_xlabel("Strict Micro Recall (%)")
ax2.set_ylabel("Strict Micro Precision (%)")
ax2.set_xlim(91.5, 94.0)
ax2.set_ylim(83.8, 89.0)
ax2.set_title("Đánh đổi Precision – Recall (Strict, IoU ≥ 0.50)", fontweight="bold")
ax2.legend(fontsize=8, loc="lower left")

plt.tight_layout()
plt.show()"""
        )
    )

    # Section 3: Per-class AP & F1
    cells.append(
        md_cell(
            """## Phần 3 — Phân tích theo 11 lớp DocLayNet (Per-Class AP & Strict F1)"""
        )
    )

    cells.append(
        code_cell(
            """df_pc_ap = pd.DataFrame({
    METHOD_META[m]["short"]: [reports[m]["test_json"]["per_category"][c]["ap"] * 100 for c in DOCLAYNET_CLASSES]
    for m in ALL_METHODS
}, index=DOCLAYNET_CLASSES)

df_pc_f1 = pd.DataFrame({
    METHOD_META[m]["short"]: [reports[m]["test_json"]["per_class_f1"][c] * 100 for c in DOCLAYNET_CLASSES]
    for m in ALL_METHODS
}, index=DOCLAYNET_CLASSES)

display(Markdown("### Bảng 3.1 — Per-class COCO AP@[.5:.95] (%) (`score ≥ 0.001`)"))
display(df_pc_ap.style.format("{:.2f}").highlight_max(axis=1, color="#dcfce7"))

display(Markdown("### Bảng 3.2 — Per-class Strict F1 (%) (`IoU ≥ 0.50`)"))
display(df_pc_f1.style.format("{:.2f}").highlight_max(axis=1, color="#dcfce7"))

# Dual Heatmaps: ΔAP vs Baseline & ΔF1 vs Baseline
base_col = METHOD_META["dino_m2doc"]["short"]
dap = df_pc_ap.iloc[:, 1:].sub(df_pc_ap[base_col], axis=0)
df1 = df_pc_f1.iloc[:, 1:].sub(df_pc_f1[base_col], axis=0)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.6), sharey=True)

im1 = ax1.imshow(dap.values, cmap="RdYlGn", vmin=-5, vmax=15, aspect="auto")
ax1.set_xticks(range(len(dap.columns)))
ax1.set_xticklabels(dap.columns, rotation=20, ha="right")
ax1.set_yticks(range(len(DOCLAYNET_CLASSES)))
ax1.set_yticklabels(DOCLAYNET_CLASSES)
for i in range(dap.shape[0]):
    for j in range(dap.shape[1]):
        v = dap.values[i, j]
        ax1.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=8.5,
                 color="white" if abs(v) > 10 else "#0f172a", fontweight="bold" if abs(v) >= 2 else "normal")
ax1.set_title("Δ Per-class AP so với DINO+M2Doc Baseline (pp)", fontweight="bold")
plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

im2 = ax2.imshow(df1.values, cmap="RdYlGn", vmin=-3.5, vmax=3.5, aspect="auto")
ax2.set_xticks(range(len(df1.columns)))
ax2.set_xticklabels(df1.columns, rotation=20, ha="right")
for i in range(df1.shape[0]):
    for j in range(df1.shape[1]):
        v = df1.values[i, j]
        ax2.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=8.5,
                 color="white" if abs(v) > 2.4 else "#0f172a", fontweight="bold" if abs(v) >= 1 else "normal")
ax2.set_title("Δ Per-class Strict F1 so với DINO+M2Doc Baseline (pp)", fontweight="bold")
plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

plt.tight_layout()
plt.show()"""
        )
    )

    # Section 4: 2-stage error analysis & Multi-IoU
    cells.append(
        md_cell(
            """## Phần 4 — Phân tích lỗi 2 giai đoạn & Đa ngưỡng IoU (`error_analysis` & `error_analysis_multi_iou`)"""
        )
    )

    cells.append(
        code_cell(
            """# Bảng 4.1: Tỷ lệ lỗi chính tại IoU >= 0.50 (từ test_full_eval.json) & chi tiết tại IoU >= 0.95 (từ evaluation_doclaynet_test.txt)
err_rows = {}
for m in ALL_METHODS:
    tj = reports[m]["test_json"]
    ea = reports[m]["eval_txt"]["error_analysis_95"]
    mi50 = reports[m]["eval_txt"]["multi_iou"][0]
    mi75 = reports[m]["eval_txt"]["multi_iou"][1]
    mi95 = reports[m]["eval_txt"]["multi_iou"][2]
    err_rows[METHOD_META[m]["short"]] = {
        "Cls-Acc @0.50 (%)": tj["cls_accuracy"] * 100,
        "Merge GT rate @0.50 (%) ↓": tj["merge_gt_rate"] * 100,
        "Merge box rate @0.50 (%) ↓": tj["merge_box_rate"] * 100,
        "Split GT rate @0.50 (%) ↓": tj["split_gt_rate"] * 100,
        "Split frag rate @0.50 (%) ↓": tj["split_frag_rate"] * 100,
        "Missed GT rate @0.50 (%) ↓": tj["missed_rate"] * 100,
        "Background pred @0.50 (%) ↓": tj["bg_rate"] * 100,
        "Perfect-page @0.50 (%)": tj["perfect_page_rate"] * 100,
        "E2E-F1 @0.50 (%)": mi50["e2e_f1"] * 100,
        "E2E-F1 @0.75 (%)": mi75["e2e_f1"] * 100,
        "E2E-F1 @0.95 (%)": mi95["e2e_f1"] * 100,
        "Det-F1 @0.95 (%)": ea["det_f1"] * 100,
        "Cls-Acc @0.95 (%)": ea["cls_accuracy"] * 100,
        "Merge rate @0.95 (%) ↓": ea["merge"]["rate"] * 100,
        "Merge cùng lớp @0.95 ↓": ea["merge"]["same_class"],
        "Merge khác lớp @0.95 ↓": ea["merge"]["cross_class"],
        "Split rate @0.95 (%) ↓": ea["split"]["rate"] * 100,
        "Complex GT @0.95 ↓": ea["complex"]["gt"],
        "Perfect-page @0.95 (%)": ea["perfect_page_rate"] * 100,
        "TB GT lỗi/trang @0.95 ↓": ea["mean_gt_errors_per_page"],
        "TB Pred lỗi/trang @0.95 ↓": ea["mean_pred_errors_per_page"],
    }

df_err = pd.DataFrame(err_rows)
lower_e = [r for r in df_err.index if "↓" in r]
higher_e = [r for r in df_err.index if "↓" not in r]
st_e = df_err.style.format("{:.2f}")
for r in ["Merge cùng lớp @0.95 ↓", "Merge khác lớp @0.95 ↓", "Complex GT @0.95 ↓"]:
    st_e = st_e.format("{:,.0f}", subset=pd.IndexSlice[r, :])
st_e = st_e.highlight_max(subset=pd.IndexSlice[higher_e, :], axis=1, color="#dcfce7")
st_e = st_e.highlight_min(subset=pd.IndexSlice[lower_e, :], axis=1, color="#dcfce7")
display(Markdown("### Bảng 4.1 — Tổng hợp phân tích lỗi 2 giai đoạn tại IoU ≥ 0.50, 0.75 và 0.95"))
display(st_e)

# Bảng 4.2: Số phận GT tổng hợp (Bảng A — 8 fates) & Nguồn gốc Pred (Bảng B — 9 fates) tại IoU >= 0.95
ta_tot = {}
tb_tot = {}
for m in ALL_METHODS:
    ea = reports[m]["eval_txt"]["error_analysis_95"]
    a_row = next(r for r in ea["table_a"] if r["class"] == "TỔNG")
    b_row = next(r for r in ea["table_b"] if r["class"] == "TỔNG")
    ta_tot[METHOD_META[m]["short"]] = {
        "Đúng": a_row["correct"], "SaiNhãn": a_row["cls_wrong"], "Lệch": a_row["loc"],
        "Lệch+Sai": a_row["both"], "BịTách": a_row["split"], "BịGộp": a_row["merged"],
        "PhứcTạp": a_row["complex"], "BỏSót": a_row["missed"],
    }
    tb_tot[METHOD_META[m]["short"]] = {
        "Đúng": b_row["correct"], "SaiNhãn": b_row["cls_wrong"], "Lệch": b_row["loc"],
        "Lệch+Sai": b_row["both"], "Trùng (Dup)": b_row["duplicate"], "MảnhTách": b_row["split_fragment"],
        "BoxGộp": b_row["merge_box"], "PhứcTạp": b_row["complex"], "Thừa (BG)": b_row["background"],
    }

display(Markdown("### Bảng 4.2 — Tổng hợp Số phận GT (Bảng A, tổng = 66,531 GT) tại IoU ≥ 0.95"))
display(pd.DataFrame(ta_tot).style.format("{:,}"))

display(Markdown("### Bảng 4.3 — Tổng hợp Nguồn gốc Pred (Bảng B) tại IoU ≥ 0.95"))
display(pd.DataFrame(tb_tot).style.format("{:,}"))"""
        )
    )

    cells.append(
        code_cell(
            """# Biểu đồ 4: Đường cong đa ngưỡng IoU + Biểu đồ tỷ lệ lỗi + Stacked GT Fates
fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

# (1) E2E-F1 across IoU thresholds
ious = [0.50, 0.75, 0.95]
for i, m in enumerate(ALL_METHODS):
    mi = reports[m]["eval_txt"]["multi_iou"]
    e2e = [r["e2e_f1"] * 100 for r in mi]
    axes[0].plot(ious, e2e, marker="o", lw=2.3, color=COLORS[i], label=METHOD_META[m]["short"])
axes[0].set_xticks(ious)
axes[0].set_xlabel("Ngưỡng IoU")
axes[0].set_ylabel("End-to-End F1 (%)")
axes[0].set_ylim(45, 95)
axes[0].set_title("Độ bền E2E-F1 theo ngưỡng IoU", fontweight="bold")
axes[0].legend(fontsize=8, loc="lower left")

# (2) Error rates at IoU 0.50
err_keys = ["Merge GT rate @0.50 (%) ↓", "Split GT rate @0.50 (%) ↓", "Missed GT rate @0.50 (%) ↓", "Background pred @0.50 (%) ↓"]
err_labels = ["Merge GT", "Split GT", "Missed GT", "BG Pred"]
x = np.arange(len(err_keys))
w = 0.13
for i, m in enumerate(ALL_METHODS):
    vals = df_err.loc[err_keys, METHOD_META[m]["short"]].values
    axes[1].bar(x + (i - 2.5) * w, vals, w, label=METHOD_META[m]["short"], color=COLORS[i])
axes[1].set_xticks(x)
axes[1].set_xticklabels(err_labels)
axes[1].set_ylabel("Tỷ lệ (%) — càng thấp càng tốt")
axes[1].set_title("Tỷ lệ các nhóm lỗi cấu trúc (IoU ≥ 0.50)", fontweight="bold")
axes[1].legend(ncol=2, fontsize=7.5, loc="upper right")

# (3) Stacked GT Fates at IoU 0.95
df_ta_tot = pd.DataFrame(ta_tot).T
fate_cols = [
    ("Đúng", "#10b981"), ("Lệch", "#3b82f6"), ("BịGộp", "#ef4444"),
    ("BịTách", "#ec4899"), ("SaiNhãn", "#f59e0b"), ("Lệch+Sai", "#6366f1"),
    ("PhứcTạp", "#8b5cf6"), ("BỏSót", "#64748b"),
]
y = np.arange(len(df_ta_tot))
left = np.zeros(len(df_ta_tot))
total_gt = df_ta_tot.sum(axis=1).values
for col, color in fate_cols:
    pct = df_ta_tot[col].values / total_gt * 100.0
    axes[2].barh(y, pct, left=left, label=col, color=color, height=0.6)
    left += pct
axes[2].set_yticks(y)
axes[2].set_yticklabels(df_ta_tot.index)
axes[2].invert_yaxis()
axes[2].set_xlim(0, 100)
axes[2].set_xlabel("Tỷ lệ trên 66,531 GT (%)")
axes[2].set_title("Phân bố 8 số phận GT tại IoU ≥ 0.95", fontweight="bold")
axes[2].legend(loc="lower center", bbox_to_anchor=(0.5, -0.26), ncol=4, fontsize=7.5)

plt.tight_layout()
plt.show()"""
        )
    )

    # Section 5: Localization Reference Scale (jitter_ceiling & equivalent_jitter_px)
    cells.append(
        md_cell(
            """## Phần 5 — Thang đo tham chiếu độ khít biên (`jitter_ceiling` & `equivalent_jitter_px` ở IoU ≥ 0.95)

Đo sai lệch thực tế theo **pixel** trên các box đã tìm thấy (IoU ≥ 0.50) và quy đổi sang mức nhiễu tương đương (`Equivalent jitter px`) so với trần lý thuyết `±1 / ±2 / ±3 / ±5 px`."""
        )
    )

    cells.append(
        code_cell(
            """lr_summary = {}
lr_pass_by_cls = {}
ceil_1_by_cls = {}
ceil_2_by_cls = {}

for m in ALL_METHODS:
    lr = reports[m]["eval_txt"]["loc_reference"]
    tot = next(r for r in lr if r["class"] == "TỔNG")
    lr_summary[METHOD_META[m]["short"]] = {
        "#Cặp khớp (IoU≥0.5)": tot["pairs"],
        "Lệch biên Med (px) ↓": tot["edge_err_median_px"],
        "Lệch biên P90 (px) ↓": tot["edge_err_p90_px"],
        "Tỷ lệ ≤ 1 px (%)": tot["le_1px_pct"],
        "Tỷ lệ ≤ 2 px (%)": tot["le_2px_pct"],
        "Đạt IoU ≥ 0.95 (%)": tot["pass_95_pct"],
        "Tương đương jitter": tot["equiv_jitter_str"],
    }
    lr_pass_by_cls[METHOD_META[m]["short"]] = {
        r["class"]: r["pass_95_pct"] for r in lr if r["class"] != "TỔNG"
    }
    if m == "dino_m2doc":
        ceil_1_by_cls = {r["class"]: r["ceil_1px_pct"] for r in lr if r["class"] != "TỔNG"}
        ceil_2_by_cls = {r["class"]: r["ceil_2px_pct"] for r in lr if r["class"] != "TỔNG"}

df_lr_sum = pd.DataFrame(lr_summary)
display(Markdown("### Bảng 5.1 — Tổng hợp độ khít biên (pixel) trên toàn bộ 6 mô hình"))
display(df_lr_sum)

df_lr_cls = pd.DataFrame(lr_pass_by_cls).loc[DOCLAYNET_CLASSES]
df_lr_cls["Trần ±1px"] = [ceil_1_by_cls[c] for c in DOCLAYNET_CLASSES]
df_lr_cls["Trần ±2px"] = [ceil_2_by_cls[c] for c in DOCLAYNET_CLASSES]
display(Markdown("### Bảng 5.2 — Tỷ lệ đạt IoU ≥ 0.95 (%) theo lớp đối chiếu với Trần ±1px và ±2px"))
display(df_lr_cls.style.format("{:.1f}").highlight_max(subset=NAMES, axis=1, color="#dcfce7"))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 4.6))
med_err = [df_lr_sum.loc["Lệch biên Med (px) ↓", n] for n in NAMES]
pass_95 = [df_lr_sum.loc["Đạt IoU ≥ 0.95 (%)", n] for n in NAMES]

bars1 = ax1.bar(NAMES, med_err, color=COLORS, width=0.55)
for b in bars1:
    h = b.get_height()
    ax1.text(b.get_x() + b.get_width()/2, h + 0.02, f"{h:.2f} px", ha="center", va="bottom", fontweight="bold", fontsize=9)
ax1.set_ylabel("Median Edge Error (px) — càng nhỏ càng tốt")
ax1.set_ylim(0, max(med_err) * 1.25)
ax1.set_title("Sai lệch biên trung vị (px) trên 4 cạnh box", fontweight="bold")
ax1.tick_params(axis="x", rotation=18)

bars2 = ax2.bar(NAMES, pass_95, color=COLORS, width=0.55)
ax2.axhline(61.8, color="#10b981", ls="--", lw=1.4, label="Trần ±1 px (61.8%)")
ax2.axhline(40.5, color="#f59e0b", ls="--", lw=1.4, label="Trần ±2 px (40.5%)")
for b in bars2:
    h = b.get_height()
    ax2.text(b.get_x() + b.get_width()/2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=9)
ax2.set_ylabel("Tỷ lệ cặp box đạt IoU ≥ 0.95 (%)")
ax2.set_ylim(0, 102)
ax2.set_title("Tỷ lệ đạt độ khít IoU ≥ 0.95 so với Trần nhiễu", fontweight="bold")
ax2.tick_params(axis="x", rotation=18)
ax2.legend(loc="lower right")

plt.tight_layout()
plt.show()"""
        )
    )

    # Section 6: Training curves, Ablation & Runtime
    cells.append(
        md_cell(
            """## Phần 6 — Động học huấn luyện, Ablation (M16 NMS / M17 Cell-Snap) & Runtime"""
        )
    )

    cells.append(
        code_cell(
            """# Bảng 6.1: Runtime & Hiệu suất suy luận (4,999 trang TEST)
rt_rows = []
for m in ALL_METHODS:
    rt = reports[m]["eval_txt"]["runtime"]
    st = reports[m]["train_state"]
    rt_rows.append({
        "Method": METHOD_META[m]["short"],
        "Train (phút)": st.get("train_minutes", 0.0),
        "Mean s/page ↓": rt["mean_s"],
        "Median s/page ↓": rt["median_s"],
        "P95 s/page ↓": rt["p95_s"],
        "FPS (median) ↑": rt["fps_median"],
        "mAP (%)": reports[m]["test_json"]["mAP"] * 100,
        "Strict F1 (%)": reports[m]["test_json"]["strict_micro_f1"] * 100,
    })
df_rt = pd.DataFrame(rt_rows)
display(Markdown("### Bảng 6.1 — Thời gian huấn luyện & Tốc độ suy luận trên DocLayNet TEST (4,999 trang)"))
display(df_rt.style.format({
    "Train (phút)": "{:.1f}", "Mean s/page ↓": "{:.3f}", "Median s/page ↓": "{:.3f}",
    "P95 s/page ↓": "{:.3f}", "FPS (median) ↑": "{:.2f}", "mAP (%)": "{:.2f}", "Strict F1 (%)": "{:.2f}",
}).highlight_min(subset=["Median s/page ↓", "P95 s/page ↓"], color="#dcfce7")
 .highlight_max(subset=["FPS (median) ↑", "mAP (%)", "Strict F1 (%)"], color="#dcfce7")
 .hide(axis="index"))

# Biểu đồ 6: Training Loss curves (M15-19) & Speed-Accuracy trade-off
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 4.6))

for m in METHODS_15_19:
    sdf = reports[m].get("train_steps")
    if sdf is not None and not sdf.empty:
        ax1.plot(sdf["pos"], sdf["loss"], marker="o", ms=3.5, lw=1.8,
                 color=METHOD_META[m]["color"], label=METHOD_META[m]["short"])
ax1.axvline(700, color="#0f172a", ls="--", lw=1.2, label="ep1_q1 (700 trang — Best)")
ax1.set_xlabel("Số trang huấn luyện đã duyệt")
ax1.set_ylabel("Total Training Loss")
ax1.set_title("Đường cong Training Loss (Methods 15 – 19)", fontweight="bold")
ax1.legend(fontsize=8.5)

for i, m in enumerate(ALL_METHODS):
    fps = df_rt.loc[i, "FPS (median) ↑"]
    mp = df_rt.loc[i, "mAP (%)"]
    ax2.scatter(fps, mp, s=160, color=COLORS[i], edgecolor="black", lw=0.8, zorder=5, label=METHOD_META[m]["short"])
    dy = 0.28 if m != "method19" else -0.48
    ax2.annotate(METHOD_META[m]["short"], (fps, mp), xytext=(fps + 0.02, mp + dy), fontsize=8.5, fontweight="bold")
ax2.set_xlabel("Tốc độ suy luận — Median FPS (càng cao càng tốt)")
ax2.set_ylabel("Full COCO mAP@[.5:.95] (%)")
ax2.set_xlim(1.90, 2.68)
ax2.set_ylim(82.5, 92.6)
ax2.set_title("Đánh đổi Tốc độ (Median FPS) vs Độ chính xác (mAP)", fontweight="bold")
ax2.legend(fontsize=8, loc="upper left")

plt.tight_layout()
plt.show()"""
        )
    )

    # Section 7: Summary ranking & recommendations
    cells.append(
        md_cell(
            """## Phần 7 — Tổng kết xếp hạng theo từng tiêu chí & Khuyến nghị lựa chọn

### 7.1 Bảng vinh danh "Dẫn đầu theo từng nhóm tiêu chí" (DocLayNet TEST, 4,999 trang)

| Nhóm tiêu chí | Mô hình dẫn đầu | Giá trị đạt được | So với Baseline `DINO+M2Doc` | Ghi chú |
| :--- | :--- | :---: | :---: | :--- |
| **mAP@[.5:.95] & AP95** | **Method 17 (TypoOCR-DINO)** | **91.41% / 84.19%** | **+8.06 / +50.55 pp** | Nhờ `cell-snap` khớp biên ô chữ PDF (lệch biên med 0.00 px) |
| **mAP & AP95 (không hậu xử lý)** | **Method 18 (HiRes5S-DINO)** | **85.01% / 45.04%** | **+1.67 / +11.41 pp** | Tầng `P2` stride-4 ở decoder cải thiện rõ biên chữ mảnh |
| **Strict Micro F1 & Loose Micro F1** | **Method 18 (HiRes5S-DINO)** | **89.97% / 92.12%** | **+0.14 / +0.10 pp** | Cân bằng Precision (87.85%) & Recall (92.19%) tốt nhất |
| **Strict Macro F1 & Cls-Accuracy** | **Method 19 (StructRel-DINO)** | **88.30% / 96.62%** | **+0.14 / +0.01 pp** | Học đa nhiệm quan hệ cấu trúc giúp phân tách ngữ nghĩa tốt nhất |
| **Chống Gộp / Tách / Bỏ sót & Recall** | **Method 16 (Align-DINO + NMS)** | **Merge 3.21% / Split 0.27% / Missed 0.45%** | **-0.83 / -0.10 / -0.46 pp** | Nhờ `loss_merge_split_suppress` & O2M, nhưng đánh đổi Precision |
| **Tốc độ suy luận (Median FPS)** | **Method 17 / Method 16** | **~2.50 FPS (0.40s/trang)** | **+14% nhanh hơn** | Không tốn chi phí ma trận $900\\times 900$ như M15/M19 |

### 7.2 Khuyến nghị triển khai thực tế
1. **Tài liệu PDF kỹ thuật số (có sẵn lớp text/cell chuẩn xác)**: Chọn **Method 17 (`TypoOCR-DINO` + `--cell-snap`)** — vượt trội tuyệt đối về `mAP` (**91.41%**), `AP95` (**84.19%**), `AP_small` (**77.48%**) và tốc độ nhanh (**0.40 s/trang**).
2. **Tài liệu ảnh scan / không phụ thuộc hậu xử lý PDF cell**: Chọn **Method 18 (`HiRes5S-DINO`, `resnet50_p2dec`)** — dẫn đầu toàn diện nhóm suy luận thô cả về `mAP` (**85.01%**), `AP95` (**45.04%**), `Strict Micro F1` (**89.97%**), `Perfect-page` (**43.09%**) lẫn tốc độ (**0.42 s/trang**).
3. **Bài toán nhạy cảm với lỗi gộp khối (Merge) hoặc cần Recall tối đa**: Cân nhắc **Method 16 (`Align-DINO` + NMS 0.5)** (Merge thấp nhất **3.21%**, Recall **93.38%**, `AP_small` không cell-snap cao nhất **67.78%**).
4. **Hướng kết hợp tiềm năng (Future Work)**: Kết hợp kiến trúc **`P2` decoder (M18)** + **2D Geo Bias / StructRel (M15/M19)** + **`loss_merge_split_suppress` (M16)** + **`cell-snap` tùy chọn (M17)** và huấn luyện dài hơn trên toàn bộ tập train 69,375 trang."""
        )
    )

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12.0",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    nb = build_comparison_notebook()
    out_path = ROOT_DIR / "notebooks" / "methods_15_19_comparison.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
