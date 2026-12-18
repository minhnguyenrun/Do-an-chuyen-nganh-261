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
- **Nhóm Kiến trúc đa tầng độc lập (Colab 4,999 trang)**: `GraphCascade-DINO (Uni)` (`method_uni`) và `Cascade-3.5 (+P2 Refiner)` (`method_slice`) — được tích hợp trực tiếp vào Phần 1–4 cùng 25 mô hình còn lại; xem thêm ablation nội bộ tại Phần 6.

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
    ("method_uni",   "GraphCascade-DINO (Uni)", "Independent",    "#0891b2"),
    ("cascade_3_5",  "Cascade-3.5 (+P2 Refiner)", "Independent",  "#10b981"),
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

def pct(v):
    return np.nan if v is None else float(v) * 100.0

data = {}
active_models = []
for key, label, group, color in MODEL_ORDER:
    d = RESULTS_DIR / key
    jf = d / "test_full_eval.json"
    tf = d / "evaluation_doclaynet_test.txt"
    if jf.exists():
        data[key] = {
            "label": label, "group": group, "color": color,
            "json": json.loads(jf.read_text(encoding="utf-8")),
            "txt": parse_eval_txt(tf) if tf.exists() else None,
        }
        active_models.append((key, label, group, color))

print(f"Loaded {len(active_models)}/{len(MODEL_ORDER)} evaluated models from {RESULTS_DIR}:")
for k, lbl, grp, _ in active_models:
    j = data[k]["json"]
    note = "" if data[k]["txt"] is not None else " [no txt: AR/Loose/Multi-IoU/Jitter omitted]"
    print(f"  - {lbl:26s} [{grp:12s}] | mAP={j['mAP']*100:5.2f}% | AP95={j['AP95']*100:5.2f}% | StrictF1={j['strict_micro_f1']*100:5.2f}% | Merge={j['merge_gt_rate']*100:4.2f}%{note}")"""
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
    et = data[k]["txt"]
    ce = et["coco_exported"] if et is not None else None
    rows_coco.append({
        "Model": lbl, "Nhóm": grp,
        "mAP (%)": pct(j.get("mAP")), "AP50 (%)": pct(j.get("AP50")), "AP75 (%)": pct(j.get("AP75")), "AP95 (%)": pct(j.get("AP95")),
        "AP_S (%)": pct(j.get("AP_small")), "AP_M (%)": pct(j.get("AP_medium")), "AP_L (%)": pct(j.get("AP_large")),
        "AR@1 (%)": pct(ce["ar1"]) if ce else np.nan,
        "AR@10 (%)": pct(ce["ar10"]) if ce else np.nan,
        "AR@100 (%)": pct(ce["ar100"]) if ce else np.nan,
        "AR_S (%)": pct(ce["ar_small"]) if ce else np.nan,
        "AR_M (%)": pct(ce["ar_medium"]) if ce else np.nan,
        "AR_L (%)": pct(ce["ar_large"]) if ce else np.nan,
    })
df_coco = pd.DataFrame(rows_coco).sort_values("mAP (%)", ascending=False)
num_cols = [c for c in df_coco.columns if "(%)" in c]
display(Markdown("### Bảng 1.1 — Xếp hạng toàn bộ mô hình theo Full COCO mAP@[.5:.95] (Max Setting)"))
display(df_coco.style.format({c: "{:.2f}" for c in num_cols}, na_rep="—").highlight_max(subset=num_cols, color="#dcfce7").hide(axis="index"))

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
    s_mi = et["strict"]["micro"] if et is not None else None
    l_ma = et["loose"]["macro"] if et is not None else None
    rows_sl.append({
        "Model": lbl,
        "Pred/GT": et["pred_gt_ratio"] if et is not None else np.nan,
        "Strict P (%)": pct(j.get("strict_micro_precision")),
        "Strict R (%)": pct(j.get("strict_micro_recall")),
        "Strict Micro F1 (%)": pct(j.get("strict_micro_f1")),
        "Strict Macro F1 (%)": pct(j.get("strict_macro_f1")),
        "Mean IoU (%)": pct(s_mi["mean_iou"]) if s_mi else np.nan,
        "Loose Micro F1 (%)": pct(j.get("loose_micro_f1")),
        "Loose Macro F1 (%)": pct(l_ma["f1"]) if l_ma else np.nan,
        "Cls-Acc (%)": pct(j.get("cls_accuracy")),
    })
df_sl = pd.DataFrame(rows_sl).sort_values("Strict Micro F1 (%)", ascending=False)
pct_cols = [c for c in df_sl.columns if "(%)" in c]
display(Markdown("### Bảng 2.1 — Tổng hợp Strict vs Loose Precision/Recall/F1 & Classification Accuracy"))
display(df_sl.style.format({**{c: "{:.2f}" for c in pct_cols}, "Pred/GT": "{:.3f}"}, na_rep="—")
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
    if et is not None:
        ea = et["error_analysis_95"]
        mi50, mi75, mi95 = et["multi_iou"][0], et["multi_iou"][1], et["multi_iou"][2]
    else:
        ea, mi50, mi75, mi95 = None, None, None, None
    rows_err.append({
        "Model": data[k]["label"],
        "Merge @0.50 (%) ↓": pct(j.get("merge_gt_rate")),
        "Split @0.50 (%) ↓": pct(j.get("split_gt_rate")),
        "Missed @0.50 (%) ↓": pct(j.get("missed_rate")),
        "BG @0.50 (%) ↓": pct(j.get("bg_rate")),
        "Perfect @0.50 (%)": pct(j.get("perfect_page_rate")),
        "E2E-F1 @0.50 (%)": pct(mi50["e2e_f1"]) if mi50 else np.nan,
        "E2E-F1 @0.75 (%)": pct(mi75["e2e_f1"]) if mi75 else np.nan,
        "E2E-F1 @0.95 (%)": pct(mi95["e2e_f1"]) if mi95 else np.nan,
        "Perfect @0.95 (%)": pct(ea["perfect_page_rate"]) if ea else np.nan,
        "TB GT lỗi/tr @0.95 ↓": ea["mean_gt_errors_per_page"] if ea else np.nan,
    })
df_err = pd.DataFrame(rows_err)
low_c = [c for c in df_err.columns if "↓" in c]
high_c = [c for c in df_err.columns if c != "Model" and "↓" not in c]
display(Markdown("### Bảng 4.1 — Phân tích lỗi cấu trúc & độ bền đa ngưỡng IoU (0.50 → 0.75 → 0.95)"))
display(df_err.style.format({c: "{:.2f}" for c in df_err.columns if c != "Model"}, na_rep="—")
        .highlight_min(subset=low_c, color="#dcfce7")
        .highlight_max(subset=high_c, color="#dcfce7").hide(axis="index"))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8))
y = np.arange(len(df_err))
ax1.barh(y - 0.18, df_err["Merge @0.50 (%) ↓"], 0.34, label="Merge GT (%)", color="#ef4444")
missed_mask = np.isfinite(df_err["Missed @0.50 (%) ↓"].values)
ax1.barh(y[missed_mask] + 0.18, df_err["Missed @0.50 (%) ↓"].values[missed_mask], 0.34, label="Missed GT (%)", color="#64748b")
ax1.set_yticks(y)
ax1.set_yticklabels(df_err["Model"])
ax1.invert_yaxis()
ax1.set_xlabel("Tỷ lệ lỗi (%) — càng thấp càng tốt")
ax1.set_title("So sánh lỗi Gộp (Merge) & Bỏ sót (Missed) tại IoU ≥ 0.50", fontweight="bold")
ax1.legend()

missing_txt_labels = []
for k in ordered_keys:
    et = data[k]["txt"]
    if et is None:
        missing_txt_labels.append(data[k]["label"])
        continue
    mi = et["multi_iou"]
    ax2.plot([0.50, 0.75, 0.95], [r["e2e_f1"]*100 for r in mi], marker="o", lw=1.9,
             color=data[k]["color"], label=data[k]["label"])
ax2.set_xticks([0.50, 0.75, 0.95])
ax2.set_xlabel("Ngưỡng IoU")
ax2.set_ylabel("End-to-End F1 (%)")
ax2.set_title("Độ bền E2E-F1 khi tăng ngưỡng IoU (0.50 → 0.95)", fontweight="bold")
ax2.legend(fontsize=7.3, ncol=2, loc="lower left")
plt.tight_layout()
plt.show()
if missing_txt_labels:
    display(Markdown(f"> *Ghi chú Phần 4:* {', '.join(missing_txt_labels)} chưa có tệp `evaluation_doclaynet_test.txt` nên bỏ qua trong đường cong `E2E-F1` và cột `Missed`."))"""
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
            """lr_keys = [k for k in ordered_keys if data[k]["txt"] is not None]
rows_lr = []
for k in lr_keys:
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
missing_lr = [data[k]["label"] for k in ordered_keys if data[k]["txt"] is None]
if missing_lr:
    display(Markdown(
        f"> *Ghi chú Phần 5:* {', '.join(missing_lr)} chưa có tệp `evaluation_doclaynet_test.txt` trên máy (đang lưu trên Google Drive: `DoAnChuyenNganh261_Cascade3` / `DoAnChuyenNganh261_Cascade35/overall_max_eval_results`). "
        "Chép thêm tệp `evaluation_doclaynet_test.txt` (và `test_full_eval.json` đầy đủ nếu có) vào `benchmarks/overall_max_eval/results/<model>/` rồi chạy lại để tự động điền Phần 5 và các cột `AR` / `Loose` / `Multi-IoU`."
    ))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.5), sharey=True)
y = np.arange(len(df_lr))
colors_sorted = [data[k]["color"] for k in lr_keys]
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

    # Section 6: Internal ablations of method_uni and Cascade-3.5 (Colab 4,999 pages)
    cells.append(
        md_cell(
            """## Phần 6 — Ablation nội bộ của `method_uni` & `Cascade-3.5` (Colab, 4.999 trang DocLayNet TEST)

`GraphCascade-DINO (Uni)` và `Cascade-3.5 (+P2 Refiner)` đã được gộp trực tiếp vào Phần 1–4 ở trên. Hai bảng dưới đây bổ sung đối chiếu nội bộ giữa các tầng/mốc của từng nhánh trên toàn bộ 4.999 trang DocLayNet TEST (Google Colab NVIDIA L4)."""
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
display(Markdown("### Bảng 6.1 — Ablation nội bộ 3 mốc của `method_uni` trên 4.999 trang DocLayNet TEST"))
display(
    df_uni.style.format({c: "{:.3f}" if "s/trang" in c else "{:.2f}" for c in df_uni.columns if c != "Mốc / Cấu hình"})
    .highlight_max(subset=uni_hi, color="#dcfce7")
    .highlight_min(subset=uni_lo, color="#dcfce7")
    .hide(axis="index")
)

c35_summary = [
    {
        "Mốc / Tầng": "Mốc A: DocLayout-YOLO (Đóng băng)",
        "mAP (%)": 74.56, "AP50 (%)": 88.41, "AP75 (%)": 79.28, "AP95 (%)": 39.32, "AP_S (%)": 61.02,
        "Strict F1 (%)": 79.14, "Macro F1 (%)": 74.99, "Merge (%) ↓": 1.83, "Split (%) ↓": 0.50,
        "Cls-Acc (%)": 95.29, "Perfect (%)": 14.02, "s/trang ↓": np.nan,
    },
    {
        "Mốc / Tầng": "Tầng 0: SWBS + Selective FP16 + Calib",
        "mAP (%)": 86.91, "AP50 (%)": 92.54, "AP75 (%)": 90.53, "AP95 (%)": 58.82, "AP_S (%)": 71.55,
        "Strict F1 (%)": 90.17, "Macro F1 (%)": 88.45, "Merge (%) ↓": 4.43, "Split (%) ↓": 0.33,
        "Cls-Acc (%)": 96.48, "Perfect (%)": 46.67, "s/trang ↓": 0.312,
    },
    {
        "Mốc / Tầng": "Tầng 1: Cascade-3.5 Core (Align+MPDIoU)",
        "mAP (%)": 86.98, "AP50 (%)": 92.83, "AP75 (%)": 90.82, "AP95 (%)": 57.90, "AP_S (%)": 71.41,
        "Strict F1 (%)": 90.17, "Macro F1 (%)": 88.45, "Merge (%) ↓": 4.43, "Split (%) ↓": 0.33,
        "Cls-Acc (%)": 96.48, "Perfect (%)": 46.67, "s/trang ↓": 0.312,
    },
    {
        "Mốc / Tầng": "Tầng 2: Cascade-3.5 + P2 Refiner",
        "mAP (%)": 87.10, "AP50 (%)": 92.83, "AP75 (%)": 90.84, "AP95 (%)": 58.78, "AP_S (%)": 72.09,
        "Strict F1 (%)": 90.17, "Macro F1 (%)": 88.45, "Merge (%) ↓": 4.43, "Split (%) ↓": 0.33,
        "Cls-Acc (%)": 96.48, "Perfect (%)": 46.67, "s/trang ↓": 0.312,
    },
]
df_c35 = pd.DataFrame(c35_summary)
c35_hi = [c for c in df_c35.columns if c != "Mốc / Tầng" and "↓" not in c]
c35_lo = [c for c in df_c35.columns if "↓" in c]
display(Markdown("### Bảng 6.2 — Ablation 4 mốc của `Cascade-3.5` (`method_slice`) trên 4.999 trang DocLayNet TEST"))
display(
    df_c35.style.format({c: "{:.3f}" if "s/trang" in c else "{:.2f}" for c in df_c35.columns if c != "Mốc / Tầng"}, na_rep="—")
    .highlight_max(subset=c35_hi, color="#dcfce7")
    .highlight_min(subset=c35_lo, color="#dcfce7")
    .hide(axis="index")
)"""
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
