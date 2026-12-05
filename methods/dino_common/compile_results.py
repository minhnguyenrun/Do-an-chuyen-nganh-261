"""Compile the DINO+M2Doc / Methods 15-19 test results into one comparison file.

Reads methods/<m>/report/test_full_eval.json (inline eval with the project's src/common/metrics.py,
COCO mAP on all predictions with score >= 0.001) and full_train_state.json, writes
outputs/reports/dino_m15_19_results.md.

Usage: python methods/dino_common/compile_results.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
GROUPS = {
    "m15_19": ("DINO+M2Doc and Methods 15-19", [
        ("dino_m2doc", "DINO+M2Doc (baseline)"),
        ("method15", "M15 Relation-DINO"),
        ("method16", "M16 Align-DINO"),
        ("method17", "M17 TypoOCR-DINO"),
        ("method18", "M18 HiRes5S-DINO (P2 decoder-only)"),
        ("method19", "M19 StructRel-DINO"),
    ]),
    "m20_25": ("DINO+M2Doc and Methods 20-25", [
        ("dino_m2doc", "DINO+M2Doc (baseline)"),
        ("method20", "M20 DFINE-DINO"),
        ("method21", "M21 DEIM-Align-DINO"),
        ("method22", "M22 Synergy-DINO"),
        ("method23", "M23 DEIM-DFINE-DocLayout (pure vision)"),
        ("method25", "M25 Axial-RoDLA-DINO"),
    ]),
    "m26_31": ("DINO+M2Doc and Book-Context Methods 26-31", [
        ("dino_m2doc", "DINO+M2Doc (baseline)"),
        ("method26", "M26 BookMap-DINO"),
        ("method27", "M27 BookProto-DINO"),
        ("method28", "M28 BookFeat-DINO"),
        ("method29", "M29 AnchorQuery-DINO"),
        ("method30", "M30 BookTypo-DINO"),
        ("method31", "M31 BookConsist-DINO"),
    ]),
}
KEYS = [
    ("mAP", "mAP@[.5:.95]", False), ("AP50", "AP50", False), ("AP75", "AP75", False), ("AP95", "AP95", False),
    ("AP_small", "AP small", False), ("AP_medium", "AP medium", False), ("AP_large", "AP large", False),
    ("strict_micro_f1", "Strict micro-F1", False), ("strict_macro_f1", "Strict macro-F1", False),
    ("loose_micro_f1", "Loose micro-F1", False), ("cls_accuracy", "Cls accuracy", False),
    ("merge_gt_rate", "Merge GT rate ↓", True), ("split_gt_rate", "Split GT rate ↓", True),
    ("missed_rate", "Missed rate ↓", True), ("bg_rate", "Background-pred rate ↓", True),
    ("perfect_page_rate", "Perfect-page rate", False),
]


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="m15_19", choices=list(GROUPS))
    group = ap.parse_args().group
    title, METHODS = GROUPS[group]
    rows = []
    for m, name in METHODS:
        rep = ROOT / "methods" / m / "report"
        rows.append((m, name, load(rep / "test_full_eval.json"), load(rep / "full_train_state.json") or {},
                     load(rep / "test_full_eval_raw.json")))
    rows = [r for r in rows if r[2]]
    base = rows[0][2]

    md = [f"# DocLayNet TEST (4,999 pages) — {title}", ""]
    md.append("Metrics: project's `src/common/metrics.py` (COCO mAP with score ≥ 0.001; F1 / error analysis at "
              "score ≥ 0.30, IoU 0.5). All methods: warm start from DINO+M2Doc, 1 pass over the same " + ("700" if group == "m26_31" else "1,400") + " "
              "stratified train pages, backbone frozen; checkpoint and inference options chosen on a 300-page "
              "valid subset only. Best value per row in **bold**."
              + (" Exception: M23 is pure vision (no mBERT / PDF text), fine-tuned from D-FINE-L COCO weights at "
                 "640x640 on a larger stratified train subset (see its options below)." if group == "m20_25" else "")
              + (" Methods 26-31 use 700 train pages instead of 1,400 (in all 11 earlier DINO runs the selected "
                 "checkpoint was reached by 700 pages). Book context is Leave-One-Out over other pages of the same "
                 "document: coarse per-page predictions from the pretrained DINO+M2Doc (score >= 0.30, "
                 "`methods/dino_common/build_base_preds.py`), test book/page info from the raw DocLayNet parquet "
                 "(`test_book_meta.json`)." if group == "m26_31" else ""))
    md.append("")
    md.append("| Metric | " + " | ".join(n for _, n, *_ in rows) + " |")
    md.append("|---|" + "---:|" * len(rows))
    for k, label, lower in KEYS:
        vals = [r[2].get(k) for r in rows]
        present = [v for v in vals if v is not None]
        best = (min(present) if lower else max(present)) if present else None
        cells = []
        for i, v in enumerate(vals):
            if v is None:
                cells.append("—")
                continue
            s = f"{v * 100:.2f}"
            if i > 0:
                s += f" ({(v - base[k]) * 100:+.2f})"
            cells.append(f"**{s}**" if v == best else s)
        md.append(f"| {label} | " + " | ".join(cells) + " |")
    md.append(f"| Inference s/page (baseline run slowed by battery saver; not comparable) | " + " | ".join(f"{r[2].get('mean_inference_time_s', 0):.3f}" for r in rows) + " |")
    md.append("")

    md.append("## Inference-time options (chosen on valid subset)")
    for m, name, _, st, raw in rows:
        opts = []
        if st.get("cell_snap_choice"):
            opts.append("cell-snap to PDF text cells")
        if st.get("nms_choice"):
            iou, agn = st["nms_choice"]
            opts.append(f"post-hoc NMS IoU {iou} ({'class-agnostic' if agn else 'class-wise'})")
        best = st.get("best", {}).get("tag")
        if st.get("train_pages", {}).get("n") and st["train_pages"]["n"] != 1400:
            opts.append(f"{st['train_pages']['n']:,} train pages")
        md.append(f"- **{name}**: checkpoint `{best or 'pretrained'}`; " + (", ".join(opts) if opts else "raw output")
                  + (f"; train {st.get('train_minutes')} min" if st.get("train_minutes") else ""))
        if raw:
            md.append(f"  - without NMS: mAP {raw['mAP'] * 100:.2f}, Strict F1 {raw['strict_micro_f1'] * 100:.2f}, "
                      f"perfect-page {raw['perfect_page_rate'] * 100:.2f}% (duplicate boxes from one-to-many training)")
    md.append("")

    for title, field, sub in (("Per-class AP", "per_category", "ap"), ("Per-class strict F1", "per_class_f1", None)):
        md.append(f"## {title} (TEST)")
        md.append("| Class | " + " | ".join(n for _, n, *_ in rows) + " |")
        md.append("|---|" + "---:|" * len(rows))
        for c in base[field]:
            vals = [(r[2][field][c][sub] if sub else r[2][field][c]) for r in rows]
            b = max(vals)
            md.append(f"| {c} | " + " | ".join(f"**{v * 100:.2f}**" if v == b else f"{v * 100:.2f}" for v in vals) + " |")
        md.append("")

    md.append("## Per-method files")
    for m, name, *_ in rows:
        md.append(f"- {name}: `methods/{m}/report/evaluation_doclaynet_test.txt` (full output of "
                  f"`scripts/evaluate_predictions.py`), `methods/{m}/report/test_full_eval.json`, chart "
                  f"`outputs/reports/{m}_doclaynet_test/metrics_chart.png`")
    md.append("")
    md.append("Note: `scripts/evaluate_predictions.py` reads the exported prediction files, which keep only boxes "
              "with score ≥ 0.30, so its COCO mAP is lower than the table above (computed on all boxes ≥ 0.001). "
              "F1 / merge / split numbers are identical in both.")

    extra = ROOT / "outputs" / "reports" / f"dino_{group}_extra.md"
    if extra.exists():
        md += ["", extra.read_text(encoding="utf-8")]
    out = ROOT / "outputs" / "reports" / f"dino_{group}_results.md"
    out.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
