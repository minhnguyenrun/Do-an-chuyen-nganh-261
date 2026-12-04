"""Summarize a `full_train.py` run: comparison table vs the DINO+M2Doc baseline + learning-curve chart.

Usage:
    python methods/dino_common/summarize_full_train.py --method method15
Writes methods/<m>/report/full_train_summary.md and full_train_curve.png, prints the markdown.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

KEYS = [
    ("mAP", "mAP@[.5:.95]"), ("AP50", "AP50"), ("AP75", "AP75"), ("AP95", "AP95"),
    ("AP_small", "AP small"), ("strict_micro_f1", "Strict micro-F1"), ("strict_macro_f1", "Strict macro-F1"),
    ("loose_micro_f1", "Loose micro-F1"), ("merge_gt_rate", "Merge GT rate ↓"), ("split_gt_rate", "Split GT rate ↓"),
    ("missed_rate", "Missed rate ↓"), ("perfect_page_rate", "Perfect-page rate"),
]


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def table(rows_a, rows_b, name_a, name_b) -> str:
    out = [f"| Metric | {name_a} | {name_b} | Δ |", "|---|---:|---:|---:|"]
    for k, label in KEYS:
        a = rows_a.get(k) if rows_a else None
        b = rows_b.get(k) if rows_b else None
        fa = f"{a * 100:.2f}" if a is not None else "—"
        fb = f"{b * 100:.2f}" if b is not None else "—"
        d = f"{(b - a) * 100:+.2f}" if (a is not None and b is not None) else "—"
        out.append(f"| {label} | {fa} | {fb} | {d} |")
    return "\n".join(out)


def per_class(base, cur) -> str:
    out = ["| Class | AP base | AP method | Δ AP | F1 base | F1 method |", "|---|---:|---:|---:|---:|---:|"]
    for cname, c in cur.get("per_category", {}).items():
        b = (base or {}).get("per_category", {}).get(cname, {})
        bf = (base or {}).get("per_class_f1", {}).get(cname)
        cf = cur.get("per_class_f1", {}).get(cname)
        bap = b.get("ap")
        out.append(
            f"| {cname} | {bap * 100:.2f} | {c['ap'] * 100:.2f} | {(c['ap'] - bap) * 100:+.2f} | "
            f"{bf * 100:.2f} | {cf * 100:.2f} |" if bap is not None and bf is not None and cf is not None else
            f"| {cname} | — | {c['ap'] * 100:.2f} | — | — | {cf * 100 if cf is not None else 0:.2f} |"
        )
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--baseline", default="dino_m2doc")
    args = ap.parse_args()

    rep = ROOT_DIR / "methods" / args.method / "report"
    base_rep = ROOT_DIR / "methods" / args.baseline / "report"
    state = load(rep / "full_train_state.json") or {}
    snap = bool(state.get("cell_snap_choice", state.get("final_valid", {}).get("cell_snap", False)))
    bstate = load(base_rep / "full_train_state.json") or {}
    val = load(rep / f"valid_full_eval{'_cellsnap' if snap else ''}.json")
    test = load(rep / "test_full_eval.json")
    bval = load(base_rep / "valid_full_eval.json")
    btest = load(base_rep / "test_full_eval.json")

    md = [f"# {args.method} — full-data fine-tuning results", ""]
    cfg = state.get("config", {})
    tp = state.get("train_pages", {})
    md.append(f"Config: {cfg.get('epochs')} pass over {tp.get('n', '?')} stratified train pages "
              f"{tp.get('per_doc_category', {})}, batch {cfg.get('batch_size')}x{cfg.get('grad_accum')} (grad-accum), "
              f"img {cfg.get('img_size')}, backbone {'trained' if cfg.get('train_backbone') else 'frozen'}, "
              f"lr transformer/new = {cfg.get('lr_transformer')}/{cfg.get('lr_new')}, "
              f"selected checkpoint: {state.get('best', {}).get('tag')}"
              + (", cell-snap at inference" if snap else "")
              + (f", post-hoc NMS IoU {state['nms_choice'][0]} ({'class-agnostic' if state['nms_choice'][1] else 'class-wise'})" if state.get("nms_choice") else "")
              + f". Train time {state.get('train_minutes')} min, total {state.get('total_minutes')} min.")
    md.append("")
    md.append(f"## Valid subset ({cfg.get('val_subset')} pages, checkpoint selection)")
    md.append("| Checkpoint | samples seen | mAP | AP50 | AP75 | Strict F1 | Merge rate |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    for c in [dict(b, tag="DINO+M2Doc (baseline)") for b in bstate.get("curve", [])] + state.get("curve", []):
        m = c["metrics"]
        md.append(f"| {c['tag']} | {max(0, c['samples_seen']):,} | {m['mAP'] * 100:.2f} | {m['AP50'] * 100:.2f} | "
                  f"{m['AP75'] * 100:.2f} | {m['strict_micro_f1'] * 100:.2f} | {m['merge_gt_rate'] * 100:.2f}% |")
    md.append("")
    if val:
        md.append(f"## Full VALID ({val.get('num_images')} pages)")
        md.append(table(bval, val, "DINO+M2Doc (pretrained)", args.method))
        md.append("")
    test_raw = load(rep / "test_full_eval_raw.json")
    if test and test_raw:
        md.append(f"## Full TEST: raw output vs post-hoc NMS IoU {state['nms_choice'][0]} "
                  f"({'class-agnostic' if state['nms_choice'][1] else 'class-wise'}) chosen on the valid subset")
        md.append(table(test_raw, test, f"{args.method} raw", f"{args.method} + NMS"))
        md.append("")
    if test:
        md.append(f"## Full TEST ({test.get('num_images')} pages)")
        md.append(table(btest, test, "DINO+M2Doc (pretrained)", args.method))
        md.append("")
        md.append("### Per-class (TEST)")
        md.append(per_class(btest, test))
        md.append("")

    # learning curve + loss chart
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        steps_csv = rep / "full_train_steps.csv"
        if steps_csv.exists():
            rows = list(csv.DictReader(steps_csv.open(encoding="utf-8")))
            xs = [int(r["pos"]) + (int(r["epoch"]) - 1) * 0 for r in rows]
            axes[0].plot(xs, [float(r["loss"]) for r in rows], lw=1)
            axes[0].set_title(f"{args.method} — train loss (100-iter mean)")
            axes[0].set_xlabel("pages seen")
            axes[0].grid(alpha=0.3)
        curve = state.get("curve", [])
        if curve:
            curve = [c for c in curve if c["samples_seen"] >= 0]
            xs = [c["samples_seen"] for c in curve]
            for k, lab in (("mAP", "mAP"), ("AP75", "AP75"), ("strict_micro_f1", "Strict F1")):
                axes[1].plot(xs, [c["metrics"][k] * 100 for c in curve], marker="o", label=lab)
            for b in bstate.get("curve", []):
                axes[1].axhline(b["metrics"]["mAP"] * 100, color="gray", ls="--", lw=1, label="baseline mAP")
            axes[1].set_title("valid subset")
            axes[1].set_xlabel("pages seen")
            axes[1].legend(fontsize=8)
            axes[1].grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(rep / "full_train_curve.png", dpi=120)
        md.append(f"![curve]({(rep / 'full_train_curve.png').as_posix()})")
    except Exception as e:  # charts are optional
        md.append(f"(chart skipped: {e})")

    text = "\n".join(md)
    (rep / "full_train_summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
