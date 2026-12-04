"""Orchestrator for Overall Max-Setting Benchmark on DocLayNet TEST (4,999 pages).

Usage:
    python benchmarks/overall_max_eval/run_all_benchmarks.py --methods docling method8 method10 method11 method12_s02 method9 method1 paddleocr_vl m2doc
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.overall_max_eval.eval_engine import RESULTS_ROOT, sync_dino_common_results

RUNNERS_DIR = Path(__file__).resolve().parent / "runners"
DEFAULT_ORDER = [
    "method8",
    "method10",
    "method11",
    "method12_s02",
    "method9",
    "docling",
    "method1",
    "paddleocr_vl",
    "m2doc",
]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--methods", nargs="+", default=DEFAULT_ORDER)
    p.add_argument("--force", action="store_true", help="Re-run even if results/<m>/test_full_eval.json exists")
    args = p.parse_args()

    sync_dino_common_results()

    for m in args.methods:
        res_file = RESULTS_ROOT / m / "test_full_eval.json"
        txt_file = RESULTS_ROOT / m / "evaluation_doclaynet_test.txt"
        if not args.force and res_file.exists() and txt_file.exists():
            print(f"[skip] {m} already completed at {res_file}", flush=True)
            continue
        runner = RUNNERS_DIR / f"run_{m}.py"
        if not runner.exists():
            print(f"[warn] Runner not found for {m}: {runner}", flush=True)
            continue
        print(f"\n{'=' * 80}\n[RUN] Starting max-setting TEST benchmark: {m}\n{'=' * 80}", flush=True)
        t0 = time.time()
        proc = subprocess.run([sys.executable, str(runner)], cwd=ROOT_DIR)
        elapsed = (time.time() - t0) / 60.0
        if proc.returncode != 0:
            print(f"[FAIL] {m} exited with code {proc.returncode} after {elapsed:.1f} min", flush=True)
        else:
            print(f"[OK] {m} finished in {elapsed:.1f} min", flush=True)


if __name__ == "__main__":
    main()
