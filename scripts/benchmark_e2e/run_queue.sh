#!/bin/bash
# Runs the 4 runnable pipelines one after another (never two GPU jobs at once).
cd /d/DLA/DO-AN-261
PY=/d/DLA/docling_env/Scripts/python
for p in ${@:-p1 p2 p3 p4}; do
  echo "=== $p start $(date '+%F %T')" >> outputs/benchmark_e2e/logs/queue.log
  $PY -u scripts/benchmark_e2e/bench_pipeline.py --pipeline $p > outputs/benchmark_e2e/logs/$p.log 2>&1
  echo "=== $p exit $? $(date '+%F %T')" >> outputs/benchmark_e2e/logs/queue.log
done
