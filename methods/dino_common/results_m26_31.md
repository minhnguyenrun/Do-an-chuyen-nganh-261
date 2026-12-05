# DocLayNet TEST (4,999 pages) — DINO+M2Doc and Book-Context Methods 26-31

Metrics: project's `src/common/metrics.py` (COCO mAP with score ≥ 0.001; F1 / error analysis at score ≥ 0.30, IoU 0.5). All methods: warm start from DINO+M2Doc, 1 pass over the same 700 stratified train pages, backbone frozen; checkpoint and inference options chosen on a 300-page valid subset only. Best value per row in **bold**. Methods 26-31 use 700 train pages instead of 1,400 (in all 11 earlier DINO runs the selected checkpoint was reached by 700 pages). Book context is Leave-One-Out over other pages of the same document: coarse per-page predictions from the pretrained DINO+M2Doc (score >= 0.30, `methods/dino_common/build_base_preds.py`), test book/page info from the raw DocLayNet parquet (`test_book_meta.json`).

| Metric | DINO+M2Doc (baseline) | M26 BookMap-DINO | M27 BookProto-DINO | M28 BookFeat-DINO | M29 AnchorQuery-DINO | M30 BookTypo-DINO | M31 BookConsist-DINO |
|---|---:|---:|---:|---:|---:|---:|---:|
| mAP@[.5:.95] | 83.35 | 85.52 (+2.17) | 85.19 (+1.84) | 85.13 (+1.78) | 85.28 (+1.93) | **91.45 (+8.11)** | 85.43 (+2.09) |
| AP50 | 93.62 | **93.76 (+0.14)** | 93.73 (+0.10) | 93.64 (+0.01) | 93.73 (+0.10) | 93.76 (+0.14) | 93.74 (+0.12) |
| AP75 | 91.98 | 91.84 (-0.14) | 91.72 (-0.25) | 91.78 (-0.20) | 91.72 (-0.26) | **92.14 (+0.17)** | 91.82 (-0.15) |
| AP95 | 33.63 | 46.75 (+13.12) | 45.36 (+11.73) | 45.70 (+12.07) | 45.86 (+12.22) | **84.31 (+50.68)** | 46.00 (+12.37) |
| AP small | 65.16 | 67.51 (+2.35) | 67.68 (+2.52) | 68.27 (+3.12) | 67.66 (+2.50) | **79.72 (+14.56)** | 67.74 (+2.58) |
| AP medium | 76.54 | 79.78 (+3.24) | 79.54 (+3.01) | 79.19 (+2.66) | 79.67 (+3.13) | **85.95 (+9.42)** | 79.74 (+3.20) |
| AP large | 84.43 | 86.38 (+1.95) | 86.21 (+1.78) | 86.85 (+2.42) | 86.50 (+2.07) | **87.97 (+3.54)** | 86.49 (+2.06) |
| Strict micro-F1 | **89.83** | 89.71 (-0.12) | 89.76 (-0.06) | 89.71 (-0.12) | 89.71 (-0.12) | 89.73 (-0.10) | 89.80 (-0.02) |
| Strict macro-F1 | 88.16 | 88.07 (-0.09) | 88.08 (-0.08) | 87.99 (-0.17) | 87.99 (-0.17) | 88.00 (-0.16) | **88.24 (+0.08)** |
| Loose micro-F1 | **92.02** | 91.92 (-0.10) | 91.99 (-0.02) | 91.96 (-0.05) | 91.94 (-0.08) | 91.98 (-0.04) | 92.00 (-0.01) |
| Cls accuracy | 96.60 | 96.57 (-0.03) | 96.58 (-0.03) | 96.57 (-0.03) | 96.57 (-0.04) | 96.55 (-0.05) | **96.62 (+0.01)** |
| Merge GT rate ↓ | 4.05 | **3.80 (-0.24)** | 3.86 (-0.19) | 3.92 (-0.12) | 3.86 (-0.19) | 3.84 (-0.20) | 3.86 (-0.19) |
| Split GT rate ↓ | **0.38** | 0.40 (+0.03) | 0.39 (+0.01) | 0.39 (+0.02) | 0.38 (+0.00) | 0.39 (+0.01) | 0.42 (+0.05) |
| Missed rate ↓ | 0.91 | 0.86 (-0.06) | 0.88 (-0.03) | 0.92 (+0.01) | **0.84 (-0.08)** | 0.91 (+0.00) | 0.97 (+0.06) |
| Background-pred rate ↓ | 0.71 | 0.70 (-0.00) | 0.70 (-0.01) | **0.64 (-0.07)** | 0.68 (-0.02) | 0.72 (+0.01) | 0.73 (+0.02) |
| Perfect-page rate | **43.29** | 42.67 (-0.62) | 43.07 (-0.22) | 42.75 (-0.54) | 42.83 (-0.46) | 42.99 (-0.30) | 43.07 (-0.22) |
| Inference s/page (baseline run slowed by battery saver; not comparable) | 1.423 | 0.427 | 0.430 | 0.439 | 0.429 | 0.427 | 0.440 |

## Inference-time options (chosen on valid subset)
- **DINO+M2Doc (baseline)**: checkpoint `pretrained`; raw output
- **M26 BookMap-DINO**: checkpoint `ep1_q1`; 700 train pages; train 14.6 min
- **M27 BookProto-DINO**: checkpoint `ep1_q1`; 700 train pages; train 14.2 min
- **M28 BookFeat-DINO**: checkpoint `ep1_q2`; 700 train pages; train 15.4 min
- **M29 AnchorQuery-DINO**: checkpoint `ep1_q1`; 700 train pages; train 14.4 min
- **M30 BookTypo-DINO**: checkpoint `ep1_q1`; cell-snap to PDF text cells, 700 train pages; train 15.7 min
- **M31 BookConsist-DINO**: checkpoint `ep1_q1`; 700 train pages; train 16.1 min

## Per-class AP (TEST)
| Class | DINO+M2Doc (baseline) | M26 BookMap-DINO | M27 BookProto-DINO | M28 BookFeat-DINO | M29 AnchorQuery-DINO | M30 BookTypo-DINO | M31 BookConsist-DINO |
|---|---:|---:|---:|---:|---:|---:|---:|
| Caption | 81.30 | 84.75 | 84.37 | 83.91 | 84.68 | **91.10** | 84.77 |
| Footnote | 76.15 | 79.19 | 79.11 | 79.37 | 79.22 | **90.03** | 78.95 |
| Formula | 89.60 | 91.74 | 91.54 | **91.91** | 91.68 | 91.60 | 91.76 |
| List-item | 88.25 | 91.63 | 91.40 | 91.17 | 91.44 | **95.59** | 91.45 |
| Page-footer | 76.01 | 74.86 | 74.04 | 72.39 | 74.53 | **96.53** | 75.03 |
| Page-header | 81.03 | 84.18 | 83.11 | 84.92 | 82.72 | **95.16** | 83.50 |
| Picture | **79.94** | 79.74 | 79.62 | 79.48 | 79.70 | 79.64 | 79.63 |
| Section-header | 82.72 | 87.12 | 86.67 | 86.27 | 86.76 | **94.36** | 87.36 |
| Table | 88.11 | 88.23 | 88.19 | 88.24 | **88.27** | 88.25 | 88.14 |
| Text | 91.96 | 93.24 | 93.14 | 93.04 | 93.17 | **95.08** | 93.25 |
| Title | 81.74 | 86.02 | 85.85 | 85.69 | 85.89 | **88.64** | 85.94 |

## Per-class strict F1 (TEST)
| Class | DINO+M2Doc (baseline) | M26 BookMap-DINO | M27 BookProto-DINO | M28 BookFeat-DINO | M29 AnchorQuery-DINO | M30 BookTypo-DINO | M31 BookConsist-DINO |
|---|---:|---:|---:|---:|---:|---:|---:|
| Caption | 83.12 | 83.31 | 83.00 | 83.41 | **83.53** | 83.03 | 83.34 |
| Footnote | 87.52 | 87.62 | 87.62 | 87.17 | 87.35 | 87.35 | **87.73** |
| Formula | 93.82 | 93.24 | 93.56 | 93.55 | 93.35 | 93.58 | **93.99** |
| List-item | 89.70 | 89.97 | 90.02 | 90.07 | 89.92 | 89.95 | **90.17** |
| Page-footer | 93.67 | 93.43 | 93.44 | 93.44 | 93.25 | 93.38 | **93.72** |
| Page-header | 90.19 | 90.26 | 90.28 | 90.10 | 90.12 | 90.04 | **90.36** |
| Picture | **81.52** | 80.87 | 80.72 | 80.61 | 80.79 | 81.06 | 81.41 |
| Section-header | 88.73 | 88.54 | 88.61 | **88.82** | 88.62 | 88.62 | 88.52 |
| Table | **86.75** | 86.37 | 86.74 | 86.64 | 86.31 | 86.52 | 86.58 |
| Text | **91.08** | 90.93 | 91.01 | 90.83 | 90.96 | 90.96 | 90.89 |
| Title | 83.69 | **84.23** | 83.94 | 83.31 | 83.74 | 83.45 | 83.98 |

## Per-method files
- DINO+M2Doc (baseline): `methods/dino_m2doc/report/evaluation_doclaynet_test.txt` (full output of `scripts/evaluate_predictions.py`), `methods/dino_m2doc/report/test_full_eval.json`, chart `outputs/reports/dino_m2doc_doclaynet_test/metrics_chart.png`
- M26 BookMap-DINO: `methods/method26/report/evaluation_doclaynet_test.txt` (full output of `scripts/evaluate_predictions.py`), `methods/method26/report/test_full_eval.json`, chart `outputs/reports/method26_doclaynet_test/metrics_chart.png`
- M27 BookProto-DINO: `methods/method27/report/evaluation_doclaynet_test.txt` (full output of `scripts/evaluate_predictions.py`), `methods/method27/report/test_full_eval.json`, chart `outputs/reports/method27_doclaynet_test/metrics_chart.png`
- M28 BookFeat-DINO: `methods/method28/report/evaluation_doclaynet_test.txt` (full output of `scripts/evaluate_predictions.py`), `methods/method28/report/test_full_eval.json`, chart `outputs/reports/method28_doclaynet_test/metrics_chart.png`
- M29 AnchorQuery-DINO: `methods/method29/report/evaluation_doclaynet_test.txt` (full output of `scripts/evaluate_predictions.py`), `methods/method29/report/test_full_eval.json`, chart `outputs/reports/method29_doclaynet_test/metrics_chart.png`
- M30 BookTypo-DINO: `methods/method30/report/evaluation_doclaynet_test.txt` (full output of `scripts/evaluate_predictions.py`), `methods/method30/report/test_full_eval.json`, chart `outputs/reports/method30_doclaynet_test/metrics_chart.png`
- M31 BookConsist-DINO: `methods/method31/report/evaluation_doclaynet_test.txt` (full output of `scripts/evaluate_predictions.py`), `methods/method31/report/test_full_eval.json`, chart `outputs/reports/method31_doclaynet_test/metrics_chart.png`

Note: `scripts/evaluate_predictions.py` reads the exported prediction files, which keep only boxes with score ≥ 0.30, so its COCO mAP is lower than the table above (computed on all boxes ≥ 0.001). F1 / merge / split numbers are identical in both.