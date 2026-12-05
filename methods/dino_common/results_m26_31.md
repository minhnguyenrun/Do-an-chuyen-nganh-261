# DocLayNet TEST (4,999 pages) — DINO+M2Doc and Book-Context Methods 26-31

Metrics: project's `src/common/metrics.py` (COCO mAP with score ≥ 0.001; F1 / error analysis at score ≥ 0.30, IoU 0.5). All methods: warm start from DINO+M2Doc, 1 pass over the same 700 stratified train pages, backbone frozen; checkpoint and inference options chosen on a 300-page valid subset only. Best value per row in **bold**. Methods 26-31 use 700 train pages instead of 1,400 (in all 11 earlier DINO runs the selected checkpoint was reached by 700 pages). Book context is Leave-One-Out over other pages of the same document: coarse per-page predictions from the pretrained DINO+M2Doc (score >= 0.30, `methods/dino_common/build_base_preds.py`), test book/page info from the raw DocLayNet parquet (`test_book_meta.json`).

| Metric | DINO+M2Doc (baseline) | M26 BookMap-DINO | M27 BookProto-DINO | M30 BookTypo-DINO |
|---|---:|---:|---:|---:|
| mAP@[.5:.95] | 83.35 | 85.52 (+2.17) | 85.19 (+1.84) | **91.45 (+8.11)** |
| AP50 | 93.62 | **93.76 (+0.14)** | 93.73 (+0.10) | 93.76 (+0.14) |
| AP75 | 91.98 | 91.84 (-0.14) | 91.72 (-0.25) | **92.14 (+0.17)** |
| AP95 | 33.63 | 46.75 (+13.12) | 45.36 (+11.73) | **84.31 (+50.68)** |
| AP small | 65.16 | 67.51 (+2.35) | 67.68 (+2.52) | **79.72 (+14.56)** |
| AP medium | 76.54 | 79.78 (+3.24) | 79.54 (+3.01) | **85.95 (+9.42)** |
| AP large | 84.43 | 86.38 (+1.95) | 86.21 (+1.78) | **87.97 (+3.54)** |
| Strict micro-F1 | **89.83** | 89.71 (-0.12) | 89.76 (-0.06) | 89.73 (-0.10) |
| Strict macro-F1 | **88.16** | 88.07 (-0.09) | 88.08 (-0.08) | 88.00 (-0.16) |
| Loose micro-F1 | **92.02** | 91.92 (-0.10) | 91.99 (-0.02) | 91.98 (-0.04) |
| Cls accuracy | **96.60** | 96.57 (-0.03) | 96.58 (-0.03) | 96.55 (-0.05) |
| Merge GT rate ↓ | 4.05 | **3.80 (-0.24)** | 3.86 (-0.19) | 3.84 (-0.20) |
| Split GT rate ↓ | **0.38** | 0.40 (+0.03) | 0.39 (+0.01) | 0.39 (+0.01) |
| Missed rate ↓ | 0.91 | **0.86 (-0.06)** | 0.88 (-0.03) | 0.91 (+0.00) |
| Background-pred rate ↓ | 0.71 | 0.70 (-0.00) | **0.70 (-0.01)** | 0.72 (+0.01) |
| Perfect-page rate | **43.29** | 42.67 (-0.62) | 43.07 (-0.22) | 42.99 (-0.30) |
| Inference s/page (baseline run slowed by battery saver; not comparable) | 1.423 | 0.427 | 0.430 | 0.427 |

## Inference-time options (chosen on valid subset)
- **DINO+M2Doc (baseline)**: checkpoint `pretrained`; raw output
- **M26 BookMap-DINO**: checkpoint `ep1_q1`; 700 train pages; train 14.6 min
- **M27 BookProto-DINO**: checkpoint `ep1_q1`; 700 train pages; train 14.2 min
- **M30 BookTypo-DINO**: checkpoint `ep1_q1`; cell-snap to PDF text cells, 700 train pages; train 15.7 min

## Per-class AP (TEST)
| Class | DINO+M2Doc (baseline) | M26 BookMap-DINO | M27 BookProto-DINO | M30 BookTypo-DINO |
|---|---:|---:|---:|---:|
| Caption | 81.30 | 84.75 | 84.37 | **91.10** |
| Footnote | 76.15 | 79.19 | 79.11 | **90.03** |
| Formula | 89.60 | **91.74** | 91.54 | 91.60 |
| List-item | 88.25 | 91.63 | 91.40 | **95.59** |
| Page-footer | 76.01 | 74.86 | 74.04 | **96.53** |
| Page-header | 81.03 | 84.18 | 83.11 | **95.16** |
| Picture | **79.94** | 79.74 | 79.62 | 79.64 |
| Section-header | 82.72 | 87.12 | 86.67 | **94.36** |
| Table | 88.11 | 88.23 | 88.19 | **88.25** |
| Text | 91.96 | 93.24 | 93.14 | **95.08** |
| Title | 81.74 | 86.02 | 85.85 | **88.64** |

## Per-class strict F1 (TEST)
| Class | DINO+M2Doc (baseline) | M26 BookMap-DINO | M27 BookProto-DINO | M30 BookTypo-DINO |
|---|---:|---:|---:|---:|
| Caption | 83.12 | **83.31** | 83.00 | 83.03 |
| Footnote | 87.52 | **87.62** | **87.62** | 87.35 |
| Formula | **93.82** | 93.24 | 93.56 | 93.58 |
| List-item | 89.70 | 89.97 | **90.02** | 89.95 |
| Page-footer | **93.67** | 93.43 | 93.44 | 93.38 |
| Page-header | 90.19 | 90.26 | **90.28** | 90.04 |
| Picture | **81.52** | 80.87 | 80.72 | 81.06 |
| Section-header | **88.73** | 88.54 | 88.61 | 88.62 |
| Table | **86.75** | 86.37 | 86.74 | 86.52 |
| Text | **91.08** | 90.93 | 91.01 | 90.96 |
| Title | 83.69 | **84.23** | 83.94 | 83.45 |

## Per-method files
- DINO+M2Doc (baseline): `methods/dino_m2doc/report/evaluation_doclaynet_test.txt` (full output of `scripts/evaluate_predictions.py`), `methods/dino_m2doc/report/test_full_eval.json`, chart `outputs/reports/dino_m2doc_doclaynet_test/metrics_chart.png`
- M26 BookMap-DINO: `methods/method26/report/evaluation_doclaynet_test.txt` (full output of `scripts/evaluate_predictions.py`), `methods/method26/report/test_full_eval.json`, chart `outputs/reports/method26_doclaynet_test/metrics_chart.png`
- M27 BookProto-DINO: `methods/method27/report/evaluation_doclaynet_test.txt` (full output of `scripts/evaluate_predictions.py`), `methods/method27/report/test_full_eval.json`, chart `outputs/reports/method27_doclaynet_test/metrics_chart.png`
- M30 BookTypo-DINO: `methods/method30/report/evaluation_doclaynet_test.txt` (full output of `scripts/evaluate_predictions.py`), `methods/method30/report/test_full_eval.json`, chart `outputs/reports/method30_doclaynet_test/metrics_chart.png`

Note: `scripts/evaluate_predictions.py` reads the exported prediction files, which keep only boxes with score ≥ 0.30, so its COCO mAP is lower than the table above (computed on all boxes ≥ 0.001). F1 / merge / split numbers are identical in both.