# method16 — full-data fine-tuning results

Config: 1 pass over 1400 stratified train pages {'financial_reports': 456, 'government_tenders': 76, 'laws_and_regulations': 217, 'manuals': 290, 'patents': 114, 'scientific_articles': 247}, batch 1x8 (grad-accum), img 1025, backbone frozen, lr transformer/new = 1e-05/0.0002, selected checkpoint: ep1_q1, post-hoc NMS [0.5, False]. Train time 23.9 min, total 38.2 min.

## Valid subset (300 pages, checkpoint selection)
| Checkpoint | samples seen | mAP | AP50 | AP75 | Strict F1 | Merge rate |
|---|---:|---:|---:|---:|---:|---:|
| DINO+M2Doc (baseline) | 0 | 85.76 | 94.33 | 93.01 | 90.86 | 3.00% |
| ep1_q1 | 700 | 84.80 | 91.31 | 90.15 | 72.50 | 1.93% |
| ep1_q2 | 1,400 | 84.77 | 91.53 | 90.38 | 73.81 | 1.72% |
| best+nms0.5-classwise | 0 | 87.15 | 94.40 | 92.62 | 89.88 | 2.28% |
| best+nms0.5-agnostic | 0 | 84.50 | 91.33 | 89.81 | 90.28 | 2.33% |
| best+nms0.7-classwise | 0 | 87.15 | 94.16 | 92.71 | 89.27 | 2.24% |
| best+nms0.7-agnostic | 0 | 84.68 | 91.55 | 90.02 | 89.70 | 2.28% |

## Full TEST: raw output vs post-hoc NMS [0.5, False] (IoU, class-agnostic) chosen on the valid subset
| Metric | method16 raw | method16 + NMS | Δ |
|---|---:|---:|---:|
| mAP@[.5:.95] | 81.99 | 84.35 | +2.36 |
| AP50 | 90.27 | 93.70 | +3.43 |
| AP75 | 88.69 | 91.27 | +2.58 |
| AP95 | 42.95 | 43.03 | +0.08 |
| AP small | 63.27 | 67.78 | +4.51 |
| Strict micro-F1 | 69.65 | 88.81 | +19.17 |
| Strict macro-F1 | 64.58 | 87.22 | +22.64 |
| Loose micro-F1 | 71.26 | 90.86 | +19.60 |
| Merge GT rate ↓ | 2.49 | 3.21 | +0.73 |
| Split GT rate ↓ | 0.28 | 0.27 | -0.01 |
| Missed rate ↓ | 0.61 | 0.45 | -0.15 |
| Perfect-page rate | 3.02 | 37.63 | +34.61 |

## Full TEST (4999 pages)
| Metric | DINO+M2Doc (pretrained) | method16 | Δ |
|---|---:|---:|---:|
| mAP@[.5:.95] | 83.35 | 84.35 | +1.00 |
| AP50 | 93.62 | 93.70 | +0.08 |
| AP75 | 91.98 | 91.27 | -0.71 |
| AP95 | 33.63 | 43.03 | +9.40 |
| AP small | 65.16 | 67.78 | +2.62 |
| Strict micro-F1 | 89.83 | 88.81 | -1.01 |
| Strict macro-F1 | 88.16 | 87.22 | -0.94 |
| Loose micro-F1 | 92.02 | 90.86 | -1.16 |
| Merge GT rate ↓ | 4.05 | 3.21 | -0.83 |
| Split GT rate ↓ | 0.38 | 0.27 | -0.10 |
| Missed rate ↓ | 0.91 | 0.45 | -0.46 |
| Perfect-page rate | 43.29 | 37.63 | -5.66 |

### Per-class (TEST)
| Class | AP base | AP method | Δ AP | F1 base | F1 method |
|---|---:|---:|---:|---:|---:|
| Caption | 81.30 | 83.52 | +2.22 | 83.12 | 82.69 |
| Footnote | 76.15 | 75.74 | -0.41 | 87.52 | 86.44 |
| Formula | 89.60 | 89.88 | +0.28 | 93.82 | 93.22 |
| List-item | 88.25 | 90.51 | +2.26 | 89.70 | 89.47 |
| Page-footer | 76.01 | 74.76 | -1.25 | 93.67 | 90.13 |
| Page-header | 81.03 | 83.12 | +2.09 | 90.19 | 90.45 |
| Picture | 79.94 | 79.44 | -0.50 | 81.52 | 77.88 |
| Section-header | 82.72 | 85.30 | +2.58 | 88.73 | 87.58 |
| Table | 88.11 | 87.03 | -1.08 | 86.75 | 86.18 |
| Text | 91.96 | 92.49 | +0.53 | 91.08 | 90.32 |
| Title | 81.74 | 86.02 | +4.29 | 83.69 | 85.03 |

![curve](D:/DLA/DO-AN-261/methods/method16/report/full_train_curve.png)