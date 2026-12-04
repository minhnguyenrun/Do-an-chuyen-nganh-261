# method21 — full-data fine-tuning results

Config: 1 pass over 1400 stratified train pages {'financial_reports': 456, 'government_tenders': 76, 'laws_and_regulations': 217, 'manuals': 290, 'patents': 114, 'scientific_articles': 247}, batch 1x8 (grad-accum), img 1025, backbone frozen, lr transformer/new = 1e-05/0.0002, selected checkpoint: ep1_q1, post-hoc NMS IoU 0.5 (class-wise). Train time 23.7 min, total 46.7 min.

## Valid subset (300 pages, checkpoint selection)
| Checkpoint | samples seen | mAP | AP50 | AP75 | Strict F1 | Merge rate |
|---|---:|---:|---:|---:|---:|---:|
| DINO+M2Doc (baseline) | 0 | 85.76 | 94.33 | 93.01 | 90.86 | 3.00% |
| ep1_q1 | 700 | 86.09 | 92.67 | 91.45 | 86.08 | 2.13% |
| ep1_q2 | 1,400 | 85.90 | 92.77 | 91.52 | 87.50 | 2.64% |
| best+nms0.5-classwise | 0 | 87.22 | 94.50 | 92.62 | 90.65 | 2.51% |
| best+nms0.5-agnostic | 0 | 84.57 | 91.42 | 89.80 | 91.09 | 2.60% |
| best+nms0.7-classwise | 0 | 87.28 | 94.33 | 92.77 | 90.29 | 2.51% |
| best+nms0.7-agnostic | 0 | 84.78 | 91.58 | 90.10 | 90.75 | 2.60% |

## Full TEST: raw output vs post-hoc NMS IoU 0.5 (class-wise) chosen on the valid subset
| Metric | method21 raw | method21 + NMS | Δ |
|---|---:|---:|---:|
| mAP@[.5:.95] | 83.43 | 84.60 | +1.17 |
| AP50 | 91.79 | 93.87 | +2.09 |
| AP75 | 90.11 | 91.39 | +1.28 |
| AP95 | 44.09 | 43.74 | -0.35 |
| AP small | 67.04 | 67.41 | +0.37 |
| Strict micro-F1 | 83.89 | 89.45 | +5.56 |
| Strict macro-F1 | 81.37 | 87.92 | +6.55 |
| Loose micro-F1 | 85.87 | 91.56 | +5.69 |
| Merge GT rate ↓ | 3.11 | 3.53 | +0.42 |
| Split GT rate ↓ | 0.29 | 0.31 | +0.02 |
| Missed rate ↓ | 0.67 | 0.60 | -0.08 |
| Perfect-page rate | 14.84 | 40.49 | +25.65 |

## Full TEST (4999 pages)
| Metric | DINO+M2Doc (pretrained) | method21 | Δ |
|---|---:|---:|---:|
| mAP@[.5:.95] | 83.35 | 84.60 | +1.25 |
| AP50 | 93.62 | 93.87 | +0.25 |
| AP75 | 91.98 | 91.39 | -0.59 |
| AP95 | 33.63 | 43.74 | +10.11 |
| AP small | 65.16 | 67.41 | +2.25 |
| Strict micro-F1 | 89.83 | 89.45 | -0.38 |
| Strict macro-F1 | 88.16 | 87.92 | -0.24 |
| Loose micro-F1 | 92.02 | 91.56 | -0.45 |
| Merge GT rate ↓ | 4.05 | 3.53 | -0.52 |
| Split GT rate ↓ | 0.38 | 0.31 | -0.06 |
| Missed rate ↓ | 0.91 | 0.60 | -0.32 |
| Perfect-page rate | 43.29 | 40.49 | -2.80 |

### Per-class (TEST)
| Class | AP base | AP method | Δ AP | F1 base | F1 method |
|---|---:|---:|---:|---:|---:|
| Caption | 81.30 | 83.62 | +2.32 | 83.12 | 83.89 |
| Footnote | 76.15 | 76.50 | +0.35 | 87.52 | 87.21 |
| Formula | 89.60 | 90.34 | +0.74 | 93.82 | 93.79 |
| List-item | 88.25 | 90.63 | +2.38 | 89.70 | 89.77 |
| Page-footer | 76.01 | 74.69 | -1.32 | 93.67 | 91.63 |
| Page-header | 81.03 | 83.56 | +2.53 | 90.19 | 91.00 |
| Picture | 79.94 | 79.54 | -0.40 | 81.52 | 79.61 |
| Section-header | 82.72 | 85.50 | +2.78 | 88.73 | 87.91 |
| Table | 88.11 | 87.14 | -0.97 | 86.75 | 86.58 |
| Text | 91.96 | 92.55 | +0.59 | 91.08 | 90.88 |
| Title | 81.74 | 86.51 | +4.77 | 83.69 | 84.87 |

![curve](D:/DLA/DO-AN-261/methods/method21/report/full_train_curve.png)