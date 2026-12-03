# method19 — full-data fine-tuning results

Config: 1 pass over 1400 stratified train pages {'financial_reports': 456, 'government_tenders': 76, 'laws_and_regulations': 217, 'manuals': 290, 'patents': 114, 'scientific_articles': 247}, batch 1x8 (grad-accum), img 1025, backbone frozen, lr transformer/new = 1e-05/0.0002, selected checkpoint: ep1_q1. Train time 32.6 min, total 78.6 min.

## Valid subset (300 pages, checkpoint selection)
| Checkpoint | samples seen | mAP | AP50 | AP75 | Strict F1 | Merge rate |
|---|---:|---:|---:|---:|---:|---:|
| DINO+M2Doc (baseline) | 0 | 85.76 | 94.33 | 93.01 | 90.86 | 3.00% |
| ep1_q1 | 700 | 87.01 | 94.19 | 92.80 | 91.47 | 3.04% |
| ep1_q2 | 1,400 | 86.57 | 94.14 | 92.73 | 91.48 | 3.29% |

## Full TEST (4999 pages)
| Metric | DINO+M2Doc (pretrained) | method19 | Δ |
|---|---:|---:|---:|
| mAP@[.5:.95] | 83.35 | 84.78 | +1.43 |
| AP50 | 93.62 | 93.70 | +0.07 |
| AP75 | 91.98 | 91.81 | -0.17 |
| AP95 | 33.63 | 43.33 | +9.70 |
| AP small | 65.16 | 64.80 | -0.35 |
| Strict micro-F1 | 89.83 | 89.91 | +0.09 |
| Strict macro-F1 | 88.16 | 88.30 | +0.14 |
| Loose micro-F1 | 92.02 | 92.09 | +0.08 |
| Merge GT rate ↓ | 4.05 | 4.09 | +0.04 |
| Split GT rate ↓ | 0.38 | 0.36 | -0.01 |
| Missed rate ↓ | 0.91 | 1.08 | +0.17 |
| Perfect-page rate | 43.29 | 43.05 | -0.24 |

### Per-class (TEST)
| Class | AP base | AP method | Δ AP | F1 base | F1 method |
|---|---:|---:|---:|---:|---:|
| Caption | 81.30 | 83.33 | +2.03 | 83.12 | 83.78 |
| Footnote | 76.15 | 77.05 | +0.90 | 87.52 | 87.50 |
| Formula | 89.60 | 91.24 | +1.65 | 93.82 | 94.11 |
| List-item | 88.25 | 90.30 | +2.05 | 89.70 | 89.84 |
| Page-footer | 76.01 | 73.84 | -2.17 | 93.67 | 93.31 |
| Page-header | 81.03 | 84.36 | +3.33 | 90.19 | 90.39 |
| Picture | 79.94 | 79.84 | -0.09 | 81.52 | 81.93 |
| Section-header | 82.72 | 85.48 | +2.76 | 88.73 | 88.62 |
| Table | 88.11 | 87.92 | -0.20 | 86.75 | 86.88 |
| Text | 91.96 | 92.83 | +0.88 | 91.08 | 91.14 |
| Title | 81.74 | 86.35 | +4.61 | 83.69 | 83.77 |

![curve](D:/DLA/DO-AN-261/methods/method19/report/full_train_curve.png)