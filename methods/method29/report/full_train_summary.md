# method29 — full-data fine-tuning results

Config: 1 pass over 700 stratified train pages {'financial_reports': 228, 'government_tenders': 38, 'laws_and_regulations': 109, 'manuals': 145, 'patents': 57, 'scientific_articles': 123}, batch 1x8 (grad-accum), img 1025, backbone frozen, lr transformer/new = 1e-05/0.0002, selected checkpoint: ep1_q1. Train time 14.4 min, total 55.3 min.

## Valid subset (300 pages, checkpoint selection)
| Checkpoint | samples seen | mAP | AP50 | AP75 | Strict F1 | Merge rate |
|---|---:|---:|---:|---:|---:|---:|
| DINO+M2Doc (baseline) | 0 | 85.76 | 94.33 | 93.01 | 90.86 | 3.00% |
| ep1_q1 | 350 | 87.84 | 94.20 | 92.81 | 91.00 | 3.09% |
| ep1_q2 | 700 | 87.59 | 94.22 | 92.82 | 91.11 | 3.07% |

## Full TEST (4999 pages)
| Metric | DINO+M2Doc (pretrained) | method29 | Δ |
|---|---:|---:|---:|
| mAP@[.5:.95] | 83.35 | 85.28 | +1.93 |
| AP50 | 93.62 | 93.73 | +0.10 |
| AP75 | 91.98 | 91.72 | -0.26 |
| AP95 | 33.63 | 45.86 | +12.22 |
| AP small | 65.16 | 67.66 | +2.50 |
| Strict micro-F1 | 89.83 | 89.71 | -0.12 |
| Strict macro-F1 | 88.16 | 87.99 | -0.17 |
| Loose micro-F1 | 92.02 | 91.94 | -0.08 |
| Merge GT rate ↓ | 4.05 | 3.86 | -0.19 |
| Split GT rate ↓ | 0.38 | 0.38 | +0.00 |
| Missed rate ↓ | 0.91 | 0.84 | -0.08 |
| Perfect-page rate | 43.29 | 42.83 | -0.46 |

### Per-class (TEST)
| Class | AP base | AP method | Δ AP | F1 base | F1 method |
|---|---:|---:|---:|---:|---:|
| Caption | 81.30 | 84.68 | +3.38 | 83.12 | 83.53 |
| Footnote | 76.15 | 79.22 | +3.07 | 87.52 | 87.35 |
| Formula | 89.60 | 91.68 | +2.08 | 93.82 | 93.35 |
| List-item | 88.25 | 91.44 | +3.19 | 89.70 | 89.92 |
| Page-footer | 76.01 | 74.53 | -1.48 | 93.67 | 93.25 |
| Page-header | 81.03 | 82.72 | +1.68 | 90.19 | 90.12 |
| Picture | 79.94 | 79.70 | -0.24 | 81.52 | 80.79 |
| Section-header | 82.72 | 86.76 | +4.03 | 88.73 | 88.62 |
| Table | 88.11 | 88.27 | +0.15 | 86.75 | 86.31 |
| Text | 91.96 | 93.17 | +1.21 | 91.08 | 90.96 |
| Title | 81.74 | 85.89 | +4.16 | 83.69 | 83.74 |

![curve](D:/DLA/DO-AN-261/methods/method29/report/full_train_curve.png)