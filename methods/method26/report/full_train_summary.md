# method26 — full-data fine-tuning results

Config: 1 pass over 700 stratified train pages {'financial_reports': 228, 'government_tenders': 38, 'laws_and_regulations': 109, 'manuals': 145, 'patents': 57, 'scientific_articles': 123}, batch 1x8 (grad-accum), img 1025, backbone frozen, lr transformer/new = 1e-05/0.0002, selected checkpoint: ep1_q1. Train time 14.6 min, total 54.0 min.

## Valid subset (300 pages, checkpoint selection)
| Checkpoint | samples seen | mAP | AP50 | AP75 | Strict F1 | Merge rate |
|---|---:|---:|---:|---:|---:|---:|
| DINO+M2Doc (baseline) | 0 | 85.76 | 94.33 | 93.01 | 90.86 | 3.00% |
| ep1_q1 | 350 | 88.02 | 94.23 | 92.79 | 90.70 | 2.73% |
| ep1_q2 | 700 | 87.74 | 94.22 | 92.82 | 90.89 | 3.07% |

## Full TEST (4999 pages)
| Metric | DINO+M2Doc (pretrained) | method26 | Δ |
|---|---:|---:|---:|
| mAP@[.5:.95] | 83.35 | 85.52 | +2.17 |
| AP50 | 93.62 | 93.76 | +0.14 |
| AP75 | 91.98 | 91.84 | -0.14 |
| AP95 | 33.63 | 46.75 | +13.12 |
| AP small | 65.16 | 67.51 | +2.35 |
| Strict micro-F1 | 89.83 | 89.71 | -0.12 |
| Strict macro-F1 | 88.16 | 88.07 | -0.09 |
| Loose micro-F1 | 92.02 | 91.92 | -0.10 |
| Merge GT rate ↓ | 4.05 | 3.80 | -0.24 |
| Split GT rate ↓ | 0.38 | 0.40 | +0.03 |
| Missed rate ↓ | 0.91 | 0.86 | -0.06 |
| Perfect-page rate | 43.29 | 42.67 | -0.62 |

### Per-class (TEST)
| Class | AP base | AP method | Δ AP | F1 base | F1 method |
|---|---:|---:|---:|---:|---:|
| Caption | 81.30 | 84.75 | +3.45 | 83.12 | 83.31 |
| Footnote | 76.15 | 79.19 | +3.04 | 87.52 | 87.62 |
| Formula | 89.60 | 91.74 | +2.15 | 93.82 | 93.24 |
| List-item | 88.25 | 91.63 | +3.38 | 89.70 | 89.97 |
| Page-footer | 76.01 | 74.86 | -1.15 | 93.67 | 93.43 |
| Page-header | 81.03 | 84.18 | +3.15 | 90.19 | 90.26 |
| Picture | 79.94 | 79.74 | -0.19 | 81.52 | 80.87 |
| Section-header | 82.72 | 87.12 | +4.40 | 88.73 | 88.54 |
| Table | 88.11 | 88.23 | +0.12 | 86.75 | 86.37 |
| Text | 91.96 | 93.24 | +1.29 | 91.08 | 90.93 |
| Title | 81.74 | 86.02 | +4.28 | 83.69 | 84.23 |

![curve](D:/DLA/DO-AN-261/methods/method26/report/full_train_curve.png)