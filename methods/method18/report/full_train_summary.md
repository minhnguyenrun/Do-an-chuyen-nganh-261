# method18 — full-data fine-tuning results

Config: 1 pass over 1400 stratified train pages {'financial_reports': 456, 'government_tenders': 76, 'laws_and_regulations': 217, 'manuals': 290, 'patents': 114, 'scientific_articles': 247}, batch 1x8 (grad-accum), img 1025, backbone frozen, lr transformer/new = 1e-05/0.0002, selected checkpoint: ep1_q1. Train time 24.5 min, total 65.1 min.

## Valid subset (300 pages, checkpoint selection)
| Checkpoint | samples seen | mAP | AP50 | AP75 | Strict F1 | Merge rate |
|---|---:|---:|---:|---:|---:|---:|
| DINO+M2Doc (baseline) | 0 | 85.76 | 94.33 | 93.01 | 90.86 | 3.00% |
| ep1_q1 | 700 | 87.22 | 94.18 | 92.68 | 91.40 | 3.04% |
| ep1_q2 | 1,400 | 86.69 | 93.94 | 92.48 | 91.41 | 3.13% |

## Full TEST (4999 pages)
| Metric | DINO+M2Doc (pretrained) | method18 | Δ |
|---|---:|---:|---:|
| mAP@[.5:.95] | 83.35 | 85.01 | +1.67 |
| AP50 | 93.62 | 93.69 | +0.06 |
| AP75 | 91.98 | 91.88 | -0.10 |
| AP95 | 33.63 | 45.04 | +11.41 |
| AP small | 65.16 | 65.14 | -0.02 |
| Strict micro-F1 | 89.83 | 89.97 | +0.14 |
| Strict macro-F1 | 88.16 | 88.26 | +0.10 |
| Loose micro-F1 | 92.02 | 92.12 | +0.10 |
| Merge GT rate ↓ | 4.05 | 4.01 | -0.04 |
| Split GT rate ↓ | 0.38 | 0.36 | -0.01 |
| Missed rate ↓ | 0.91 | 1.05 | +0.14 |
| Perfect-page rate | 43.29 | 43.09 | -0.20 |

### Per-class (TEST)
| Class | AP base | AP method | Δ AP | F1 base | F1 method |
|---|---:|---:|---:|---:|---:|
| Caption | 81.30 | 83.86 | +2.55 | 83.12 | 84.31 |
| Footnote | 76.15 | 77.43 | +1.28 | 87.52 | 87.50 |
| Formula | 89.60 | 91.40 | +1.80 | 93.82 | 93.81 |
| List-item | 88.25 | 90.67 | +2.42 | 89.70 | 89.91 |
| Page-footer | 76.01 | 73.70 | -2.31 | 93.67 | 93.17 |
| Page-header | 81.03 | 85.32 | +4.29 | 90.19 | 90.59 |
| Picture | 79.94 | 79.85 | -0.09 | 81.52 | 81.57 |
| Section-header | 82.72 | 85.93 | +3.21 | 88.73 | 88.45 |
| Table | 88.11 | 87.99 | -0.12 | 86.75 | 86.89 |
| Text | 91.96 | 92.91 | +0.95 | 91.08 | 91.33 |
| Title | 81.74 | 86.09 | +4.36 | 83.69 | 83.26 |

![curve](D:/DLA/DO-AN-261/methods/method18/report/full_train_curve.png)