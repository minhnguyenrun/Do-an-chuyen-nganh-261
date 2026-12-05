# method31 — full-data fine-tuning results

Config: 1 pass over 700 stratified train pages {'financial_reports': 228, 'government_tenders': 38, 'laws_and_regulations': 109, 'manuals': 145, 'patents': 57, 'scientific_articles': 123}, batch 1x8 (grad-accum), img 1025, backbone frozen, lr transformer/new = 1e-05/0.0002, selected checkpoint: ep1_q1. Train time 16.1 min, total 57.2 min.

## Valid subset (300 pages, checkpoint selection)
| Checkpoint | samples seen | mAP | AP50 | AP75 | Strict F1 | Merge rate |
|---|---:|---:|---:|---:|---:|---:|
| DINO+M2Doc (baseline) | 0 | 85.76 | 94.33 | 93.01 | 90.86 | 3.00% |
| ep1_q1 | 350 | 87.92 | 94.18 | 92.78 | 90.91 | 2.98% |
| ep1_q2 | 700 | 87.66 | 94.17 | 92.77 | 90.95 | 2.91% |

## Full TEST (4999 pages)
| Metric | DINO+M2Doc (pretrained) | method31 | Δ |
|---|---:|---:|---:|
| mAP@[.5:.95] | 83.35 | 85.43 | +2.09 |
| AP50 | 93.62 | 93.74 | +0.12 |
| AP75 | 91.98 | 91.82 | -0.15 |
| AP95 | 33.63 | 46.00 | +12.37 |
| AP small | 65.16 | 67.74 | +2.58 |
| Strict micro-F1 | 89.83 | 89.80 | -0.02 |
| Strict macro-F1 | 88.16 | 88.24 | +0.08 |
| Loose micro-F1 | 92.02 | 92.00 | -0.01 |
| Merge GT rate ↓ | 4.05 | 3.86 | -0.19 |
| Split GT rate ↓ | 0.38 | 0.42 | +0.05 |
| Missed rate ↓ | 0.91 | 0.97 | +0.06 |
| Perfect-page rate | 43.29 | 43.07 | -0.22 |

### Per-class (TEST)
| Class | AP base | AP method | Δ AP | F1 base | F1 method |
|---|---:|---:|---:|---:|---:|
| Caption | 81.30 | 84.77 | +3.47 | 83.12 | 83.34 |
| Footnote | 76.15 | 78.95 | +2.80 | 87.52 | 87.73 |
| Formula | 89.60 | 91.76 | +2.17 | 93.82 | 93.99 |
| List-item | 88.25 | 91.45 | +3.20 | 89.70 | 90.17 |
| Page-footer | 76.01 | 75.03 | -0.98 | 93.67 | 93.72 |
| Page-header | 81.03 | 83.50 | +2.47 | 90.19 | 90.36 |
| Picture | 79.94 | 79.63 | -0.31 | 81.52 | 81.41 |
| Section-header | 82.72 | 87.36 | +4.64 | 88.73 | 88.52 |
| Table | 88.11 | 88.14 | +0.03 | 86.75 | 86.58 |
| Text | 91.96 | 93.25 | +1.29 | 91.08 | 90.89 |
| Title | 81.74 | 85.94 | +4.20 | 83.69 | 83.98 |

![curve](D:/DLA/DO-AN-261/methods/method31/report/full_train_curve.png)