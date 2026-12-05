# method27 — full-data fine-tuning results

Config: 1 pass over 700 stratified train pages {'financial_reports': 228, 'government_tenders': 38, 'laws_and_regulations': 109, 'manuals': 145, 'patents': 57, 'scientific_articles': 123}, batch 1x8 (grad-accum), img 1025, backbone frozen, lr transformer/new = 1e-05/0.0002, selected checkpoint: ep1_q1. Train time 14.2 min, total 39.7 min.

## Valid subset (300 pages, checkpoint selection)
| Checkpoint | samples seen | mAP | AP50 | AP75 | Strict F1 | Merge rate |
|---|---:|---:|---:|---:|---:|---:|
| DINO+M2Doc (baseline) | 0 | 85.76 | 94.33 | 93.01 | 90.86 | 3.00% |
| ep1_q1 | 350 | 87.37 | 94.13 | 92.75 | 91.02 | 3.13% |
| ep1_q2 | 700 | 87.14 | 94.07 | 92.67 | 90.99 | 3.18% |

## Full TEST (4999 pages)
| Metric | DINO+M2Doc (pretrained) | method27 | Δ |
|---|---:|---:|---:|
| mAP@[.5:.95] | 83.35 | 85.19 | +1.84 |
| AP50 | 93.62 | 93.73 | +0.10 |
| AP75 | 91.98 | 91.72 | -0.25 |
| AP95 | 33.63 | 45.36 | +11.73 |
| AP small | 65.16 | 67.68 | +2.52 |
| Strict micro-F1 | 89.83 | 89.76 | -0.06 |
| Strict macro-F1 | 88.16 | 88.08 | -0.08 |
| Loose micro-F1 | 92.02 | 91.99 | -0.02 |
| Merge GT rate ↓ | 4.05 | 3.86 | -0.19 |
| Split GT rate ↓ | 0.38 | 0.39 | +0.01 |
| Missed rate ↓ | 0.91 | 0.88 | -0.03 |
| Perfect-page rate | 43.29 | 43.07 | -0.22 |

### Per-class (TEST)
| Class | AP base | AP method | Δ AP | F1 base | F1 method |
|---|---:|---:|---:|---:|---:|
| Caption | 81.30 | 84.37 | +3.07 | 83.12 | 83.00 |
| Footnote | 76.15 | 79.11 | +2.96 | 87.52 | 87.62 |
| Formula | 89.60 | 91.54 | +1.94 | 93.82 | 93.56 |
| List-item | 88.25 | 91.40 | +3.15 | 89.70 | 90.02 |
| Page-footer | 76.01 | 74.04 | -1.97 | 93.67 | 93.44 |
| Page-header | 81.03 | 83.11 | +2.08 | 90.19 | 90.28 |
| Picture | 79.94 | 79.62 | -0.32 | 81.52 | 80.72 |
| Section-header | 82.72 | 86.67 | +3.95 | 88.73 | 88.61 |
| Table | 88.11 | 88.19 | +0.08 | 86.75 | 86.74 |
| Text | 91.96 | 93.14 | +1.18 | 91.08 | 91.01 |
| Title | 81.74 | 85.85 | +4.11 | 83.69 | 83.94 |

![curve](D:/DLA/DO-AN-261/methods/method27/report/full_train_curve.png)