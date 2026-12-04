# method20 — full-data fine-tuning results

Config: 1 pass over 1400 stratified train pages {'financial_reports': 456, 'government_tenders': 76, 'laws_and_regulations': 217, 'manuals': 290, 'patents': 114, 'scientific_articles': 247}, batch 1x8 (grad-accum), img 1025, backbone frozen, lr transformer/new = 1e-05/0.0002, selected checkpoint: ep1_q1. Train time 25.4 min, total 67.3 min.

## Valid subset (300 pages, checkpoint selection)
| Checkpoint | samples seen | mAP | AP50 | AP75 | Strict F1 | Merge rate |
|---|---:|---:|---:|---:|---:|---:|
| DINO+M2Doc (baseline) | 0 | 85.76 | 94.33 | 93.01 | 90.86 | 3.00% |
| ep1_q1 | 700 | 87.37 | 94.25 | 92.88 | 91.34 | 2.80% |
| ep1_q2 | 1,400 | 86.93 | 94.10 | 92.68 | 91.43 | 3.20% |

## Full TEST (4999 pages)
| Metric | DINO+M2Doc (pretrained) | method20 | Δ |
|---|---:|---:|---:|
| mAP@[.5:.95] | 83.35 | 85.13 | +1.78 |
| AP50 | 93.62 | 93.72 | +0.09 |
| AP75 | 91.98 | 92.01 | +0.04 |
| AP95 | 33.63 | 44.13 | +10.49 |
| AP small | 65.16 | 65.92 | +0.77 |
| Strict micro-F1 | 89.83 | 89.89 | +0.06 |
| Strict macro-F1 | 88.16 | 88.34 | +0.18 |
| Loose micro-F1 | 92.02 | 92.03 | +0.02 |
| Merge GT rate ↓ | 4.05 | 3.99 | -0.05 |
| Split GT rate ↓ | 0.38 | 0.38 | +0.01 |
| Missed rate ↓ | 0.91 | 1.06 | +0.14 |
| Perfect-page rate | 43.29 | 42.85 | -0.44 |

### Per-class (TEST)
| Class | AP base | AP method | Δ AP | F1 base | F1 method |
|---|---:|---:|---:|---:|---:|
| Caption | 81.30 | 83.75 | +2.44 | 83.12 | 84.31 |
| Footnote | 76.15 | 77.37 | +1.22 | 87.52 | 87.85 |
| Formula | 89.60 | 91.39 | +1.80 | 93.82 | 94.21 |
| List-item | 88.25 | 90.61 | +2.36 | 89.70 | 89.94 |
| Page-footer | 76.01 | 75.20 | -0.81 | 93.67 | 93.18 |
| Page-header | 81.03 | 84.90 | +3.87 | 90.19 | 90.41 |
| Picture | 79.94 | 79.93 | -0.01 | 81.52 | 81.85 |
| Section-header | 82.72 | 86.13 | +3.41 | 88.73 | 88.41 |
| Table | 88.11 | 87.90 | -0.21 | 86.75 | 86.80 |
| Text | 91.96 | 92.96 | +1.00 | 91.08 | 91.11 |
| Title | 81.74 | 86.27 | +4.54 | 83.69 | 83.65 |

![curve](D:/DLA/DO-AN-261/methods/method20/report/full_train_curve.png)