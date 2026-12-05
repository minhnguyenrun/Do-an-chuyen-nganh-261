# method28 — full-data fine-tuning results

Config: 1 pass over 700 stratified train pages {'financial_reports': 228, 'government_tenders': 38, 'laws_and_regulations': 109, 'manuals': 145, 'patents': 57, 'scientific_articles': 123}, batch 1x8 (grad-accum), img 1025, backbone frozen, lr transformer/new = 1e-05/0.0002, selected checkpoint: ep1_q2. Train time 15.4 min, total 57.4 min.

## Valid subset (300 pages, checkpoint selection)
| Checkpoint | samples seen | mAP | AP50 | AP75 | Strict F1 | Merge rate |
|---|---:|---:|---:|---:|---:|---:|
| DINO+M2Doc (baseline) | 0 | 85.76 | 94.33 | 93.01 | 90.86 | 3.00% |
| ep1_q1 | 350 | 87.02 | 94.10 | 92.49 | 90.55 | 3.40% |
| ep1_q2 | 700 | 87.56 | 94.32 | 92.83 | 91.10 | 3.85% |

## Full TEST (4999 pages)
| Metric | DINO+M2Doc (pretrained) | method28 | Δ |
|---|---:|---:|---:|
| mAP@[.5:.95] | 83.35 | 85.13 | +1.78 |
| AP50 | 93.62 | 93.64 | +0.01 |
| AP75 | 91.98 | 91.78 | -0.20 |
| AP95 | 33.63 | 45.70 | +12.07 |
| AP small | 65.16 | 68.27 | +3.12 |
| Strict micro-F1 | 89.83 | 89.71 | -0.12 |
| Strict macro-F1 | 88.16 | 87.99 | -0.17 |
| Loose micro-F1 | 92.02 | 91.96 | -0.05 |
| Merge GT rate ↓ | 4.05 | 3.92 | -0.12 |
| Split GT rate ↓ | 0.38 | 0.39 | +0.02 |
| Missed rate ↓ | 0.91 | 0.92 | +0.01 |
| Perfect-page rate | 43.29 | 42.75 | -0.54 |

### Per-class (TEST)
| Class | AP base | AP method | Δ AP | F1 base | F1 method |
|---|---:|---:|---:|---:|---:|
| Caption | 81.30 | 83.91 | +2.61 | 83.12 | 83.41 |
| Footnote | 76.15 | 79.37 | +3.22 | 87.52 | 87.17 |
| Formula | 89.60 | 91.91 | +2.31 | 93.82 | 93.55 |
| List-item | 88.25 | 91.17 | +2.93 | 89.70 | 90.07 |
| Page-footer | 76.01 | 72.39 | -3.62 | 93.67 | 93.44 |
| Page-header | 81.03 | 84.92 | +3.89 | 90.19 | 90.10 |
| Picture | 79.94 | 79.48 | -0.46 | 81.52 | 80.61 |
| Section-header | 82.72 | 86.27 | +3.55 | 88.73 | 88.82 |
| Table | 88.11 | 88.24 | +0.12 | 86.75 | 86.64 |
| Text | 91.96 | 93.04 | +1.08 | 91.08 | 90.83 |
| Title | 81.74 | 85.69 | +3.95 | 83.69 | 83.31 |

![curve](D:/DLA/DO-AN-261/methods/method28/report/full_train_curve.png)