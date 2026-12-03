# method15 — full-data fine-tuning results

Config: 1 pass over 1400 stratified train pages {'financial_reports': 456, 'government_tenders': 76, 'laws_and_regulations': 217, 'manuals': 290, 'patents': 114, 'scientific_articles': 247}, batch 1x8 (grad-accum), img 1025, backbone frozen, lr transformer/new = 1e-05/0.0002, selected checkpoint: ep1_q1. Train time 32.4 min, total 79.2 min.

## Valid subset (300 pages, checkpoint selection)
| Checkpoint | samples seen | mAP | AP50 | AP75 | Strict F1 | Merge rate |
|---|---:|---:|---:|---:|---:|---:|
| DINO+M2Doc (baseline) | 0 | 85.76 | 94.33 | 93.01 | 90.86 | 3.00% |
| ep1_q1 | 700 | 87.09 | 94.14 | 92.65 | 91.42 | 3.07% |
| ep1_q2 | 1,400 | 86.68 | 94.12 | 92.68 | 91.38 | 3.22% |

## Full TEST (4999 pages)
| Metric | DINO+M2Doc (pretrained) | method15 | Δ |
|---|---:|---:|---:|
| mAP@[.5:.95] | 83.35 | 84.94 | +1.59 |
| AP50 | 93.62 | 93.69 | +0.07 |
| AP75 | 91.98 | 91.86 | -0.11 |
| AP95 | 33.63 | 44.47 | +10.84 |
| AP small | 65.16 | 65.05 | -0.11 |
| Strict micro-F1 | 89.83 | 89.91 | +0.09 |
| Strict macro-F1 | 88.16 | 88.17 | +0.01 |
| Loose micro-F1 | 92.02 | 92.09 | +0.07 |
| Merge GT rate ↓ | 4.05 | 4.11 | +0.06 |
| Split GT rate ↓ | 0.38 | 0.36 | -0.02 |
| Missed rate ↓ | 0.91 | 0.95 | +0.04 |
| Perfect-page rate | 43.29 | 43.05 | -0.24 |

### Per-class (TEST)
| Class | AP base | AP method | Δ AP | F1 base | F1 method |
|---|---:|---:|---:|---:|---:|
| Caption | 81.30 | 83.69 | +2.39 | 83.12 | 84.34 |
| Footnote | 76.15 | 77.25 | +1.10 | 87.52 | 87.30 |
| Formula | 89.60 | 91.44 | +1.84 | 93.82 | 93.62 |
| List-item | 88.25 | 90.49 | +2.24 | 89.70 | 89.93 |
| Page-footer | 76.01 | 73.96 | -2.04 | 93.67 | 93.08 |
| Page-header | 81.03 | 84.84 | +3.81 | 90.19 | 90.43 |
| Picture | 79.94 | 79.80 | -0.14 | 81.52 | 81.55 |
| Section-header | 82.72 | 85.86 | +3.14 | 88.73 | 88.42 |
| Table | 88.11 | 88.01 | -0.10 | 86.75 | 86.70 |
| Text | 91.96 | 92.89 | +0.93 | 91.08 | 91.28 |
| Title | 81.74 | 86.09 | +4.36 | 83.69 | 83.19 |

![curve](D:/DLA/DO-AN-261/methods/method15/report/full_train_curve.png)