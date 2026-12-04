# method25 — full-data fine-tuning results

Config: 1 pass over 1400 stratified train pages {'financial_reports': 456, 'government_tenders': 76, 'laws_and_regulations': 217, 'manuals': 290, 'patents': 114, 'scientific_articles': 247}, batch 1x8 (grad-accum), img 1025, backbone frozen, lr transformer/new = 1e-05/0.0002, selected checkpoint: ep1_q1. Train time 23.9 min, total 63.2 min.

## Valid subset (300 pages, checkpoint selection)
| Checkpoint | samples seen | mAP | AP50 | AP75 | Strict F1 | Merge rate |
|---|---:|---:|---:|---:|---:|---:|
| DINO+M2Doc (baseline) | 0 | 85.76 | 94.33 | 93.01 | 90.86 | 3.00% |
| ep1_q1 | 700 | 87.06 | 94.16 | 92.66 | 91.45 | 3.11% |
| ep1_q2 | 1,400 | 86.55 | 94.07 | 92.64 | 91.56 | 3.29% |

## Full TEST (4999 pages)
| Metric | DINO+M2Doc (pretrained) | method25 | Δ |
|---|---:|---:|---:|
| mAP@[.5:.95] | 83.35 | 84.84 | +1.49 |
| AP50 | 93.62 | 93.68 | +0.06 |
| AP75 | 91.98 | 91.88 | -0.10 |
| AP95 | 33.63 | 44.08 | +10.45 |
| AP small | 65.16 | 64.79 | -0.36 |
| Strict micro-F1 | 89.83 | 89.88 | +0.05 |
| Strict macro-F1 | 88.16 | 88.16 | -0.01 |
| Loose micro-F1 | 92.02 | 92.04 | +0.02 |
| Merge GT rate ↓ | 4.05 | 4.08 | +0.03 |
| Split GT rate ↓ | 0.38 | 0.36 | -0.02 |
| Missed rate ↓ | 0.91 | 0.96 | +0.05 |
| Perfect-page rate | 43.29 | 42.85 | -0.44 |

### Per-class (TEST)
| Class | AP base | AP method | Δ AP | F1 base | F1 method |
|---|---:|---:|---:|---:|---:|
| Caption | 81.30 | 83.65 | +2.35 | 83.12 | 84.39 |
| Footnote | 76.15 | 77.25 | +1.10 | 87.52 | 87.53 |
| Formula | 89.60 | 91.27 | +1.67 | 93.82 | 93.49 |
| List-item | 88.25 | 90.43 | +2.18 | 89.70 | 89.87 |
| Page-footer | 76.01 | 73.87 | -2.14 | 93.67 | 93.02 |
| Page-header | 81.03 | 84.50 | +3.47 | 90.19 | 90.33 |
| Picture | 79.94 | 79.70 | -0.24 | 81.52 | 81.08 |
| Section-header | 82.72 | 85.53 | +2.80 | 88.73 | 88.55 |
| Table | 88.11 | 87.99 | -0.13 | 86.75 | 86.75 |
| Text | 91.96 | 92.83 | +0.88 | 91.08 | 91.26 |
| Title | 81.74 | 86.24 | +4.50 | 83.69 | 83.43 |

![curve](D:/DLA/DO-AN-261/methods/method25/report/full_train_curve.png)