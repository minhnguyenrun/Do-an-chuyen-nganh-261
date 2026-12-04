# method22 — full-data fine-tuning results

Config: 1 pass over 1400 stratified train pages {'financial_reports': 456, 'government_tenders': 76, 'laws_and_regulations': 217, 'manuals': 290, 'patents': 114, 'scientific_articles': 247}, batch 1x8 (grad-accum), img 1025, backbone frozen, lr transformer/new = 1e-05/0.0002, selected checkpoint: ep1_q1, cell-snap at inference. Train time 26.2 min, total 70.7 min.

## Valid subset (300 pages, checkpoint selection)
| Checkpoint | samples seen | mAP | AP50 | AP75 | Strict F1 | Merge rate |
|---|---:|---:|---:|---:|---:|---:|
| DINO+M2Doc (baseline) | 0 | 85.76 | 94.33 | 93.01 | 90.86 | 3.00% |
| ep1_q1 | 700 | 87.28 | 94.16 | 92.76 | 91.14 | 2.98% |
| ep1_q2 | 1,400 | 86.56 | 94.07 | 92.53 | 91.37 | 3.09% |
| best+cellsnap | 0 | 92.16 | 94.18 | 92.77 | 91.14 | 2.98% |

## Full TEST (4999 pages)
| Metric | DINO+M2Doc (pretrained) | method22 | Δ |
|---|---:|---:|---:|
| mAP@[.5:.95] | 83.35 | 91.41 | +8.07 |
| AP50 | 93.62 | 93.71 | +0.08 |
| AP75 | 91.98 | 92.17 | +0.20 |
| AP95 | 33.63 | 84.14 | +50.51 |
| AP small | 65.16 | 77.30 | +12.15 |
| Strict micro-F1 | 89.83 | 89.79 | -0.04 |
| Strict macro-F1 | 88.16 | 88.19 | +0.03 |
| Loose micro-F1 | 92.02 | 91.96 | -0.05 |
| Merge GT rate ↓ | 4.05 | 3.95 | -0.10 |
| Split GT rate ↓ | 0.38 | 0.36 | -0.01 |
| Missed rate ↓ | 0.91 | 0.98 | +0.07 |
| Perfect-page rate | 43.29 | 42.67 | -0.62 |

### Per-class (TEST)
| Class | AP base | AP method | Δ AP | F1 base | F1 method |
|---|---:|---:|---:|---:|---:|
| Caption | 81.30 | 91.18 | +9.88 | 83.12 | 83.93 |
| Footnote | 76.15 | 89.92 | +13.77 | 87.52 | 87.88 |
| Formula | 89.60 | 91.51 | +1.91 | 93.82 | 93.51 |
| List-item | 88.25 | 95.47 | +7.22 | 89.70 | 89.92 |
| Page-footer | 76.01 | 96.24 | +20.24 | 93.67 | 93.00 |
| Page-header | 81.03 | 95.51 | +14.48 | 90.19 | 90.47 |
| Picture | 79.94 | 79.68 | -0.25 | 81.52 | 81.33 |
| Section-header | 82.72 | 94.26 | +11.53 | 88.73 | 88.48 |
| Table | 88.11 | 88.03 | -0.09 | 86.75 | 86.57 |
| Text | 91.96 | 95.06 | +3.10 | 91.08 | 91.03 |
| Title | 81.74 | 88.68 | +6.94 | 83.69 | 83.99 |

![curve](D:/DLA/DO-AN-261/methods/method22/report/full_train_curve.png)