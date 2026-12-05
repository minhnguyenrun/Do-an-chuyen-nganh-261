# method30 — full-data fine-tuning results

Config: 1 pass over 700 stratified train pages {'financial_reports': 228, 'government_tenders': 38, 'laws_and_regulations': 109, 'manuals': 145, 'patents': 57, 'scientific_articles': 123}, batch 1x8 (grad-accum), img 1025, backbone frozen, lr transformer/new = 1e-05/0.0002, selected checkpoint: ep1_q1, cell-snap at inference. Train time 15.7 min, total 58.6 min.

## Valid subset (300 pages, checkpoint selection)
| Checkpoint | samples seen | mAP | AP50 | AP75 | Strict F1 | Merge rate |
|---|---:|---:|---:|---:|---:|---:|
| DINO+M2Doc (baseline) | 0 | 85.76 | 94.33 | 93.01 | 90.86 | 3.00% |
| ep1_q1 | 350 | 87.38 | 94.19 | 92.86 | 90.97 | 2.91% |
| ep1_q2 | 700 | 87.04 | 94.16 | 92.78 | 90.94 | 3.13% |
| best+cellsnap | 0 | 92.20 | 94.23 | 92.88 | 90.97 | 2.91% |

## Full TEST (4999 pages)
| Metric | DINO+M2Doc (pretrained) | method30 | Δ |
|---|---:|---:|---:|
| mAP@[.5:.95] | 83.35 | 91.45 | +8.11 |
| AP50 | 93.62 | 93.76 | +0.14 |
| AP75 | 91.98 | 92.14 | +0.17 |
| AP95 | 33.63 | 84.31 | +50.68 |
| AP small | 65.16 | 79.72 | +14.56 |
| Strict micro-F1 | 89.83 | 89.73 | -0.10 |
| Strict macro-F1 | 88.16 | 88.00 | -0.16 |
| Loose micro-F1 | 92.02 | 91.98 | -0.04 |
| Merge GT rate ↓ | 4.05 | 3.84 | -0.20 |
| Split GT rate ↓ | 0.38 | 0.39 | +0.01 |
| Missed rate ↓ | 0.91 | 0.91 | +0.00 |
| Perfect-page rate | 43.29 | 42.99 | -0.30 |

### Per-class (TEST)
| Class | AP base | AP method | Δ AP | F1 base | F1 method |
|---|---:|---:|---:|---:|---:|
| Caption | 81.30 | 91.10 | +9.79 | 83.12 | 83.03 |
| Footnote | 76.15 | 90.03 | +13.88 | 87.52 | 87.35 |
| Formula | 89.60 | 91.60 | +2.01 | 93.82 | 93.58 |
| List-item | 88.25 | 95.59 | +7.34 | 89.70 | 89.95 |
| Page-footer | 76.01 | 96.53 | +20.52 | 93.67 | 93.38 |
| Page-header | 81.03 | 95.16 | +14.13 | 90.19 | 90.04 |
| Picture | 79.94 | 79.64 | -0.30 | 81.52 | 81.06 |
| Section-header | 82.72 | 94.36 | +11.64 | 88.73 | 88.62 |
| Table | 88.11 | 88.25 | +0.13 | 86.75 | 86.52 |
| Text | 91.96 | 95.08 | +3.12 | 91.08 | 90.96 |
| Title | 81.74 | 88.64 | +6.90 | 83.69 | 83.45 |

![curve](D:/DLA/DO-AN-261/methods/method30/report/full_train_curve.png)