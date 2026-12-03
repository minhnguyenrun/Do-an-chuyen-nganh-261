# method17 — full-data fine-tuning results

Config: 1 pass over 1400 stratified train pages {'financial_reports': 456, 'government_tenders': 76, 'laws_and_regulations': 217, 'manuals': 290, 'patents': 114, 'scientific_articles': 247}, batch 1x8 (grad-accum), img 1025, backbone frozen, lr transformer/new = 1e-05/0.0002, selected checkpoint: ep1_q1, cell-snap at inference. Train time 24.4 min, total 66.3 min.

## Valid subset (300 pages, checkpoint selection)
| Checkpoint | samples seen | mAP | AP50 | AP75 | Strict F1 | Merge rate |
|---|---:|---:|---:|---:|---:|---:|
| DINO+M2Doc (baseline) | 0 | 85.76 | 94.33 | 93.01 | 90.86 | 3.00% |
| ep1_q1 | 700 | 87.32 | 94.23 | 92.86 | 91.41 | 2.96% |
| ep1_q2 | 1,400 | 86.78 | 94.10 | 92.66 | 91.43 | 3.29% |
| best+cellsnap | 0 | 92.24 | 94.23 | 92.90 | 91.38 | 3.00% |

## Full TEST (4999 pages)
| Metric | DINO+M2Doc (pretrained) | method17 | Δ |
|---|---:|---:|---:|
| mAP@[.5:.95] | 83.35 | 91.41 | +8.06 |
| AP50 | 93.62 | 93.70 | +0.08 |
| AP75 | 91.98 | 92.20 | +0.22 |
| AP95 | 33.63 | 84.19 | +50.55 |
| AP small | 65.16 | 77.48 | +12.32 |
| Strict micro-F1 | 89.83 | 89.91 | +0.08 |
| Strict macro-F1 | 88.16 | 88.19 | +0.03 |
| Loose micro-F1 | 92.02 | 92.07 | +0.06 |
| Merge GT rate ↓ | 4.05 | 3.99 | -0.06 |
| Split GT rate ↓ | 0.38 | 0.37 | -0.00 |
| Missed rate ↓ | 0.91 | 1.00 | +0.09 |
| Perfect-page rate | 43.29 | 42.85 | -0.44 |

### Per-class (TEST)
| Class | AP base | AP method | Δ AP | F1 base | F1 method |
|---|---:|---:|---:|---:|---:|
| Caption | 81.30 | 91.15 | +9.85 | 83.12 | 84.09 |
| Footnote | 76.15 | 89.83 | +13.68 | 87.52 | 87.62 |
| Formula | 89.60 | 91.49 | +1.90 | 93.82 | 93.66 |
| List-item | 88.25 | 95.49 | +7.24 | 89.70 | 90.00 |
| Page-footer | 76.01 | 96.47 | +20.46 | 93.67 | 93.30 |
| Page-header | 81.03 | 95.44 | +14.40 | 90.19 | 90.39 |
| Picture | 79.94 | 79.72 | -0.22 | 81.52 | 81.33 |
| Section-header | 82.72 | 94.21 | +11.49 | 88.73 | 88.34 |
| Table | 88.11 | 88.01 | -0.10 | 86.75 | 86.85 |
| Text | 91.96 | 95.06 | +3.11 | 91.08 | 91.27 |
| Title | 81.74 | 88.60 | +6.87 | 83.69 | 83.24 |

![curve](D:/DLA/DO-AN-261/methods/method17/report/full_train_curve.png)