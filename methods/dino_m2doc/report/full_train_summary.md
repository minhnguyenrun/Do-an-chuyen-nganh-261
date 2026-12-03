# dino_m2doc — full-data fine-tuning results

Config: 1 pass over ? stratified train pages {}, batch 1x8 (grad-accum), img 1025, backbone frozen, lr transformer/new = 1e-05/0.0002, selected checkpoint: None. Train time None min, total 122.7 min.

## Valid subset (300 pages, checkpoint selection)
| Checkpoint | samples seen | mAP | AP50 | AP75 | Strict F1 | Merge rate |
|---|---:|---:|---:|---:|---:|---:|
| DINO+M2Doc (baseline) | 0 | 85.76 | 94.33 | 93.01 | 90.86 | 3.00% |
| pretrained | 0 | 85.76 | 94.33 | 93.01 | 90.86 | 3.00% |

## Full TEST (4999 pages)
| Metric | DINO+M2Doc (pretrained) | dino_m2doc | Δ |
|---|---:|---:|---:|
| mAP@[.5:.95] | 83.35 | 83.35 | +0.00 |
| AP50 | 93.62 | 93.62 | +0.00 |
| AP75 | 91.98 | 91.98 | +0.00 |
| AP95 | 33.63 | 33.63 | +0.00 |
| AP small | 65.16 | 65.16 | +0.00 |
| Strict micro-F1 | 89.83 | 89.83 | +0.00 |
| Strict macro-F1 | 88.16 | 88.16 | +0.00 |
| Loose micro-F1 | 92.02 | 92.02 | +0.00 |
| Merge GT rate ↓ | 4.05 | 4.05 | +0.00 |
| Split GT rate ↓ | 0.38 | 0.38 | +0.00 |
| Missed rate ↓ | 0.91 | 0.91 | +0.00 |
| Perfect-page rate | 43.29 | 43.29 | +0.00 |

### Per-class (TEST)
| Class | AP base | AP method | Δ AP | F1 base | F1 method |
|---|---:|---:|---:|---:|---:|
| Caption | 81.30 | 81.30 | +0.00 | 83.12 | 83.12 |
| Footnote | 76.15 | 76.15 | +0.00 | 87.52 | 87.52 |
| Formula | 89.60 | 89.60 | +0.00 | 93.82 | 93.82 |
| List-item | 88.25 | 88.25 | +0.00 | 89.70 | 89.70 |
| Page-footer | 76.01 | 76.01 | +0.00 | 93.67 | 93.67 |
| Page-header | 81.03 | 81.03 | +0.00 | 90.19 | 90.19 |
| Picture | 79.94 | 79.94 | +0.00 | 81.52 | 81.52 |
| Section-header | 82.72 | 82.72 | +0.00 | 88.73 | 88.73 |
| Table | 88.11 | 88.11 | +0.00 | 86.75 | 86.75 |
| Text | 91.96 | 91.96 | +0.00 | 91.08 | 91.08 |
| Title | 81.74 | 81.74 | +0.00 | 83.69 | 83.69 |

![curve](D:/DLA/DO-AN-261/methods/dino_m2doc/report/full_train_curve.png)