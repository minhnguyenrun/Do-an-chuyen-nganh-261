# Overall Max-Setting Benchmark Suite (DocLayNet TEST — 4,999 trang)

Thư mục này đánh giá lại toàn bộ các mô hình & phương pháp trong đồ án ở **cấu hình tối đa (Max Setting)** trên cùng tập **DocLayNet TEST (4,999 trang, 66,531 GT boxes)** với đầy đủ mọi tiêu chí từ `src/common/metrics.py` và `scripts/evaluate_predictions.py` (không đo thời gian — đo độc lập sau).

## Danh sách 15 mô hình & Cấu hình Max Setting

| Model | Cấu hình Max Setting |
| :--- | :--- |
| `dino_m2doc` + `method15–19` | 1025px + full OCR/mBERT, score ≥ 0.001 (COCO) / ≥ 0.30 (F1/EA), M16+NMS 0.5, M17+cell-snap, M18 `resnet50_p2dec`, M19 `with_geo_bias` |
| `docling` | Flagship `docling-project/docling-layout-heron-101` (RT-DETRv2-R101), top-100 score ≥ 0.001 / ≥ 0.30 |
| `paddleocr_vl` | `PP-DocLayoutV2` (layout stage của PaddleOCR-VL), `threshold=0.01`, `layout_nms=True`, mapping v2 |
| `m2doc` | `cascade_mask_rcnn_m2doc_r50.pth`, full OCR/mBERT, `score_thr=0.001`, top-100 / ≥ 0.30 |
| `method1` | `yolov8n_doclaynet_10k_best.pt` + `pipeline_b_transformer_10k_best.pth`, `conf=0.001`, `iou_nms=0.60` |
| `method8` | `method8_best.pth` (15 epochs) + 22ch book heatmaps, top-100 score ≥ 0.001 / ≥ 0.30 |
| `method9` | `yolo26_sidecar_best.pt` + 22ch LOO book templates, `conf=0.001`, `iou=0.65`, top-100 |
| `method10` | `best_full_method10.pt` + LOO Frozen-Backbone Book Context, top-100 score ≥ 0.001 / ≥ 0.30 |
| `method11` | `best_full_method11.pt` + Residual-Concat Book Context, top-100 score ≥ 0.001 / ≥ 0.30 |
| `method12_s02` | `best_stage02.pt` (YOLO26 + 19ch Early + Late Anchor), `conf=0.001`, `iou=0.65`, top-100 |

## Cách chạy
```bash
python benchmarks/overall_max_eval/run_all_benchmarks.py
python benchmarks/overall_max_eval/build_overall_notebook.py
```
