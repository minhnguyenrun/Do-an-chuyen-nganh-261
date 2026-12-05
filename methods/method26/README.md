# Method 26 — BookMap-DINO (LOO Spatial Book-Prior Heatmap Sidecar)

## 1. Ý tưởng cốt lõi (Book-Context trên nền `DINO+M2Doc` — Zero-Leakage Leave-One-Out)
Chuyển giao trực tiếp kỹ thuật **22-Channel Spatial Book Sidecar** đã giúp **Method 8 & Method 9** tăng mạnh trên RT-DETR/YOLO lên nền `DINO_w_M2Doc`:
- Từ dự đoán thô trên **các trang khác trong cùng cuốn sách** (loại trừ hoàn toàn trang hiện tại — Leave-One-Out), dựng **22-ch Book Prior Heatmap `[22, 80, 80]`** gồm 11 kênh mật độ trung bình toàn sách và 11 kênh làm sắc vùng lặp cố định (như `Page-header`, `Page-footer`, lề cột).
- Đưa qua `BookHeatmapSidecarCNN` và hòa trộn **Zero-Gated** (`book_map_gates = 0`) vào cả 4 tầng Neck `P3–P6` của DINO → bước 0 khớp 100% `dino_m2doc_r50.pth`.
- **Lỗi mục tiêu**: Khử nhầm lẫn `Page-header ↔ Section-header`, `Page-footer ↔ Text/Footnote` và giảm `Merge GT rate`.

## 2. Cách triển khai & Huấn luyện
```bash
python methods/dino_common/full_train.py --method method26 --train-subset 700
python methods/method26/run_inference.py --split test
python scripts/evaluate_predictions.py --method method26 --split test --loose --plot
```

## Trọng số đã huấn luyện

- **Google Drive:** _(chưa có link — upload thư mục `outputs/weights_upload_m26_31/` lên Drive rồi điền vào đây)_ — file `method26_bookmap_dino_best.pth` (~915 MB), đặt vào `methods/method26/weights/best.pth`.
- **Kết quả DocLayNet TEST (4,999 trang):** mAP 85.52 (+2.17 so với DINO+M2Doc 83.35), AP95 46.75, Strict F1 89.71, Merge 3.80%.
- Suy luận thô, không hậu xử lý; cần `base_preds_test.pt` + `test_book_meta.json` (thư mục `book_context_cache/`).
- Cách huấn luyện, SHA256, dữ liệu ngữ cảnh sách và bảng so sánh: xem [methods/dino_common/README.md](../dino_common/README.md#trọng-số-đã-huấn-luyện--kết-quả-doclaynet-test-method-2631) và [results_m26_31.md](../dino_common/results_m26_31.md).

```bash
python methods/dino_common/full_train.py --method method26 --eval-only --resume --train-subset 700   # chấm lại test
```

