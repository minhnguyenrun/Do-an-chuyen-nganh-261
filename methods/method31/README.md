# Method 31 — BookConsist-DINO (Neighbor-Page Window Attention + Cross-Page Consistency + D-FINE)

## Ý tưởng cốt lõi
Method tổng hợp **flagship Book-Context** trên nền `DINO+M2Doc`:
1. **D-FINE Sub-Pixel Localization** (Method 20, FDR + GO-LSD 4-scale): tinh chỉnh biên chính xác mức sub-pixel cho các khối mảnh (`Page-header`, `Page-footer`, `Footnote`, `Caption`), **0 ms overhead** khi inference.
2. **Zero-Gated Neighbor-Page Window Cross-Attention**: mỗi decoder query ở tầng cuối cross-attend tới tập token láng giềng `t±1, t±2` trong cùng cuốn sách (`[K, 18]` gồm tọa độ, confidence, độ lệch trang tương đối, cờ chẵn/lẻ `same_parity`, one-hot 11 lớp).
3. **Cross-Page Consistency Loss (`loss_book_consist`)**: lấy mẫu bản đồ prior láng giềng có trọng số chẵn/lẻ tại tâm box dự đoán và ràng buộc nhẹ tính nhất quán nhãn cho các lớp template lặp lại (`Page-header`, `Page-footer`, `Footnote`, `Title`, `Section-header`) khi prior láng giềng ≥ 0.70. **0 ms overhead** khi inference.
- Đảm bảo **Zero-Leakage LOO** và **Step-0 Zero-Init Neutral**.

## Chạy huấn luyện & đánh giá
```powershell
python methods/dino_common/full_train.py --method method31
```

## Trọng số đã huấn luyện

- **Google Drive:** _(chưa có link — upload thư mục `outputs/weights_upload_m26_31/` lên Drive rồi điền vào đây)_ — file `method31_bookconsist_dino_best.pth` (~907 MB), đặt vào `methods/method31/weights/best.pth`.
- **Kết quả DocLayNet TEST (4,999 trang):** mAP 85.43 (+2.09 so với DINO+M2Doc 83.35), AP95 46.00, Strict F1 89.80, Strict macro-F1 88.24 (cao nhất nhóm M26–31), Merge 3.86%.
- Suy luận thô, không hậu xử lý; cần `base_preds_test.pt` + `test_book_meta.json` (thư mục `book_context_cache/` trên Drive) để dựng ngữ cảnh trang láng giềng t±1, t±2.
- Huấn luyện: 700 trang train, checkpoint `ep1_q1` (350 trang) chọn trên 300 trang valid.
- Lưu ý: `loss_book_consist` chỉ kích hoạt khi tâm box dự đoán rơi vào vùng prior láng giềng ≥ 0.70; trên 700 trang train, 410 trang có vùng như vậy nhưng chỉ chiếm ~0.06% diện tích trang, nên loss này phần lớn bằng 0 (ngưỡng 0.70 có thể quá chặt).
- Cách huấn luyện, SHA256, dữ liệu ngữ cảnh sách và bảng so sánh: xem [methods/dino_common/README.md](../dino_common/README.md#trọng-số-đã-huấn-luyện--kết-quả-doclaynet-test-method-2631) và [results_m26_31.md](../dino_common/results_m26_31.md).

```bash
python methods/dino_common/full_train.py --method method31 --eval-only --resume --train-subset 700   # chấm lại test
```

