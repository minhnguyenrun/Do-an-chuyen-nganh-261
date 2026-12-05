# Method 27 — BookProto-DINO (Cross-Page 11-Class Style Prototype Cross-Attention)

## 1. Ý tưởng cốt lõi (Book-Context siêu nhẹ ~11 KB/sách — Zero-Leakage LOO)
Lấy cảm hứng từ **Comp-HRDoc / DocHieNet (2024–2025)** và **Prototype Memory Banks**:
- Thay vì cộng trung bình feature map 2D dễ bị nhòe khi các trang có bố cục khác nhau, trích xuất **11 vector nguyên mẫu phong cách (11-Class Book Style Prototypes)** `[11, 16]` từ các trang khác cùng cuốn sách (Leave-One-Out): tần suất xuất hiện, độ tin cậy, phân bố vị trí `(cx, cy ± std)`, kích thước `(w, h ± std)`, tỷ lệ vùng đầu/cuối trang và tỷ lệ cùng tính chẵn/lẻ.
- Kết hợp với 11 class prototype embeddings học được thành `[B, 11, 256]`, rồi chèn **Zero-Gated Prototype Cross-Attention** (`BookPrototypeCrossAttention`) ngay sau tầng Decoder cuối của DINO.
- **Lỗi mục tiêu**: Giảm nhầm nhãn cặp lớp phụ thuộc phong cách nội sách (`Text ↔ List-item`, `Caption ↔ Text`, `Section-header ↔ Page-header`).

## 2. Cách triển khai & Huấn luyện
```bash
python methods/dino_common/full_train.py --method method27 --train-subset 700
python methods/method27/run_inference.py --split test
python scripts/evaluate_predictions.py --method method27 --split test --loose --plot
```

## Trọng số đã huấn luyện

- **Google Drive:** _(chưa có link — upload thư mục `outputs/weights_upload_m26_31/` lên Drive rồi điền vào đây)_ — file `method27_bookproto_dino_best.pth` (~905 MB), đặt vào `methods/method27/weights/best.pth`.
- **Kết quả DocLayNet TEST (4,999 trang):** mAP 85.19 (+1.84), AP95 45.36, Strict F1 89.76, Merge 3.86%.
- Suy luận thô, không hậu xử lý; cần `base_preds_test.pt` + `test_book_meta.json` (thư mục `book_context_cache/`).
- Cách huấn luyện, SHA256, dữ liệu ngữ cảnh sách và bảng so sánh: xem [methods/dino_common/README.md](../dino_common/README.md#trọng-số-đã-huấn-luyện--kết-quả-doclaynet-test-method-2631) và [results_m26_31.md](../dino_common/results_m26_31.md).

```bash
python methods/dino_common/full_train.py --method method27 --eval-only --resume --train-subset 700   # chấm lại test
```

