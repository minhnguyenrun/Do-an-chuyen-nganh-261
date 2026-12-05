# Method 28 — BookFeat-DINO (LOO Frozen-Backbone Residual-Concat Book-Context Fusion)

## 1. Ý tưởng cốt lõi (Kế thừa trực tiếp Method 10 & Method 11 lên nền `DINO+M2Doc`)
- Tái sử dụng cache memmap LOO feature map đa tỷ lệ toàn sách (`C:/doclaynet_cache/method10/full_book_ctx_{split}.npy`, ~0 MB RAM) từ Method 10/11.
- Ghép `[page_feat (256), book_ctx (256)] → 512` qua khối **Zero-Init Residual-Concat (`Conv1×1 → GN → SiLU → Conv3×3 → GN → SiLU → Conv1×1(0)`)** ngay trước DINO Encoder trên cả 4 tầng Neck `P3–P6`, kèm **Context Dropout (0.1)** khi huấn luyện để chống học vẹt theo cuốn sách.
- **Lỗi mục tiêu**: Mang khả năng học bối cảnh cột/lề toàn sách và giảm `Merge` sâu của Method 10/11 lên nền `DINO+M2Doc`.

## 2. Cách triển khai & Huấn luyện
```bash
python methods/dino_common/full_train.py --method method28 --train-subset 700
python methods/method28/run_inference.py --split test
python scripts/evaluate_predictions.py --method method28 --split test --loose --plot
```

## Trọng số đã huấn luyện

- **Google Drive:** _(chưa có link — upload thư mục `outputs/weights_upload_m26_31/` lên Drive rồi điền vào đây)_ — file `method28_bookfeat_dino_best.pth` (~916 MB), đặt vào `methods/method28/weights/best.pth`.
- **Kết quả DocLayNet TEST (4,999 trang):** mAP 85.13 (+1.78 so với DINO+M2Doc 83.35), AP95 45.70, AP small 68.27, Strict F1 89.71, Merge 3.92%.
- Suy luận thô, không hậu xử lý. Cần memmap đặc trưng sách `C:/doclaynet_cache/method10/full_book_ctx_test.npy` (+ index) — không đưa lên Drive (804 MB), dựng lại bằng `build_book_feat_cache.py` (~10 phút, cần `test_book_meta.json` trong `book_context_cache/` trên Drive). Thiếu memmap thì ngữ cảnh sách = 0 và kết quả sẽ khác.
- Huấn luyện: 700 trang train; khác các method 26–31 còn lại, checkpoint được chọn là `ep1_q2` (700 trang) trên 300 trang valid.
- Đặc trưng sách = trung bình feature backbone heron RT-DETRv2 (đóng băng) trên các trang của cùng sách, gồm cả trang hiện tại (thiết kế của Method 10; chỉ là đặc trưng ảnh, không dùng nhãn).
- Cách huấn luyện, SHA256, dữ liệu ngữ cảnh sách và bảng so sánh: xem [methods/dino_common/README.md](../dino_common/README.md#trọng-số-đã-huấn-luyện--kết-quả-doclaynet-test-method-2631) và [results_m26_31.md](../dino_common/results_m26_31.md).

```bash
python methods/dino_common/build_book_feat_cache.py --splits test
python methods/dino_common/full_train.py --method method28 --eval-only --resume --train-subset 700   # chấm lại test
```

