# Method 30 — BookTypo-DINO (Book-Normalized Typography & Page-Parity Sidecar)

## Ý tưởng cốt lõi
Nâng cấp lưới Typography đơn trang của Method 17 thành **Book-Normalized Typography & Page-Parity Grid `[B, 12, 128, 128]`** hoàn toàn **Zero-Leakage** (chỉ dùng tọa độ `pdf_cells` không nhãn + `page_no` của sách):
- **Kênh 0–7**: chuẩn hóa kích thước chữ theo **median font height** và **P90 font height của cả cuốn sách** (giải quyết hoàn toàn lỗi nhầm lẫn `Section-header` / `Title` / `Text` trên các trang ít chữ hoặc trang toàn bảng).
- **Kênh 8–10**: độ gần Gaussian tới vị trí `header_y`, `footer_y` và `left_margin` đặc trưng của sách.
- **Kênh 11**: chỉ số chẵn/lẻ `page_no % 2` (phân biệt trang trái/phải có lề đối xứng).
- `BookTypographySidecarCNN` hợp nhất vào 4 tầng Neck bằng **Zero-Gated Residual** (`book_typo_gates = 0`), bảo toàn 100% đầu ra `DINO+M2Doc` tại step 0. Hỗ trợ tùy chọn `--cell-snap` khi inference.

## Chạy huấn luyện & đánh giá
```powershell
python methods/dino_common/full_train.py --method method30
```

## Trọng số đã huấn luyện

- **Google Drive:** _(chưa có link — upload thư mục `outputs/weights_upload_m26_31/` lên Drive rồi điền vào đây)_ — file `method30_booktypo_dino_best.pth` (~915 MB), đặt vào `methods/method30/weights/best.pth`.
- **Kết quả DocLayNet TEST (4,999 trang):** mAP 91.45 (+8.11), AP95 84.31, AP small 79.72, Strict F1 89.73, Merge 3.84%.
- Cell-snap theo ô text PDF khi suy luận (chọn trên valid); cần `test_book_meta.json` cho thống kê sách/chẵn-lẻ trang.
- Cách huấn luyện, SHA256, dữ liệu ngữ cảnh sách và bảng so sánh: xem [methods/dino_common/README.md](../dino_common/README.md#trọng-số-đã-huấn-luyện--kết-quả-doclaynet-test-method-2631) và [results_m26_31.md](../dino_common/results_m26_31.md).

```bash
python methods/dino_common/full_train.py --method method30 --eval-only --resume --train-subset 700   # chấm lại test
```

