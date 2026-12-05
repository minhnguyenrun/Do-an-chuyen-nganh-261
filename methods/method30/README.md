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
