# Method 22 — Synergy-DINO (Hợp Nhất Chọn Lọc Tinh Hoa Methods 16 – 19)

## 1. Ý tưởng cốt lõi (Thuần đơn trang — Kết hợp tối ưu không xung đột)
Tổng hợp đúng 4 thành phần đã chứng minh hiệu quả cao nhất trong chuỗi thực nghiệm M15–M19, đồng thời **chủ động loại bỏ** các thành phần gây đánh đổi:
1. **`P2` Stride-4 Decoder Cross-Attention (`resnet50_p2dec`, từ M18)**: Mở khóa biên chữ mảnh mà vẫn vừa GPU 8 GB VRAM.
2. **8-Channel `TypographyGridSidecarCNN` (Zero-Gated vào 5 tầng Neck, từ M17)**: Bổ sung cỡ chữ tương đối, căn lề, mật độ ký tự, khoảng cách dòng.
3. **`IntraPageStructRelationHead` (`rel_loss_weight=0.5`, từ M19)**: Bộ điều chuẩn ngữ nghĩa đa nhiệm (0 ms overhead khi suy luận) đẩy mạnh `Cls-Accuracy` và `Macro F1`.
4. **`Document Merge/Split Trap Suppression` (từ M16, KHÔNG dùng One-to-Many)**: Giảm `Merge GT rate` mà **không sinh box trùng lặp** và **không cần NMS**.
- **Chủ động bỏ**: 2D Geo Bias $900\times 900$ (giữ tốc độ ~0.43 s/trang) và One-to-Many matching. Hỗ trợ báo cáo minh bạch cả chế độ **thô** lẫn **`--cell-snap`**.

## 2. Cách triển khai & Huấn luyện

### Chạy chuẩn 8 GB GPU (cùng giao thức Method 15–19)
```bash
python methods/dino_common/full_train.py --method method22 --train-subset 1400
```

### Suy luận & Đánh giá chuẩn đồ án
```bash
python methods/method22/run_inference.py --split test               # suy luận thô
python methods/method22/run_inference.py --split test --cell-snap   # bật cell-snap
python scripts/evaluate_predictions.py --method method22 --split test --loose --plot
```
