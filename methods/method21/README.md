# Method 21 — DEIM-Align-DINO (Matchability-Aware Loss + Document Dense-O2O + Merge/Split Suppression)

## 1. Ý tưởng cốt lõi (Thuần đơn trang — 0 ms overhead, KHÔNG cần NMS)
Phát triển từ **DEIM** (*CVPR 2025*) kết hợp **Method 16** để khắc phục tận gốc đánh đổi Precision/duplicate-box của One-to-Many:
1. **Matchability-Aware Loss (`loss_deim_mal`)**: Thay Varifocal Loss bằng mục tiêu lũy thừa `IoU^γ` (`γ = 1.5`) với trọng số mẫu dương không bị suy giảm ở IoU trung bình, trên cơ chế **ghép 1-1 thuần túy (Strict One-to-One)** → **không sinh box trùng, không cần NMS**.
2. **Document Dense-O2O Augmentation (`DocumentDenseO2ODataset`)**: Ghép nửa trên trang A với nửa dưới trang B (`stitch_prob = 0.35`) giúp tăng mật độ GT trên mỗi ảnh mà vẫn giữ cấu trúc hàng/cột và ghép 1-1.
3. **Document Merge/Split Trap Suppression (`loss_merge_split_suppress`)**: Giữ cơ chế phạt bẫy gộp/tách từ Method 16 để giảm `Merge GT rate` mà không làm tụt `Strict F1` hay `Perfect-page rate`.

## 2. Cách triển khai & Huấn luyện

### Chạy chuẩn 8 GB GPU (cùng giao thức Method 15–19)
```bash
python methods/dino_common/full_train.py --method method21 --train-subset 1400
```

### Chạy kèm Document Dense-O2O Split-Stitching
```bash
python methods/method21/train.py --source local --epochs 6 --batch-size 2 --grad-accum 4 --stitch-prob 0.35
```

### Suy luận & Đánh giá chuẩn đồ án
```bash
python methods/method21/run_inference.py --split test
python scripts/evaluate_predictions.py --method method21 --split test --loose --plot
```
