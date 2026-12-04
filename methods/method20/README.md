# Method 20 — DFINE-DINO (Fine-grained Distribution Refinement + GO-LSD)

## 1. Ý tưởng cốt lõi (Thuần đơn trang — Giải quyết AP95 thuần mạng, KHÔNG cần cell-snap)
Phát triển từ **D-FINE** (*ICLR 2025*) kết hợp tầng **P2 Decoder Cross-Attention** của Method 18 trên nền `DINO_w_M2Doc`:
1. **Fine-grained Distribution Refinement (`FDRDistributionHead`)**: Thay vì chỉ hồi quy 4 tọa độ cứng `(cx, cy, w, h)` dễ mờ biên ở các lớp mảnh (`Page-footer`, `Page-header`, `Footnote`, `Caption`), mỗi tầng decoder dự đoán **phân phối xác suất rời rạc** trên 4 cạnh (`4 × (reg_max + 1)` bins với khoảng cách phi tuyến tập trung quanh 0) để tinh chỉnh biên ở mức dưới pixel.
2. **Global Optimal Localization Self-Distillation (`loss_golsd`)**: Chưng cất phân phối biên sắc nét từ tầng decoder cuối ngược về các tầng nông hơn qua KL-Divergence (**0 ms overhead khi inference**).
3. **Zero-Init Warm-Start**: Tầng cuối `FDRDistributionHead` khởi tạo bằng 0 nên kỳ vọng độ lệch biên tại bước 0 bằng đúng `0`, giữ nguyên 100% đầu ra pretrained `dino_m2doc_r50.pth`.

## 2. Cách triển khai & Huấn luyện

### Chạy chuẩn 8 GB GPU (cùng giao thức Method 15–19)
```bash
python methods/dino_common/full_train.py --method method20 --train-subset 1400
```

### Chạy Pilot nhanh / Huấn luyện đầy đủ
```bash
python methods/method20/train.py --source local --epochs 2 --max-train 500 --max-val 200 --batch-size 2 --grad-accum 4
python methods/method20/train.py --source hf --epochs 6 --batch-size 4 --grad-accum 4
```

### Suy luận & Đánh giá chuẩn đồ án
```bash
python methods/method20/run_inference.py --split test
python scripts/evaluate_predictions.py --method method20 --split test --loose --plot
```
