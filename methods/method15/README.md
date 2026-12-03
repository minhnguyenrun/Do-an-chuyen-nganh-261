# Method 15 — Relation-DINO (2D Geometric Relation Self-Attention)

## 1. Ý tưởng cốt lõi (Thuần đơn trang — Không dùng Book-Context)
Phát triển trực tiếp từ `DINO_w_M2Doc` (`dino_m2doc_r50.pth`), chèn **Progressive 2D Geometric Relation Bias** vào từng tầng Self-Attention của DINO Decoder (cảm hứng từ *Relation-DETR*, ECCV 2024):
- Tại mỗi tầng decoder $l$, tính 8 đặc trưng hình học cặp $(b_i, b_j)$ giữa toàn bộ 900 reference boxes: độ lệch tương đối có dấu `(dx/w, dy/h)`, log khoảng cách `log(|dx|/w+1), log(|dy|/h+1)`, tỷ lệ kích thước `log(w_j/w_i), log(h_j/h_i)`, `IoU(b_i, b_j)` và độ bao hàm `Contain(b_i, b_j)`.
- Chiếu qua MLP khởi tạo bằng 0 (`zero-init`) thành bias `[B * num_heads, N, N]` cộng trực tiếp vào attention logits.
- **Mục tiêu giải quyết**: giảm `merge_gt_rate` (4.62% ở DINO gốc) và tăng độ chính xác cặp lớp phụ thuộc vị trí (`Caption ↔ Picture/Table`, `Footnote`, `Title`).

## 2. Cách triển khai & Huấn luyện

### Chạy Pilot kiểm tra nhanh (local hoặc Colab)
```bash
python methods/method15/train.py --source local --epochs 2 --max-train 500 --max-val 200 --batch-size 2 --grad-accum 4
```

### Huấn luyện đầy đủ trên Google Colab (tái sử dụng HuggingFace `DocLayNet-v1.2`)
```bash
python methods/method15/train.py --source hf --epochs 6 --batch-size 4 --grad-accum 4 --lr-backbone 1e-5 --lr-transformer 5e-5 --lr-new 2e-4
```

### Suy luận & Đánh giá chuẩn đồ án
```bash
python methods/method15/run_inference.py --split valid
python scripts/evaluate_predictions.py --method method15 --split valid --loose
```

## Trọng số đã huấn luyện

- **Google Drive:** <https://drive.google.com/drive/folders/1fxdJ6RY--Eo00tD2rXJzP4bt6b4lDMXm> — file `method15_relation_dino_best.pth` (~950 MB), đặt vào `methods/method15/weights/best.pth`.
- **Kết quả DocLayNet TEST (4,999 trang):** mAP 84.94 (+1.59 so với DINO+M2Doc 83.35), AP95 44.47, Strict F1 89.91, Merge 4.11%.
- Suy luận thô, không hậu xử lý.
- Cách huấn luyện, SHA256 và bảng so sánh 5 method: xem [methods/dino_common/README.md](../dino_common/README.md#trọng-số-đã-huấn-luyện--kết-quả-doclaynet-test-4999-trang).

```bash
python -m gdown --folder https://drive.google.com/drive/folders/1fxdJ6RY--Eo00tD2rXJzP4bt6b4lDMXm -O weights_m15_19
cp weights_m15_19/method15_relation_dino_best.pth methods/method15/weights/best.pth
python methods/dino_common/full_train.py --method method15 --eval-only --resume --train-subset 1400   # chấm lại test
```
