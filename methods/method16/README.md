# Method 16 — Align-DINO (IoU-Aware VFL + Hybrid One-to-Many + Merge/Split Suppression)

## 1. Ý tưởng cốt lõi (Thuần đơn trang — 0 ms overhead khi inference)
Cải tiến toàn diện cơ chế huấn luyện và tối ưu mục tiêu của `DINO_w_M2Doc`:
1. **IoU-Aware Varifocal Alignment (`loss_align_vfl`)**: đồng bộ trực tiếp `cls_score` với `IoU` thực của box dự đoán thay vì nhãn cứng `1.0`.
2. **Hybrid One-to-Many Auxiliary Matching (`loss_hybrid_o2m_cls`, `loss_hybrid_o2m_bbox`)**: giám sát đồng thời top-$k$ queries ($k=4$) gần nhất cho mỗi GT box để tăng mật độ gradient cho các lớp nhỏ/hiếm (`Footnote`, `Caption`, `Title`).
3. **Document Merge/Split Suppression (`loss_merge_split_suppress`)**: tổng hợp các bẫy gộp (union 2 khối liền kề) và bẫy tách (cắt đôi khối) ngay trên từng trang để phạt nặng các query sinh ra hộp gộp/tách sai.

## 2. Cách triển khai & Huấn luyện

### Pilot nhanh
```bash
python methods/method16/train.py --source local --epochs 2 --max-train 500 --max-val 200 --batch-size 2 --grad-accum 4
```

### Huấn luyện đầy đủ (Colab HF)
```bash
python methods/method16/train.py --source hf --epochs 6 --batch-size 4 --grad-accum 4 --k-one2many 4
```

### Suy luận & Đánh giá
```bash
python methods/method16/run_inference.py --split valid
python scripts/evaluate_predictions.py --method method16 --split valid --loose
```

## Trọng số đã huấn luyện

- **Google Drive:** <https://drive.google.com/drive/folders/1fxdJ6RY--Eo00tD2rXJzP4bt6b4lDMXm> — file `method16_align_dino_best.pth` (~950 MB), đặt vào `methods/method16/weights/best.pth`.
- **Kết quả DocLayNet TEST (4,999 trang):** mAP 84.35 (+1.00), AP95 43.03, Strict F1 88.81, Merge 3.21% (thấp nhất trong 5 method).
- **Bắt buộc NMS class-wise IoU 0.5** khi suy luận (chọn trên valid): huấn luyện one-to-many làm nhiều query ra box trùng; không NMS thì mAP 81.99, Strict F1 69.65.
- Cách huấn luyện, SHA256 và bảng so sánh 5 method: xem [methods/dino_common/README.md](../dino_common/README.md#trọng-số-đã-huấn-luyện--kết-quả-doclaynet-test-4999-trang).

```bash
python -m gdown --folder https://drive.google.com/drive/folders/1fxdJ6RY--Eo00tD2rXJzP4bt6b4lDMXm -O weights_m15_19
cp weights_m15_19/method16_align_dino_best.pth methods/method16/weights/best.pth
python methods/dino_common/full_train.py --method method16 --eval-only --resume --train-subset 1400   # chấm lại test
```
