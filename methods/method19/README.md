# Method 19 — StructRel-DINO (Multi-Task Layout Detection + Intra-Page Structural Relations)

## 1. Ý tưởng cốt lõi (Thuần đơn trang — Multi-Task Structural Learning)
Tận dụng 900 object queries ở tầng Decoder cuối của `DINO_w_M2Doc` để học đồng thời 2 nhiệm vụ nội trang:
1. **Nhiệm vụ chính**: Phát hiện bố cục 11 lớp DocLayNet.
2. **Nhiệm vụ phụ (`IntraPageStructRelationHead`)**: Phân loại quan hệ cấu trúc có hướng giữa mọi cặp khối trên cùng 1 trang (tự động suy ra từ GT đơn trang):
   - `Caption-Of` (`Caption → Picture/Table` gần nhất)
   - `Section-Parent` (`Title/Section-header → Text/List-item` cùng cột)
   - `Reading-Next` (thứ tự đọc liên tiếp trong cột)
   - `No-Relation`
3. Tùy chọn `--with-geo-bias` cho phép kết hợp thêm 2D Geometric Relation Self-Attention của Method 15.

## 2. Cách triển khai & Huấn luyện

### Pilot nhanh
```bash
python methods/method19/train.py --source local --epochs 2 --max-train 500 --max-val 200 --batch-size 2 --grad-accum 4
```

### Huấn luyện đầy đủ (Colab HF, kèm 2D Geometric Relation Bias)
```bash
python methods/method19/train.py --source hf --epochs 6 --batch-size 4 --grad-accum 4 --with-geo-bias
```

### Suy luận & Đánh giá
```bash
python methods/method19/run_inference.py --split valid --with-geo-bias
python scripts/evaluate_predictions.py --method method19 --split valid --loose
```

## Trọng số đã huấn luyện

- **Google Drive:** <https://drive.google.com/drive/folders/1fxdJ6RY--Eo00tD2rXJzP4bt6b4lDMXm> — file `method19_structrel_dino_best.pth` (~950 MB), đặt vào `methods/method19/weights/best.pth`.
- **Kết quả DocLayNet TEST (4,999 trang):** mAP 84.78 (+1.43), AP95 43.33, Strict F1 89.91, Merge 4.09%.
- Huấn luyện với `with_geo_bias=True`, `rel_loss_weight=0.5` (suy luận: `run_inference.py --with-geo-bias`).
- Cách huấn luyện, SHA256 và bảng so sánh 5 method: xem [methods/dino_common/README.md](../dino_common/README.md#trọng-số-đã-huấn-luyện--kết-quả-doclaynet-test-4999-trang).

```bash
python -m gdown --folder https://drive.google.com/drive/folders/1fxdJ6RY--Eo00tD2rXJzP4bt6b4lDMXm -O weights_m15_19
cp weights_m15_19/method19_structrel_dino_best.pth methods/method19/weights/best.pth
python methods/dino_common/full_train.py --method method19 --eval-only --resume --train-subset 1400   # chấm lại test
```
