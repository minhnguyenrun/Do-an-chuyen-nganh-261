# Method 18 — HiRes5S-DINO (5-Scale P2 Stride-4 + Modern Backbone Option)

## 1. Ý tưởng cốt lõi (Thuần đơn trang — Mở khóa độ phân giải cao P2 stride 4)
DINO+M2Doc gốc chỉ dùng 4 tầng (stride `8, 16, 32, 64`), bỏ qua tầng `P2` (stride 4) nên mất biên của chữ nhỏ (`Footnote`, `Page-footer`, `Formula`, `Caption`).
Method 18 hỗ trợ **2 chế độ**:
1. **`resnet50_5scale` (Khuyến nghị)**: Bổ sung tầng `P2` (stride 4) vào `ResNet_w_Early` + `ChannelMapper(num_outs=5)` + Encoder/Decoder 5-level, đi kèm **thuật toán phẫu thuật trọng số 4→5 tầng** (`transfer_4scale_to_5scale_state_dict`) giúp giữ nguyên 100% trọng số `dino_m2doc_r50.pth` ở 4 tầng cũ và khởi tạo bằng 0 tầng `P2` mới.
2. **`timm_5scale` (Pure Vision, bỏ mBERT)**: Thay backbone bằng `ConvNeXt-Small` hoặc `Swin-Base` qua `timm` (không cần mBERT/OCR).

## 2. Cách triển khai & Huấn luyện

### Chế độ 1: Warm-start 5-Scale từ `dino_m2doc_r50.pth`
```bash
python methods/method18/train.py --backbone-mode resnet50_5scale --source hf --epochs 8 --img-size 896 --batch-size 2 --grad-accum 8
```

### Chế độ 2: Pure-Vision ConvNeXt-Small 5-Scale (không dùng mBERT)
```bash
python methods/method18/train.py --backbone-mode timm_5scale --timm-backbone convnext_small.fb_in22k_ft_in1k_384 --source hf --epochs 12 --img-size 896 --batch-size 2 --grad-accum 8
```

### Suy luận & Đánh giá
```bash
python methods/method18/run_inference.py --backbone-mode resnet50_5scale --split valid --img-size 896
python scripts/evaluate_predictions.py --method method18 --split valid --loose
```

## Trọng số đã huấn luyện

- **Google Drive:** <https://drive.google.com/drive/folders/1fxdJ6RY--Eo00tD2rXJzP4bt6b4lDMXm> — file `method18_hires5s_p2dec_dino_best.pth` (~950 MB), đặt vào `methods/method18/weights/best.pth`.
- **Kết quả DocLayNet TEST (4,999 trang):** mAP 85.01 (+1.67), AP95 45.04, Strict F1 89.97, Merge 4.01%.
- Đây là biến thể **`resnet50_p2dec`**: P2 (stride 4) chỉ đưa vào cross-attention của decoder, encoder giữ 4 tầng pretrained; bản 5-scale đầy đủ không chạy được trên GPU 8 GB. `run_inference.py` của method này chưa hỗ trợ chế độ đó, nên chấm bằng lệnh `full_train.py` bên dưới.
- Cách huấn luyện, SHA256 và bảng so sánh 5 method: xem [methods/dino_common/README.md](../dino_common/README.md#trọng-số-đã-huấn-luyện--kết-quả-doclaynet-test-4999-trang).

```bash
python -m gdown --folder https://drive.google.com/drive/folders/1fxdJ6RY--Eo00tD2rXJzP4bt6b4lDMXm -O weights_m15_19
cp weights_m15_19/method18_hires5s_p2dec_dino_best.pth methods/method18/weights/best.pth
python methods/dino_common/full_train.py --method method18 --eval-only --resume --train-subset 1400   # chấm lại test
```
