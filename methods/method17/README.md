# Method 17 — TypoOCR-DINO (Typography Grid + OCR-Guided Queries + Cell-Snapped Boundary)

## 1. Ý tưởng cốt lõi (Thuần đơn trang — Khai thác sâu `pdf_cells` của DocLayNet)
1. **8-Channel Typography & Geometric Grid Sidecar (`TypographyGridSidecarCNN`)**: mã hóa cỡ chữ tương đối so với median toàn trang, mật độ ký tự, tỷ lệ khung, vị trí dọc chuẩn hóa, lề trái, độ căn giữa và khoảng cách dòng trên từng trang, hòa trộn Zero-Gated vào 4 tầng neck của DINO.
2. **OCR-Cluster Guided Query Injection**: gom cụm `pdf_cells` nội trang thành tối đa 64 đề xuất vùng chữ và tiêm vào cuối danh sách reference points của DINO Decoder để không bỏ sót `Footnote`, `Page-header`, `Page-footer`, `Title`.
3. **Cell-Snapped Boundary Alignment**: phạt Smooth-L1 giữa box dự đoán của các lớp chứa chữ và bao lồi của các `pdf_cells` bên trong lúc train, kèm tùy chọn `--cell-snap` lúc inference để đẩy mạnh `AP95`.

## 2. Cách triển khai & Huấn luyện

### Pilot nhanh
```bash
python methods/method17/train.py --source local --epochs 2 --max-train 500 --max-val 200 --batch-size 2 --grad-accum 4
```

### Huấn luyện đầy đủ (Colab HF)
```bash
python methods/method17/train.py --source hf --epochs 6 --batch-size 4 --grad-accum 4 --max-ocr-queries 64
```

### Suy luận & Đánh giá
```bash
python methods/method17/run_inference.py --split valid --cell-snap
python scripts/evaluate_predictions.py --method method17 --split valid --loose
```

## Trọng số đã huấn luyện

- **Google Drive:** <https://drive.google.com/drive/folders/1fxdJ6RY--Eo00tD2rXJzP4bt6b4lDMXm> — file `method17_typoocr_dino_best.pth` (~950 MB), đặt vào `methods/method17/weights/best.pth`.
- **Kết quả DocLayNet TEST (4,999 trang):** mAP **91.41** (+8.06), AP95 84.19, AP small 77.48, Strict F1 89.91, Merge 3.99%.
- Dùng **cell-snap** (kéo box khớp ô text PDF) khi suy luận, chọn trên valid; phần lớn mức tăng mAP đến từ bước này (`run_inference.py --cell-snap`).
- Cách huấn luyện, SHA256 và bảng so sánh 5 method: xem [methods/dino_common/README.md](../dino_common/README.md#trọng-số-đã-huấn-luyện--kết-quả-doclaynet-test-4999-trang).

```bash
python -m gdown --folder https://drive.google.com/drive/folders/1fxdJ6RY--Eo00tD2rXJzP4bt6b4lDMXm -O weights_m15_19
cp weights_m15_19/method17_typoocr_dino_best.pth methods/method17/weights/best.pth
python methods/dino_common/full_train.py --method method17 --eval-only --resume --train-subset 1400   # chấm lại test
```
