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
