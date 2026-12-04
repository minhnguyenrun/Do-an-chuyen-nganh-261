# Method 25 — Axial-RoDLA-DINO (Axial/Strip Pooling Attention + Document Robustness)

## 1. Ý tưởng cốt lõi (Thuần đơn trang — Tách cột/hàng sắc nét & Bền vững trước nhiễu scan)
Phát triển từ **DocLayout-YOLO** (*2024/2025*, *Axis-Aware Attention*) và **RoDLA** (*CVPR 2024*, *Robust Document Layout Analyzer*):
1. **`AxialStripAttentionBlock` (Zero-Gated vào 4 tầng Neck)**:
   - Nhánh **Horizontal Strip Pooling `(1 × W)`** nắm bắt cấu trúc cột, lề trái/phải và danh sách (`List-item`, `Text`).
   - Nhánh **Vertical Strip Pooling `(H × 1)`** nắm bắt cấu trúc dòng ngang (`Page-header`, `Page-footer`, `Section-header`, `Caption`).
   - Kết hợp `Depthwise Conv 3×3` cục bộ và cổng **Zero-Gate** (`axial_gate` khởi tạo 0) → đầu ra bước 0 khớp 100% `dino_m2doc_r50.pth`.
2. **`DocumentPerturbationDataset` (RoDLA Robustness)**:
   - Mô phỏng nhiễu tài liệu thực tế (lệch tương phản/độ sáng, bóng đổ chiếu sáng, mờ nhẹ do scan/camera, nhiễu cảm biến) không làm sai lệch tọa độ GT.
   - Hỗ trợ cờ `--eval-perturbed` lúc suy luận để đo độ bền mô hình kiểu **DocLayNet-P**.

## 2. Cách triển khai & Huấn luyện

### Chạy chuẩn 8 GB GPU (cùng giao thức Method 15–19)
```bash
python methods/dino_common/full_train.py --method method25 --train-subset 1400
```

### Chạy kèm RoDLA Perturbation Augmentation
```bash
python methods/method25/train.py --source local --epochs 6 --batch-size 2 --grad-accum 4 --perturb-prob 0.4
```

### Suy luận (Clean & Perturbed Robustness Test)
```bash
python methods/method25/run_inference.py --split test
python methods/method25/run_inference.py --split test --eval-perturbed --severity 1.0
python scripts/evaluate_predictions.py --method method25 --split test --loose --plot
python scripts/evaluate_predictions.py --method method25_perturbed --split test --loose --plot
```
