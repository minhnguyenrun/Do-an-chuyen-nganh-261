# Chuỗi Phương Pháp Single-Page DINO (Method 15 → Method 19, Không Book-Context)

Tất cả 5 phương pháp đều phát triển trực tiếp từ `DINO_w_M2Doc` (`dino_m2doc_r50.pth`, `78.66% mAP` trên DocLayNet test), hoạt động **100% đơn trang (single-page)** và dùng chung hạ tầng tại `methods/dino_common/`.

## Bảng tổng hợp 5 Method

| Method | Tên kiến trúc | Cải tiến cốt lõi | Lỗi mục tiêu giải quyết | Overhead Inference |
| :--- | :--- | :--- | :--- | :---: |
| **Method 15** | `Relation-DINO` | Progressive 2D Geometric Relation Bias (8D) trong Decoder Self-Attention (`zero-init`) | `merge_gt_rate`, `Caption ↔ Picture/Table`, `Footnote`, `Title` | Rất nhẹ |
| **Method 16** | `Align-DINO` | IoU-Aware Varifocal Loss + Hybrid 1-to-Many (`k=4`) + Merge/Split Trap Suppression | `merge_gt_rate`, `AP75`, `AP95`, recall lớp nhỏ | **0 ms** |
| **Method 17** | `TypoOCR-DINO` | 8-ch Typography Grid Sidecar (`zero-gate`) + OCR-Cluster Guided Queries + Cell-Snapped Boundary | `AP95`, `AP_small`, `Footnote`, `Page-footer`, `Title` | Nhẹ |
| **Method 18** | `HiRes5S-DINO` | 5-Scale (`P2` stride 4) + Weight Surgery 4→5 tầng (hoặc `ConvNeXt/Swin` thuần thị giác, bỏ mBERT) | `AP_small`, biên dòng chữ mảnh (`Footnote`, `Formula`) | Trung bình |
| **Method 19** | `StructRel-DINO` | Multi-Task: Layout Detection + Intra-Page Structural Relation Head (`Caption-Of`, `Section-Parent`, `Reading-Next`) | Phân tách ngữ nghĩa cặp lớp dễ nhầm trong trang | **0 ms** |

## Quy trình triển khai chuẩn cho từng Method (15 → 19)

1. **Bước 1 — Pilot kiểm tra pipeline (10–15 phút trên GPU cục bộ hoặc Colab T4)**:
   ```bash
   python methods/method15/train.py --source local --epochs 2 --max-train 500 --max-val 200 --batch-size 2 --grad-accum 4
   ```
2. **Bước 2 — Huấn luyện đầy đủ trên Google Colab (A100 / L4, dùng trực tiếp HuggingFace `docling-project/DocLayNet-v1.2`)**:
   ```bash
   python methods/method15/train.py --source hf --epochs 6 --batch-size 4 --grad-accum 4
   ```
3. **Bước 3 — Suy luận trên tập `valid` và chấm điểm bằng bộ evaluator chung của đồ án**:
   ```bash
   python methods/method15/run_inference.py --split valid
   python scripts/evaluate_predictions.py --method method15 --split valid --loose
   ```
4. **Bước 4 — Chỉ chạy `--split test` khi đã chốt siêu tham số trên `valid`**:
   ```bash
   python methods/method15/run_inference.py --split test
   python scripts/evaluate_predictions.py --method method15 --split test --loose
   ```

Thay `method15` bằng `method16`, `method17`, `method18`, `method19` cho các phương pháp tiếp theo.
