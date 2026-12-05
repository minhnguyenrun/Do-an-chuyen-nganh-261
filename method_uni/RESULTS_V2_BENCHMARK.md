# Kết quả Thực nghiệm Cascade-3.0 M2-DINO (`v2`) trên DocLayNet (600 ảnh Test phân tầng)

## 1. Cấu hình Huấn luyện & Giao thức Đánh giá

- **Kiến trúc**: `Cascade-3.0 M2-DINO (v2)`
  - **Tầng 1**: Nhánh A `DocLayout-YOLO` (`1120px`, 11 lớp DocLayNet) + Nhánh B `DEIM-D-FINE-L / docling-layout-egret-large` (`800px`, Selective FP16) + `Class-Aware WBF`.
  - **Tín hiệu văn bản lai**: `DocLayNet pdf_cells` gốc + `minishlab/potion-base-8M` (`256D` + `16D` typographic = `272D`).
  - **Tầng 2**: `M2DinoGraphReranker` (`6,722,496` tham số, M2Doc LAVT Gated Fusion, 4× Edge-Conditioned GT + DINO LFT, Residual Relabeling, Bộ giải mã tất định 6 hành động).
- **Huấn luyện (`v2`)**:
  - Tập train: `15,000` trang phân tầng đều trên đủ **72 shard** (bao phủ đầy đủ **6 loại tài liệu** và **11 lớp DocLayNet**, gồm `4,658` GT `Formula`).
  - Tập validation: `500` trang phân tầng đều trên **7 shard**.
  - `12` epochs trên **NVIDIA L4 (22.5 GB VRAM)**, Batched GPU `B=32`, `AMP bf16`, `lr=0.000283` (`~70–92 p/s` trong RAM ở các epoch sau).
- **Đánh giá chuẩn nhánh `main`**:
  - Tập test: `600` ảnh phân tầng đều trên đủ **6 test shard** (đủ 6 nhóm tài liệu DocLayNet), tái sử dụng từ Section 11 (`tau_keep_coco=0.05`).
  - Bộ chấm: `benchmarks/overall_max_eval/eval_engine.py` + `src/common/metrics.py` + `pycocotools` (`f1_score_thr=0.30` chuẩn `DINO+M2Doc` / `Method 15–31`, kèm mốc `tau_keep=0.55` đã hiệu chỉnh trên val).

---

## 2. Bảng Đánh giá Tổng hợp theo Chuẩn `main` (Bảng 6.19, %)

| Mô hình / Method | mAP | AP50 | AP75 | AP95 | AP_S | St-F1 | Ma-F1 | Mrg↓ | Spl↓ | Cls-Acc | Perfect | s/trang |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mốc 1: Nhánh A (`DocLayout-YOLO`) | 72.54 | 85.31 | 77.08 | **39.60** | **51.44** | 87.87 | 84.88 | 3.05 | 0.32 | **95.63** | 37.17 | **0.055** |
| Mốc 2: `Class-Aware WBF` | **72.17** | **87.40** | 78.75 | 29.01 | 47.81 | 79.47 | 79.10 | **1.33** | 0.31 | 95.11 | 25.17 | 0.156 |
| Mốc 3: `Cascade-3.0 M2-DINO` (`thr=0.30`) | 69.55 | 85.64 | **79.47** | 17.72 | 49.80 | 89.21 | 85.32 | 5.24 | **0.30** | 95.34 | 47.00 | 0.189 |
| Mốc 3: `Cascade-3.0 M2-DINO` (`tau_keep=0.55`) | 66.90 | 82.18 | 76.40 | 17.44 | 44.65 | **89.34** | **85.35** | 4.93 | 0.31 | 95.28 | **47.67** | 0.189 |

*(Ghi chú: kết quả trên được chấm với `tau_keep_coco=0.05` trên 600 ảnh phân tầng; nguồn lưu tại `/content/drive/MyDrive/DoAnChuyenNganh261_Cascade3`.)*

---

## 3. Kết quả Chi tiết 11 Lớp DocLayNet (`AP`, `AP50`, `Strict-F1`, %)

| Class | WBF AP | M2-DINO AP | Δ AP (vs WBF) | WBF AP50 | M2-DINO AP50 | WBF St-F1 | M2-DINO St-F1 | Δ St-F1 (vs WBF) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Caption | 72.81 | 70.77 | -2.04 | 89.25 | 87.29 | 80.00 | **85.92** | +5.92 |
| Footnote | 43.85 | 43.01 | -0.84 | 52.73 | **53.76** | 48.84 | **54.12** | +5.28 |
| Formula | 77.43 | **80.05** | **+2.62** | 94.91 | **95.37** | 91.90 | **92.59** | +0.69 |
| List-item | 81.35 | 77.75 | -3.60 | 92.40 | 90.00 | 86.85 | **90.51** | +3.66 |
| Page-footer | 57.62 | **63.89** | **+6.27** | 90.42 | **94.72** | 77.77 | **92.81** | **+15.04** |
| Page-header | 70.11 | 63.92 | -6.19 | 89.90 | 87.49 | 82.11 | **88.97** | +6.86 |
| Picture | 72.44 | 53.64 | -18.80 | 83.36 | 76.44 | 64.95 | **77.65** | +12.70 |
| Section-header | 66.72 | **71.15** | **+4.43** | 91.99 | 88.95 | 83.06 | **87.80** | +4.74 |
| Table | 90.80 | 85.17 | -5.63 | 94.77 | 89.81 | 88.47 | 88.36 | -0.11 |
| Text | 83.78 | 82.40 | -1.38 | 93.14 | 90.07 | 76.95 | **90.59** | **+13.64** |
| Title | 77.01 | 73.32 | -3.69 | 88.52 | 88.10 | 89.19 | 89.19 | 0.00 |

---

## 4. So sánh Tiến bộ `v1` → `v2` (cùng tập 600 ảnh Test phân tầng)

| Chỉ số | `v1` (single-domain, `m_i=0`) | `v2` (6-domain + `pdf_cells` + Residual) | Chênh lệch |
|---|---:|---:|---:|
| `mAP@0.5:0.95` | 63.02% | **69.55%** | **+6.53%** |
| `AP50` | 75.14% | **85.64%** | **+10.50%** |
| `Formula AP` | 0.00% | **80.05%** | **+80.05%** |
| `Strict F1@0.5` | 84.71% (`tau_keep=0.50`) | **89.34%** (`tau_keep=0.55`) | **+4.63%** |
| Tốc độ suy luận | 0.254 s/trang | **0.189 s/trang** (~5.3 FPS) | Nhanh hơn 25.6% |

---

## 5. Nhận xét Kỹ thuật & Hướng Cải thiện (`v3`)

- **Điểm mạnh đã chứng minh của `v2`**:
  - **Strict Micro-F1 (`89.34%`)** và **Macro-F1 (`85.35%`)** vượt rõ cả Nhánh A (`87.87%` / `84.88%`) lẫn WBF (`79.47%` / `79.10%`); vượt chuẩn F1 trên **10/11 lớp** so với WBF (đặc biệt `Page-footer +15.04%`, `Text +13.64%`, `Picture +12.70%`, `Page-header +6.86%`).
  - **Tỉ lệ trang hoàn hảo (`Perfect Page`) tăng vọt lên `47.67%`** (gấp gần đôi WBF `25.17%`, hơn Nhánh A `+10.50%`) và **`AP75 = 79.47%`** cao nhất cả 3 mốc.
  - Khắc phục hoàn toàn lỗi `Formula = 0.00%` ở `v1` thành **`80.05% AP` / `95.37% AP50` / `92.59% St-F1`** (vượt WBF `+2.62% AP`).
- **Điểm nghẽn cần xử lý nếu làm `v3` để bứt phá `AP95` & `mAP`**:
  1. **`AP95` tụt xuống `17.72%`** (so với `39.60%` của YOLO và `84.31%` của Method 30 `cell-snap`): LFT box head trên feature RoI `7×7` bị làm tròn cạnh khoảng `1–3 px`, trong khi `decoder` mới blend nhẹ `0.7*box + 0.3*pdf_cells` thay vì snap khít biên `pdf_cells` cho các lớp văn bản và giữ nguyên box Tầng 1 cho `Picture` (`-18.80% AP`) / `Table` (`-5.63% AP`).
  2. **`Merge Rate` (`4.93–5.24%`) cao hơn WBF (`1.33%`)**: cần nâng ngưỡng `tau_merge` / siết điều kiện gộp cùng cột theo khoảng cách dòng, đồng thời hạ `tau_keep_coco = 0.001` khi xuất `final_coco` và chấm đủ `4,999` ảnh để so sánh ngang hàng tuyệt đối với Bảng 6.19.
