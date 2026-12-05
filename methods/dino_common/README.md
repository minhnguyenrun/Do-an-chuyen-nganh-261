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

## Trọng số đã huấn luyện & kết quả (DocLayNet TEST, 4,999 trang)

**Google Drive (cả 5 checkpoint):** <https://drive.google.com/drive/folders/1fxdJ6RY--Eo00tD2rXJzP4bt6b4lDMXm>

Tải cả thư mục bằng gdown, rồi đặt mỗi file vào `methods/<method>/weights/best.pth`:

```bash
python -m gdown --folder https://drive.google.com/drive/folders/1fxdJ6RY--Eo00tD2rXJzP4bt6b4lDMXm -O weights_m15_19
cp weights_m15_19/method15_relation_dino_best.pth       methods/method15/weights/best.pth
cp weights_m15_19/method16_align_dino_best.pth          methods/method16/weights/best.pth
cp weights_m15_19/method17_typoocr_dino_best.pth        methods/method17/weights/best.pth
cp weights_m15_19/method18_hires5s_p2dec_dino_best.pth  methods/method18/weights/best.pth
cp weights_m15_19/method19_structrel_dino_best.pth      methods/method19/weights/best.pth
```

| Method | File trên Drive | mAP | AP95 | Strict F1 | Merge ↓ | Tùy chọn suy luận |
|---|---|---:|---:|---:|---:|---|
| DINO+M2Doc (gốc) | `dino_m2doc_r50.pth` (xem `methods/dino_m2doc`) | 83.35 | 33.63 | 89.83 | 4.05% | — |
| Method 15 Relation-DINO | `method15_relation_dino_best.pth` | 84.94 | 44.47 | 89.91 | 4.11% | — |
| Method 16 Align-DINO | `method16_align_dino_best.pth` | 84.35 | 43.03 | 88.81 | 3.21% | NMS class-wise IoU 0.5 (bắt buộc) |
| Method 17 TypoOCR-DINO | `method17_typoocr_dino_best.pth` | **91.41** | **84.19** | 89.91 | 3.99% | cell-snap theo ô text PDF |
| Method 18 HiRes5S-DINO (P2 chỉ ở decoder) | `method18_hires5s_p2dec_dino_best.pth` | 85.01 | 45.04 | 89.97 | 4.01% | `backbone_mode=resnet50_p2dec` |
| Method 19 StructRel-DINO | `method19_structrel_dino_best.pth` | 84.78 | 43.33 | 89.91 | 4.09% | `with_geo_bias=True` |

SHA256 (kiểm tra bằng `sha256sum <file>`):

```text
19451ca92e2fe03eeee51c8a3ffb81f870c5488f2f26ce6c641d9bf7d61acfeb  method15_relation_dino_best.pth
606e0fbdd1521b2c0c71218898535d873ae5d769708398d07fe4a07278a39b48  method16_align_dino_best.pth
98ad76f1cd8f582955fe1f13b2814e85d57705c3c85b07a3f2b0a2722f504d81  method17_typoocr_dino_best.pth
dd6e71224ab884cf503b0f3d9410e4e2bd0b9aa876174394f0f5bc488b5f7a04  method18_hires5s_p2dec_dino_best.pth
35dcd4e007702e8143fd093a2e4e262caf0098e1d61028e7863d52ff26f0b973  method19_structrel_dino_best.pth
```

**Cách huấn luyện ra các checkpoint này** (`methods/dino_common/full_train.py`, ngày 03–04/12/2026, RTX 4060 8 GB):
warm-start từ `dino_m2doc_r50.pth`, 1 lượt qua **1,400 trang train** lấy mẫu phân tầng theo `doc_category` (cùng tập trang cho cả 5 method),
backbone ResNet đóng băng, LR transformer 1e-5 / module mới 2e-4, batch 1 × grad-accum 8, bf16 AMP.
Checkpoint và tùy chọn suy luận (NMS của M16, cell-snap của M17) được chọn trên **300 trang valid**, không dùng test.
Mỗi file chỉ chứa `model_state_dict` (fp32, ~950 MB) cùng tag checkpoint (`ep1_q1` = sau 700 trang).

Lưu ý:
- **M16** sinh box trùng do huấn luyện one-to-many; không có NMS: mAP 81.99, Strict F1 69.65.
- **M17**: phần lớn mức tăng mAP đến từ cell-snap lúc suy luận (không cell-snap, trên valid subset ≈ M15/M18).
- **M18**: bản 5-scale đầy đủ không chạy được trên GPU 8 GB, nên dùng biến thể `resnet50_p2dec` (P2 stride-4 chỉ đưa vào cross-attention của decoder, encoder giữ 4 tầng pretrained). `methods/method18/run_inference.py` chưa hỗ trợ chế độ này.

**Chấm lại trên test với đúng cấu hình trên** (đọc `methods/<m>/weights/best.pth` và tùy chọn đã lưu trong `methods/<m>/report/full_train_state.json`):

```bash
python methods/dino_common/full_train.py --method method16 --eval-only --resume --train-subset 1400
python scripts/evaluate_predictions.py --method method16 --split test --loose --plot
```

Bảng so sánh đầy đủ (16 metric, AP/F1 theo class): `outputs/reports/dino_m15_19_results.md` và notebook [methods_15_19_comparison.ipynb](../../notebooks/methods_15_19_comparison.ipynb).

---

## Chuỗi Phương Pháp Mở Rộng Mới (Method 20 → Method 25 — Nghiên cứu 2024–2026)

| Method | Tên kiến trúc | Bài báo tham khảo | Cải tiến cốt lõi | Lỗi / Điểm nghẽn mục tiêu | Overhead Inference |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Method 20** | `DFINE-DINO` | **D-FINE** (*ICLR 2025*) | `FDRDistributionHead` (phân phối rời rạc 4 cạnh) + `GO-LSD` + `P2` Decoder | Đẩy mạnh `AP95` thuần mạng **không cần `cell-snap`** | Rất nhẹ |
| **Method 21** | `DEIM-Align-DINO` | **DEIM** (*CVPR 2025*) + M16 | `Matchability-Aware Loss (MAL)` + `Document Dense-O2O` + `Merge/Split Suppress` | Giảm `Merge` như M16 nhưng **Strict 1-to-1, không cần NMS** | **0 ms** |
| **Method 22** | `Synergy-DINO` | Ablation M16–M19 | Hợp nhất `P2-Dec (M18)` + `TypoSidecar (M17)` + `StructRel (M19)` + `Merge/Split (M16)` | Tối ưu toàn diện (bỏ O2M & 900×900 Geo Bias) | Nhẹ |
| **Method 23** | `DEIM-DFINE-DocLayout` | **D-FINE** + **DEIM** + **RT-DocLayout** (*ECCV 2026*) | Detector thuần thị giác real-time (không mBERT) + `MAL` + `ReadingOrderAuxHead` | Tốc độ **50–120 FPS**, chạy độc lập trên **ảnh scan/chụp** | Siêu nhanh |
| **Method 24** | `CellGraph-DINO` | **VGT** + **DLAFormer** (*ICDAR 2024*) + **DocGCN** | Mạng **Edge-Conditioned GAT** học tinh chỉnh nhãn & liên kết gộp trên đồ thị `pdf_cells` | Thay `cell-snap` heuristic bằng hậu tinh chỉnh **học được** | Rất nhẹ |
| **Method 25** | `Axial-RoDLA-DINO` | **DocLayout-YOLO** + **RoDLA** (*CVPR 2024*) | `AxialStripAttentionBlock` (Zero-Gated vào 4 tầng Neck) + `DocumentPerturbation` | Tách cột/hàng sắc hơn & bền vững trước nhiễu scan | Rất nhẹ |

---

## Chuỗi Phương Pháp Book-Context trên nền `DINO+M2Doc` (Method 26 → Method 31, Zero-Leakage LOO)

Tất cả 6 phương pháp dùng chung `BookContextStore` ([`book_context.py`](book_context.py)) với cơ chế **Leave-One-Out (LOO)** tuyệt đối loại trừ trang hiện tại và **Zero-Init Neutral** tại step 0 (khớp 100% `DINO+M2Doc` gốc):

| Method | Tên kiến trúc | Nguồn cảm hứng | Cải tiến cốt lõi | Lỗi / Điểm nghẽn mục tiêu | Overhead Inference |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Method 26** | `BookMap-DINO` | Method 8/9 + `DINO+M2Doc` | Sidecar CNN 22-ch LOO Book Layout Prior Heatmap (`Zero-Gate` vào 4 tầng Neck) | `Page-header ↔ Section-header`, `Page-footer ↔ Footnote`, giảm `Merge` | Nhẹ |
| **Method 27** | `BookProto-DINO` | Comp-HRDoc / Prototype Memory | 11 Book Style Prototypes `[B, 11, 16]` + Zero-Gated Cross-Attention tầng cuối Decoder | Không làm nhòe khi bố cục các trang khác nhau; chỉ ~11 KB/book | Rất nhẹ |
| **Method 28** | `BookFeat-DINO` | Method 10 + Residual-Concat | Hợp nhất đặc trưng visual `P4/P5` LOO từ memmap + `Context Dropout (0.1)` | Giữ tín hiệu visual toàn sách mà không phá vỡ phân phối Neck pretrained | Nhẹ |
| **Method 29** | `AnchorQuery-DINO` | Few-Shot Template Prompting | Tiêm box/descriptor từ 3–5 trang neo LOO vào đuôi query (`pre_decoder`) + Late Anchor Cross-Attn | Khôi phục các khối lặp bị sót (`Header`, `Footer`, `Footnote`, `Title`) | Rất nhẹ |
| **Method 30** | `BookTypo-DINO` | Method 17 + Book Typography | 12-ch Book-Normalized Typography Grid (`h / book_median_h`, `P90`, lề, chẵn/lẻ `page_no % 2`) + `cell-snap` | Giải quyết sai tỉ lệ font trên trang ít chữ / trang bảng, **0% nhãn cần trước** | Nhẹ |
| **Method 31** | `BookConsist-DINO` | Method 20 (`D-FINE`) + Neighbor Window | `D-FINE` (FDR + GO-LSD) + Neighbor-Page Window (`t±1, t±2`) Cross-Attn + Cross-Page Consistency Loss | Chống dao động nhãn giữa các trang liên tiếp & biên sắc nét mức sub-pixel | Rất nhẹ |

### Trọng số đã huấn luyện & kết quả DocLayNet TEST (Method 26–31)

**Google Drive:** _(chưa có link — upload thư mục `outputs/weights_upload_m26_31/` lên Drive rồi điền vào đây)_

Thư mục upload gồm checkpoint `best.pth` của từng method (đổi tên như bảng dưới) và `book_context_cache/` — dữ liệu ngữ cảnh sách mà M26/M27/M29/M31 cần khi suy luận và chấm lại:

```bash
cp <drive>/method26_bookmap_dino_best.pth    methods/method26/weights/best.pth
cp <drive>/method27_bookproto_dino_best.pth  methods/method27/weights/best.pth
cp <drive>/method28_bookfeat_dino_best.pth    methods/method28/weights/best.pth
cp <drive>/method29_anchorquery_dino_best.pth methods/method29/weights/best.pth
cp <drive>/method30_booktypo_dino_best.pth   methods/method30/weights/best.pth
cp <drive>/method31_bookconsist_dino_best.pth methods/method31/weights/best.pth
mkdir -p methods/dino_common/cache
cp <drive>/book_context_cache/base_preds_*.pt methods/dino_common/cache/
cp <drive>/book_context_cache/test_book_meta.json datasets/doclaynet_test/processed/annotations/
python methods/dino_common/build_book_feat_cache.py --splits test        # chỉ Method 28: memmap đặc trưng sách (~10 phút, C:/doclaynet_cache/method10)
python methods/dino_common/full_train.py --method method26 --eval-only --resume --train-subset 700   # chấm lại test
```

| Method | File trên Drive | mAP | AP95 | AP small | Strict F1 | Merge ↓ | Tùy chọn suy luận |
|---|---|---:|---:|---:|---:|---:|---|
| DINO+M2Doc (gốc) | `dino_m2doc_r50.pth` | 83.35 | 33.63 | 65.16 | 89.83 | 4.05% | — |
| Method 26 BookMap-DINO | `method26_bookmap_dino_best.pth` | 85.52 | 46.75 | 67.51 | 89.71 | 3.80% | — |
| Method 27 BookProto-DINO | `method27_bookproto_dino_best.pth` | 85.19 | 45.36 | 67.68 | 89.76 | 3.86% | — |
| Method 28 BookFeat-DINO | `method28_bookfeat_dino_best.pth` | 85.13 | 45.70 | 68.27 | 89.71 | 3.92% | cần memmap đặc trưng sách |
| Method 29 AnchorQuery-DINO | `method29_anchorquery_dino_best.pth` | 85.28 | 45.86 | 67.66 | 89.71 | 3.86% | — |
| Method 30 BookTypo-DINO | `method30_booktypo_dino_best.pth` | **91.45** | **84.31** | **79.72** | 89.73 | 3.84% | cell-snap theo ô text PDF |
| Method 31 BookConsist-DINO | `method31_bookconsist_dino_best.pth` | 85.43 | 46.00 | 67.74 | 89.80 | 3.86% | — |

Bảng đầy đủ (16 metric, AP/F1 theo lớp): [results_m26_31.md](results_m26_31.md).

SHA256 (kiểm tra bằng `sha256sum <file>`):

```text
69b0b6eb9443457bb2667e940d8c08801b7296137ab1bf908fa983b52a32dd2f  method26_bookmap_dino_best.pth
46763d4bac0299e71464892cf058093bd5d51ea4a111395527619ed017cf2049  method27_bookproto_dino_best.pth
71896606652625747831bf89ff9b1d790b4b051bb996f969d35a38d66f4e3bdc  method28_bookfeat_dino_best.pth
7934ff9138af61c04aeebbdf8ec5fed241062c88f5c614590d10d3175ffb95c2  method29_anchorquery_dino_best.pth
f434a2e9120e88c013b433e1fcddd2f29f524857762eb4a8faef7011c500963e  method30_booktypo_dino_best.pth
c12c054a661ea48443676b6e41c123a69a24c0e86a74929745709f251508b9d5  method31_bookconsist_dino_best.pth
0ba26b6631f37b9415f3417437289fb9689ec9fc42fbff0e700df4511ddda521  book_context_cache/base_preds_test.pt
eb2fa9a031eb6bc85fe70f1aa8efa306bfcf75ca5aa8a6f6210b1b8d7a210444  book_context_cache/base_preds_train.pt
b5a46b57197660449b7efb795d290a919fc9cf5af8b314567cf2ab20e3f9dfae  book_context_cache/base_preds_val.pt
b66bd96504f1201f342b6716dadcf9998d1ef36ee416edf6c282411530e815b2  book_context_cache/test_book_meta.json
```

**Cách huấn luyện** (`full_train.py`, 05/12/2026, RTX 4060 8 GB): khởi tạo từ `dino_m2doc_r50.pth`, 1 lượt qua **700 trang train** lấy mẫu phân tầng theo `doc_category` (seed 261), backbone đóng băng, lr transformer/new = 1e-5/2e-4, batch 1×8, bf16. Chọn checkpoint và tùy chọn suy luận chỉ trên 300 trang valid; mọi method chọn `ep1_q1` (sau 350 trang), riêng Method 28 chọn `ep1_q2` (700 trang). Giảm từ 1,400 xuống 700 trang vì ở cả 11 lần chạy DINO trước (M15–M25), checkpoint được chọn luôn đạt được trong 700 trang đầu.

**Dữ liệu ngữ cảnh sách (bắt buộc, không có sẵn trong repo):**
- `methods/dino_common/build_base_preds.py` — dự đoán thô từng trang (DINO+M2Doc gốc, score ≥ 0.30): test lấy từ file dự đoán đã xuất của `dino_m2doc`; train/valid chỉ chạy các trang cần (trang mục tiêu, láng giềng t±1/t±2, 5 trang neo, ≤6 trang khác của mỗi sách).
- `test_book_meta.json` — `test.json` local không có tên sách/số trang (cả tập bị coi là 1 sách); file này lấy `original_filename`, `page_no` từ parquet gốc (thứ tự dòng khớp 4,999/4,999 id).
- `methods/dino_common/build_book_feat_cache.py` — memmap đặc trưng theo sách cho Method 28 (`C:/doclaynet_cache/method10/`).
