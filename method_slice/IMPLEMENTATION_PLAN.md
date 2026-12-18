# Kế Hoạch Hiện Thực Cascade-3.5 (Proposal-Guided, Geometry-Preserving M2Doc-DINO)

Tài liệu thiết kế chi tiết cho nâng cấp **Cascade-3.5** từ bản thiết kế [Nâng Cấp Kiến Trúc M2-DINO.docx](./Nâng%20Cấp%20Kiến%20Trúc%20M2-DINO.docx) và toàn bộ hạ tầng tối ưu phần cứng đã kiểm chứng từ [Cascade_3_0_M2_DINO_EndToEnd.ipynb](../method_uni/Cascade_3_0_M2_DINO_EndToEnd.ipynb).

---

## 1. Chẩn đoán Nghịch lý `AP95` & Phân cực 11 Lớp trên DocLayNet Test (4,999 ảnh)

Mặc dù Cascade-3.0 M2-DINO cải thiện mạnh chất lượng ngữ nghĩa và cấu trúc trang (`Perfect`: `32.57% -> 46.31%`, `St-F1`: `89.94%`, `AP75`: `81.10%`), tổng `mAP` bị kéo tụt `73.71% -> 71.09%` bởi 4 cơ chế lỗi cộng hưởng tại dải `IoU >= 0.80` và vật thể nhỏ (`AP_S`):

1. **Hiệu ứng nhòe biên của WBF (`conf_type='avg'`)**: Trộn hai họ khác phân phối (YOLO sắc nét `39.17% AP95` với DETR/Transformer lệch lề) kéo `AP95` rơi `-11.37` điểm ngay ở Mốc 2 và làm nhòe hộp nhỏ (`24x24px` lệch `1–1.5px` đã rớt `IoU` xuống `0.78–0.85`).
2. **Lệch pha Phân loại – Định vị (Classification–Localization Misalignment)** của DINO chuẩn: Focal Loss phân loại tách rời L1 + GIoU khiến hộp lỏng (`IoU ~ 0.65–0.75`) có thể đạt score cao hơn hộp bám sát (`IoU >= 0.95`), chiếm đầu bảng PR và thành FP ở dải IoU chặt.
3. **Gộp quá tay (`Mrg↓ = 4.28%`) & Bẫy cắt ngưỡng cứng (`tau_keep = 0.55`)**:
   - Gộp nhầm các `List-item` có thụt lề treo hoặc `Section-header` đứng sát dọc vi phạm quy chuẩn DocLayNet.
   - Cắt cứng `0.55` làm mất phần đuôi PR của `COCO mAP` (`-2.78 mAP`), đặc biệt trên lớp hiếm như `Title` (`0.30%`) và `Footnote` (`0.31%`).
4. **Rủi ro Full FP16 tại `MSDeformAttn` / `GridSample` / `inverse_sigmoid`** và **Late Fusion vô hướng $\alpha$** trên `Picture` (`-18.45 AP` dù `St-F1 +13.98`, chiếm `45.3%` tổng tổn thất mAP do chữ nội bộ đồ thị kéo lệch biên) & `Table` (chưa tắt text-cell snap).

---

## 2. Lộ trình Kiến trúc 3 Tầng Nâng cấp

| Tầng | Mục tiêu chính | Thành phần cốt lõi | Chi phí huấn luyện |
|---|---|---|---|
| **Tầng 0** *(0-Epoch)* | Khôi phục độ chặt biên ngay trên dự đoán hiện có & hiệu chuẩn 11 lớp | 1. **Selective FP16**: ép `GridSample` (`MSDeformAttn`), `inverse_sigmoid`, `Late Fusion` và `reg_branches` chạy **FP32**.<br>2. **Tắt Text-Cell Snap** tuyệt đối cho `Picture` (`6`) & `Table` (`8`).<br>3. **Sharp-Weighted Box Selection (`SWBS 85/15`)**: ghép `IoU >= 0.65`, giữ biên sắc nét YOLO (`0.85 * box_YOLO + 0.15 * box_M2D`) cho 5 lớp thiên thị giác (`Picture`, `Table`, `Page-header`, `Title`, `List-item`), lấy nhãn & xác suất hiệu chuẩn từ M2-DINO; ưu tiên M2-DINO cho 4 lớp ngữ cảnh (`Page-footer`, `Section-header`, `Formula`, `Footnote`).<br>4. **11 Per-Class `IsotonicRegression` Calibrator** fit trên `val`.<br>5. **Tách ngưỡng COCO (`score >= 0.001` top-100)** khỏi **vector 11 ngưỡng `tau_per_class`** cho `St-F1 / Perfect`.<br>6. **Luật Non-Merge DocLayNet**: cấm gộp dọc `List-item` & `Section-header`. | **0 epoch** (fit calibrator & tìm `tau_per_class` trên `val`) |
| **Tầng 1** *(Cascade-3.5 Core)* | Hợp nhất từ gốc bên trong Decoder M2Doc-DINO (`dino_m2doc_r50.pth` / `r101`) | 1. **Đóng băng 100%** ResNet Backbone, Multilingual BERT `grid_head`, Early Fusion & DINO Encoder.<br>2. **Proposal-Guided Query Injection (`900 -> 300` queries)**: bơm top `100–150` hộp YOLO (`cxcywh_norm` trong `inverse_sigmoid`) kèm `ZeroInitBoxDeltaGate` (`tanh(g_l) * delta`, khởi tạo `0` -> lệch tọa độ bước đầu = `0.0`).<br>3. **TextDensityModalityGate (Late Fusion)**: MLP 2 tầng `[h_q; rho_text; geo_4D] -> sigma(...)`, bias khởi tạo tại `g_0 ≈ 0.50`, tự đóng cổng văn bản trên `Picture`/`Table`.<br>4. **LoRA Cross-Attention Decoder** (hoặc mở Decoder) + **IoU-Aware Score Head** (`p_cls^(1-β) * IoU_hat^β`).<br>5. **Align-DETR Loss** (`α=0.25, τ=1.5, k=4` tầng giữa, `k=1` Hungarian tầng cuối) + **L1 (5.0) + MPDIoU (2.0)** + giảm `box_noise_scale` CDN (`0.4`). | Nhẹ (`3–6` epochs, chỉ train Decoder/LoRA & 3 cổng nhẹ) |
| **Tầng 2** *(Tùy chọn)* | Giải cứu `AP_S` & `AP95` ở độ phân giải `stride 4` | 1. **`P2BoxAlignedRefiner`**: trích `RoIAlign(7x7, spatial_scale=0.25)` ở FP32 từ bản đồ `P2` (stride 4) của ResNet đóng băng chỉ cho **top-60** hộp cuối; lớp `Linear(256 -> 4)` **khởi tạo bằng 0**.<br>2. **Native PDF Text Priority**: ưu tiên `pdf_cells` / `PyMuPDF` / `pdf_oxide` (`0.8–4.6 ms/trang`) thay OCR toàn trang (`620 ms`). | `1–2` epochs (đóng băng toàn bộ Tầng 1, chỉ train đầu P2 bằng `L1 + MPDIoU`) |

---

## 3. Tối ưu Phần cứng & Bền vững Phiên Chạy (kế thừa `Cascade-3.0`)

Mọi nút thắt từ quá trình train `Cascade-3.0` trên Colab Pro L4 và laptop 4 GB VRAM đều được tích hợp sẵn ngay từ đầu trong [Cascade_3_5_M2Doc_DINO_EndToEnd.ipynb](./Cascade_3_5_M2Doc_DINO_EndToEnd.ipynb):

- **Pre-Torch Cell Order (`0A -> 0B -> 0C`)**: kiểm tra GPU/Disk trước, ghim `torch/torchvision/torchaudio/triton` trong constraints `pip --prefer-binary --progress-bar off` để không phá vỡ PyTorch gốc trên Colab Python 3.13.
- **Tự thích nghi `GPUTrainingProfile`**:
  - `low_vram_4gb` (`< 8 GB`, ví dụ RTX 3050 Ti): `train_bs=2`, `grad_accum=8`, `grad_checkpointing=True`, `BF16` (`sm_86`) hoặc `FP16 + GradScaler`.
  - `mid_vram_16gb` (T4): `train_bs=4`, `grad_accum=4`, `FP16 + GradScaler`.
  - `high_vram_24gb` (L4): `train_bs=8`, `grad_accum=2`, `BF16`, `TF32=True`, `Fused AdamW`.
  - `datacenter_40gb_plus` (A100): `train_bs=16`, `grad_accum=1`, `BF16`, `TF32=True`, `Fused AdamW`.
- **Differential Learning Rate 3 Tầng**: `lr_decoder = 5e-5`, `lr_lora = 1e-4`, `lr_new_gates = 2e-4` (co giãn theo `sqrt(eff_bs / 16)`), Cosine Annealing + Warmup 5%.
- **Batched GPU + Zero `.item()` Sync mỗi bước**:
  - Đệm batch `[B, Q, ...]` + `YOLOProposalDiskCache` cache sẵn đề xuất YOLO + `ThreadPoolExecutor` prefetch đa luồng + `_PERSISTENT_C35_RAM_CACHE` (giới hạn `55%` RAM trống).
  - Cộng dồn loss trên tensor GPU, chỉ `.item()` khi ghi log định kỳ.
- **Chống phình RAM `glibc` trên Colab**: gọi `gc.collect()` + `ctypes.CDLL('libc.so.6').malloc_trim(0)` cuối mỗi epoch.
- **Cross-GPU Resume an toàn & Google Drive Sync**: lưu `best.pt` + `last.pt` lên Google Drive, kiểm tra `ckpt.get('scaler') is not None and use_scaler` để resume xuyên GPU (`BF16 L4 <-> FP16 T4`) không lỗi.

---

## 4. Giao thức Kiểm thử & Đánh giá Chuẩn `main`

- **Unit & Invariant Tests** (`verify_cascade35.py`):
  - Tầng 0: `Picture`/`Table` giữ nguyên tọa độ khi text-snap; `List-item`/`Section-header` không bị gộp dọc; SWBS bảo toàn hình học YOLO; Isotonic Calibrator đơn điệu; tách 2 đầu ra COCO vs Strict-F1.
  - Tầng 1: `ZeroInitBoxDeltaGate` lệch `0.000000` tại step 0 và nhận gradient khác 0; `TextDensityModalityGate` khởi tạo `g_0 ≈ 0.50`; `LoRALinear` giữ nguyên trọng số gốc tại step 0; `MPDIoU(b, b) == 0.0`; `Align-DETR` (`k=4` giữa, `k=1` cuối) hữu hạn dưới `BF16` và `FP16 + GradScaler`.
  - Tầng 2: `P2BoxAlignedRefiner` lệch `0.000000` tại step 0; `train_p2_refiner` chỉ cập nhật tham số P2 và đóng băng 100% Tầng 1.
  - Benchmark thực tế trên RTX 3050 Ti: đo tốc độ `batch_size=1` vs `batch_size=4` và VRAM đỉnh.
- **Bảng Báo cáo Chuẩn `main` (Bảng 6.19)**: `mAP`, `AP50`, `AP75`, `AP95`, `AP_S`, `St-F1`, `Ma-F1`, `Mrg↓`, `Spl↓`, `Cls-Acc`, `Perfect`, `s/trang` + bảng **Tightness Gap (`AP50 - AP`)** đủ 11 lớp DocLayNet.
