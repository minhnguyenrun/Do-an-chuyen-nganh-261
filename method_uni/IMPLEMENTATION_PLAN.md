# Kế hoạch Hiện thực Kiến trúc **Cascade-3.0 M2-DINO** cho Phân tích Bố cục DocLayNet

Tài liệu này tổng hợp và chốt kỹ thuật thực thi cho hai bản đặc tả trong thư mục `method_uni/`:
- [Kiến Trúc Đồ Thị DocLayNet.docx](file:///d:/Học%20kì%201%20năm%204/Đồ%20án%20chuyên%20ngành/Do-an-chuyen-nganh-261/method_uni/Kiến%20Trúc%20Đồ%20Thị%20DocLayNet.docx)
- [Tối Ưu Pipeline DocLayNet.docx](file:///d:/Học%20kì%201%20năm%204/Đồ%20án%20chuyên%20ngành/Do-an-chuyen-nganh-261/method_uni/Tối%20Ưu%20Pipeline%20DocLayNet.docx)

Toàn bộ phương pháp được hiện thực gói gọn trong **1 notebook end-to-end duy nhất**:
- [Cascade_3_0_M2_DINO_EndToEnd.ipynb](file:///d:/Học%20kì%201%20năm%204/Đồ%20án%20chuyên%20ngành/Do-an-chuyen-nganh-261/method_uni/Cascade_3_0_M2_DINO_EndToEnd.ipynb)

---

## 1. Tổng quan & Tính khả thi của thiết kế All-in-One Single Notebook

### 1.1. Tóm tắt kiến trúc Cascade-3.0 M2-DINO
Thay vì tiếp tục cơ chế cũ của `cascade-2.1` (chạy 3 subprocess tuần tự, lệch bộ nhãn zero-shot khi thiếu `List-item`, chạy `PP-OCRv5` toàn trang ~620 ms / 4,190 MB VRAM, và cắt multi-crop gửi `MinerU2.5-1.2B`), kiến trúc **Cascade-3.0 M2-DINO** chuyển sang hệ thống **2 tầng chạy thường trú trong đúng 1 tiến trình**:

1. **Tầng 1 — Hai detector bổ trợ họ kiến trúc (Dual-Family Full-Page Ensemble)**:
   - **Nhánh A (CNN Cục bộ + G2L-CRM)**: `DocLayout-YOLO` dùng checkpoint 11 lớp DocLayNet công khai `juliozhao/DocLayout-YOLO-DocLayNet-Docsynth300K_pretrained` (`doclayout_yolo_doclaynet_imgsz1120_docsynth_pretrain.pt`, ~20.1M tham số, `imgsz=1024–1120`, gỡ bỏ hoàn toàn ràng buộc hộp nhỏ `yolo_max_area`/`yolo_max_height`).
   - **Nhánh B (Transformer Toàn cục + FDR Decoder)**: `DEIM-D-FINE-L` (`ShihuaHuang95/DEIM`, ~30.8–31.2M tham số, `800×800`, **Selective FP16**) khởi tạo từ `docling-project/docling-layout-egret-large` (dự phòng ngày đầu: `docling-layout-egret-large` hoặc `docling-layout-heron-101`). Nhánh B chia sẻ trực tiếp **3 bản đồ đặc trưng FPN/PAN đa tỷ lệ** $\{P_3, P_4, P_5\}$ (`C=256`, strides `[8, 16, 32]`) sang Tầng 2 mà không chạy thêm backbone thị giác nào.
   - **Hợp nhất Class-Aware WBF**: Bảo toàn đầy đủ 3 vector xác suất 11 chiều (`prob_a`, `prob_b`, `prob_wbf`) và 9 chỉ số bất đồng/bất định, cắt trần tối đa $N \le 100$ nút/trang.
2. **Tín hiệu Văn bản Lai (Hybrid Text Policy)**:
   - **PDF số / DocLayNet `pdf_cells`**: Đọc trực tiếp qua `pdf_oxide` (~0.8 ms/trang), `PyMuPDF` (~4.6 ms/trang) hoặc cột `pdf_cells` trong parquet DocLayNet (`coverage >= 0.80` $\rightarrow m_i = 1$).
   - **Ảnh thuần / Scan (Lazy OCR)**: Chạy `PP-OCRv5_mobile_det` (`limit_side_len=960`, giảm 40.6% đỉnh VRAM) để lấy hình học dòng, rồi chỉ gọi `PP-OCRv5_mobile_rec` theo lô trên **tối đa 10 hộp bất định nhất**.
   - **Nhúng ngữ nghĩa + Kiểu chữ**: `minishlab/potion-base-8M` (256D) ghép 16 đặc trưng kiểu chữ/từ vựng = `272D`.
3. **Tầng 2 — Graph Builder + M2-DINO Graph Reranker (tự code PyTorch thuần, 6,722,496 tham số, 2.29 GFLOPs/trang)**:
   - Viết hoàn toàn bằng tensor đặc có mặt nạ (`N <= 100`, không phụ thuộc `PyTorch Geometric`), xuất ONNX/TensorRT sạch.
   - Cấy 3 cơ chế toán học cốt lõi:
     1. **Cổng hợp nhất đa phương thức LAVT của M2Doc** có mặt nạ thiếu dữ liệu $m_i \in \{0, 1\}$ với vector học được $t_{\text{null}}$.
     2. **Tinh chỉnh hộp lặp Look-Forward-Twice (LFT)** của DINO qua 4 tầng đồ thị.
     3. **Huấn luyện Contrastive DeNoising (CDN)** + modality dropout 50%.
   - **Bộ giải mã tất định 6 hành động**: `Keep/Delete` $\rightarrow$ `Relabel + LFT Box` $\rightarrow$ `Union-Find Merge` $\rightarrow$ `1D Gap-Snapped Split + 2-node Relabel` $\rightarrow$ `DocLayNet Non-Overlap + Text-Cell Snap`.
4. **Tầng 3 tùy chọn (Tắt mặc định)**: `Selective Full-Page Set-of-Mark (SoM) VLM Routing` cho 10–15% trang bất định cao nhất (vẽ `[1]..[K]` trên ảnh toàn trang `1036×1036` thay thế hoàn toàn multi-crop).

### 1.2. Tại sao hiện thực toàn bộ trong 1 Notebook là hoàn toàn khả thi?
| Khía cạnh | Phân tích kỹ thuật | Giải pháp trong Single Notebook |
|---|---|---|
| **VRAM thường trú** | Toàn bộ 2 detector + Lazy OCR + Potion-8M + Reranker 6.72M chỉ chiếm đỉnh ước tính **1,730 MB (1.69 GB)** | Chạy gọn trong 1 tiến trình duy nhất trên Colab T4 (16 GB) hoặc GPU laptop 4 GB mà không cần tách 3 subprocess. |
| **Kích thước mã nguồn** | Tầng 2 tự code rất gọn (PyTorch thuần, không phụ thuộc PyG/C++ custom ops) | Gom thành 12 section mô-đun hóa rõ ràng trong `Cascade_3_0_M2_DINO_EndToEnd.ipynb` với một cấu hình trung tâm `Cascade3Config`. |
| **Huấn luyện quy mô lớn (69,103 trang)** | Không cần chạy lại backbone Tầng 1 mỗi epoch | Đóng băng Tầng 1, hỗ trợ cache shard đầu ra WBF + đặc trưng RoI/FPN xuống đĩa/Google Drive để epoch sau train rất nhanh. |
| **Kiểm thử không cần tải model nặng** | Cần verify kiến trúc, gradient LFT, loss CDN, decoder và pipeline trước khi chạy GPU thật | Tích hợp `EXEC_MODE` gồm `'mock_smoke'`, `'real_infer'`, `'train_reranker'`, `'full_ablation'`. |

---

## 2. Chuẩn hóa Taxonomy 11 lớp DocLayNet

Khóa cứng ánh xạ 1-1 trên đúng 11 lớp chuẩn của DocLayNet, **tuyệt đối không gộp** `Section-header` / `paragraph_title` vào `Title`:

| Internal ID (`0..10`) | COCO ID (`1..11`) | Tên lớp chuẩn DocLayNet | Vai trò & Lưu ý |
|---:|---:|---|---|
| `0` | `1` | `Caption` | Nhóm dễ nhầm ngữ nghĩa (Lazy OCR ưu tiên) |
| `1` | `2` | `Footnote` | Lớp nhỏ / nhạy biên, hay ở cuối trang |
| `2` | `3` | `Formula` | Công thức độc lập |
| `3` | `4` | `List-item` | **13.34% tập test** (bị mất hoàn toàn ở PP-DocLayoutV3 zero-shot) |
| `4` | `5` | `Page-footer` | Phụ thuộc ngữ cảnh mép dưới trang |
| `5` | `6` | `Page-header` | Phụ thuộc ngữ cảnh mép trên trang |
| `6` | `7` | `Picture` | Khối hình ảnh (không đặt ngưỡng diện tích tối đa) |
| `7` | `8` | `Section-header` | **15.77% tập test** — tách biệt tuyệt đối với `Title` |
| `8` | `9` | `Table` | Bảng biểu |
| `9` | `10` | `Text` | **49.28% tập test** |
| `10` | `11` | `Title` | **0.30% tập test** — cần trọng số lớp nghịch đảo $\sqrt{N_c}$ |

Khi dùng checkpoint khởi tạo ngày đầu `docling-project/docling-layout-egret-large` (17 lớp):
- Ánh xạ 1-1 đúng 11 lớp khớp tên (`Caption`, `Footnote`, `Formula`, `List-item`, `Page-footer`, `Page-header`, `Picture`, `Section-header`, `Table`, `Text`, `Title`).
- Bỏ qua 6 lớp mở rộng (`Document Index`, `Code`, `Checkbox-Selected`, `Checkbox-Unselected`, `Form`, `Key-Value Region`) bằng cách lọc hoặc chuẩn hóa trên 11 lớp đích.

---

## 3. Đặc tả kỹ thuật từng tầng

### 3.1. Tầng 1 — Nhánh A (`DocLayout-YOLO`), Nhánh B (`DEIM-D-FINE-L`) & `Class-Aware WBF`
- **Nhánh A**: Nạp `juliozhao/DocLayout-YOLO-DocLayNet-Docsynth300K_pretrained` (`doclayout_yolo_doclaynet_imgsz1120_docsynth_pretrain.pt`), suy luận `imgsz=1120` (hoặc `1024`), `conf=0.10`, giữ mọi kích thước hộp. Trích vector xác suất 11 chiều đầy đủ từ head trước NMS/top-1 khi khả dụng (hoặc phân phối chuẩn hóa từ logits lớp).
- **Nhánh B**: Nạp `docling-project/docling-layout-egret-large` (hoặc checkpoint `DEIM-D-FINE-L` fine-tune 11 lớp), resize `800×800`, áp dụng **Selective FP16**:
  - Giữ **FP32** cho toàn bộ nút `GridSample` / `MSDeformAttn`, nhánh `dec_bbox_head` / `bbox_embed` và các phép `sigmoid` / `inv_sigmoid`.
  - Gắn `forward_hook` vào `model.model.encoder` (HybridEncoder) để thu thẳng 3 bản đồ đặc trưng đa tỷ lệ `[P3, P4, P5]` kích thước `[1, 256, H/8, W/8]`, `[1, 256, H/16, W/16]`, `[1, 256, H/32, W/32]`.
- **Class-Aware WBF (3 bước)**:
  1. Lọc ứng viên hai nhánh có `score >= 0.10`, chuẩn hóa về 11 ID `0..10`.
  2. Gom cụm **cùng lớp** có `IoU >= 0.55` bằng trung bình có trọng số $(w_A[c], w_B[c])$.
  3. Gom cụm **khác lớp** nhưng trùng vị trí rất cao (`IoU >= 0.70`) thành **1 `CandidateNode` duy nhất** lưu cả `prob_a[11]`, `prob_b[11]`, `prob_wbf[11]` và **9 đại lượng bất đồng/bất định**:
     `[max_pA, max_pB, entropy_A, entropy_B, js_div_AB, iou_AB, l1_coord_delta_AB, has_A, has_B]`.
  4. Cắt trần tối đa `N <= 100` nút theo `wbf_score`.

### 3.2. Chính sách Văn bản Lai (Hybrid Text Policy) & Lazy OCR
- **PDF số / `pdf_cells`**: Đọc cell + `font_size`, `is_bold`, `is_italic`; gán vào hộp ứng viên nếu độ phủ chữ trên hộp `>= 0.80` (hoặc tâm cell nằm trong hộp) $\rightarrow m_i = 1$.
- **Ảnh thuần / Scan (Lazy OCR)**:
  - Chạy `PP-OCRv5_mobile_det` (`limit_side_len=960`) lấy hộp dòng chữ.
  - Chỉ gọi `PP-OCRv5_mobile_rec` cho **tối đa 10 hộp bất định nhất** thỏa ít nhất 1 trong 3 điều kiện:
    - `(a)` Hai nhánh bất đồng lớp top-1 hoặc `js_div_AB > 0.25`;
    - `(b)` `wbf_score` nằm trong `[0.15, 0.72]`;
    - `(c)` Lớp top-1 thuộc `{Title, Section-header, Caption, Footnote, List-item}` với độ tin cậy `< 0.85`.
  - Hộp không chạy OCR giữ $m_i = 0$ và nhận vector học $t_{\text{null}}$.
- **Đặc trưng văn bản & kiểu chữ (`272D`)**: `potion-base-8M` (`256D`) + `16D` typographic/lexical:
  `[font_size_ratio, is_bold, is_italic, log_chars, log_words, log_lines, upper_ratio, digit_ratio, ends_with_punct, has_list_prefix, has_caption_prefix, math_symbol_ratio, mean_ocr_conf, text_coverage, is_native_pdf, has_text]`.

### 3.3. Graph Builder (`N <= 100`, tensor đặc có `adj_mask`)
- **Cạnh thưa có hướng `E`** (trung bình ~480 cạnh cho `N=60`): hợp của `(a)` láng giềng gần nhất 4 hướng (trên/dưới/trái/phải), `(b)` `4-NN` tâm hộp, `(c)` mọi cặp giao cắt (`IoU > 0`) hoặc bao hàm, `(d)` liền trước/sau theo thứ tự đọc heuristic (từ trên xuống dưới, cột trái sang phải) + tự vòng `(i, i)`.
- **Đặc trưng Det + Geo (`60D`)**: `11D prob_a + 11D prob_b + 11D prob_wbf + 9D disagreement + 18D page geometry`.
- **Đặc trưng Cạnh (`24D`)**: `5D relative center delta + 5D size-normalized delta + 8D alignment & gaps + 6D topology & reading order`.

### 3.4. M2-DINO Graph Reranker — Phân bổ chính xác `6,722,496` tham số

| # | Mô-đun con | Kiến trúc chi tiết | Số tham số |
|---:|---|---|---:|
| 1 | `VisualRoIEncoder` | `MultiScaleRoIAlign(7×7)` trên `{P3, P4, P5}` $\rightarrow$ `DWConv 3×3 (s=2)` + `PWConv(256)` $\rightarrow$ `AvgPool 2×2` $\rightarrow$ `Linear(1024→256) + LN` | **331,264** |
| 2 | `TextTypoEncoder` | `MLP(272→256→256) + LN` + tham số học `t_null (256D)` | **136,448** |
| 3 | `M2DocLAVTGatedFusion` | `W_v, W_t, W_out (256→256)` + `Gate MLP(769→256→256)` + `LN` | **460,800** |
| 4 | `DetGeo + BoxPos + Init` | `DetGeo(60→256→256+LN) [81,920]` + `BoxPos(256→256→256+LN) [132,096]` + `Init(512→256+LN) [131,840]` | **345,856** |
| 5 | `EdgeEncoder` | `Linear(24→128) + LN + GELU + Linear(128→256)` | **36,480** |
| 6 | `4× Edge-Cond GT + DINO LFT` | Mỗi tầng (`1,253,388`): MHSA (`8 heads, dk=32`) + Edge K/V/Bias + FFN(`1024`) + Edge Update(`768→256`) + Box Delta MLP(`256→256→256→4`) | **5,013,552** |
| 7 | `4 Multi-Task Heads` | `Relabel(256→256+LN→11) [69,131]` + `Keep(256→128→1) [33,025]` + `Split(256→128→3) [33,283]` + `Symmetric Merge(1024→256→1) [262,657]` | **398,096** |
| | **TỔNG CỘNG** | **26.9 MB (FP32) / 13.4 MB (FP16) · 2.29 GFLOPs/trang** | **6,722,496** |

Các phương trình lõi:
- **M2Doc LAVT Gate**:
  $$t_{\text{eff}, i} = m_i t_i + (1 - m_i) t_{\text{null}}, \quad f_{vt, i} = \text{GELU}(W_v v_i) \odot \text{GELU}(W_t t_{\text{eff}, i})$$
  $$g_i = \sigma(W_{g2}\text{ReLU}(W_{g1}[v_i; t_{\text{eff}, i}; f_{vt, i}; m_i])), \quad h_{\text{mm}, i} = \text{LN}(v_i + g_i \odot W_{\text{out}} f_{vt, i})$$
- **DINO Look-Forward-Twice (luôn tính `sigmoid` / `inv_sigmoid` ở FP32)**:
  $$b_i'^{(l)} = \sigma\left(\sigma^{-1}(\text{sg}[b_i'^{(l-1)}]) + \Delta b_i^{(l)}\right), \quad b_i^{(\text{pred}, l)} = \sigma\left(\sigma^{-1}(b_i'^{(l-1)}) + \Delta b_i^{(l)}\right)$$
- **Tổng hàm mất mát CDN có giám sát sâu** ($\gamma = [0.25, 0.50, 0.75, 1.0]$):
  $$\mathcal{L} = \sum_{l=1}^{4} \gamma_l \left(2.0\,\mathcal{L}_{\text{Focal}}^{\text{cls}}(l) + 1.5\,\mathcal{L}_{\text{BCE}}^{\text{keep}}(l) + 5.0\,\mathcal{L}_{L1}^{\text{box}}(l) + 2.0\,\mathcal{L}_{\text{GIoU}}^{\text{box}}(l)\right) + 2.0\,\mathcal{L}_{\text{Focal}}^{\text{merge}} + 1.5\,\mathcal{L}_{\text{split}}$$

### 3.5. Bộ giải mã tất định 6 hành động
1. **Keep / Delete**: Giữ nút có $p_{\text{keep}} \ge \tau_{\text{keep}}$ (`0.50`).
2. **Relabel + LFT Box**: Lấy nhãn `argmax(p_cls)` và hộp $b^{(\text{pred}, 4)}$.
3. **Symmetric Edge Merge (Union-Find)**: Gom thành phần liên thông các cạnh $(i, j)$ có $p_{\text{merge}} \ge \tau_{\text{merge}}$ (`0.55`) và cùng nhãn sau relabel; tạo hộp bao nhỏ nhất với điểm tin cậy trung bình theo diện tích.
4. **1D Gap-Snapped Split**: Nếu $p_{\text{split}} \ge \tau_{\text{split}}$ (`0.55`), xác định trục cắt (ngang/dọc) và vị trí cắt $r \in (0, 1)$, bắt dính vào khe trắng gần nhất giữa các dòng chữ (`line_boxes`) để tránh cắt ngang thân chữ, sinh 2 hộp con rồi chạy lại lượt forward nhẹ qua `Relabel Head` để chốt nhãn riêng cho từng phần.
5. **DocLayNet Non-Overlap & Text-Cell Snap**: Sắp xếp giảm dần theo $p_{\text{keep}} \cdot \max_c p_{\text{cls}, c}$; triệt tiêu cặp cùng lớp `IoU >= 0.50`, cắt gọn cạnh chồng lấn khi `0.15 < IoU < 0.50`, và căn nhẹ mép theo envelope text cell.

---

## 4. Lộ trình triển khai & Kiểm định Ablation 3 Mốc

1. **Mốc 1 — Baseline 11 lớp đơn nhánh**: Đánh giá độc lập Nhánh A (`doclayout_yolo_doclaynet_imgsz1120_docsynth_pretrain.pt`) trên tập validation DocLayNet, ghi nhận `mAP@0.5:0.95`, `AP50`, `F1@0.5`, AP của 4 lớp yếu (`List-item`, `Section-header`, `Page-header`, `Page-footer`) + `Title`, và độ trễ/VRAM thực đo.
2. **Mốc 2 — Dual-Family Class-Aware WBF**: Tích hợp Nhánh B (`docling-layout-egret-large` ngày đầu $\rightarrow$ `DEIM-D-FINE-L` fine-tune 11 lớp Selective FP16), tối ưu trọng số $(w_A[c], w_B[c])$ theo từng lớp trên validation và đo mức tăng Recall / mAP.
3. **Mốc 3 — M2-DINO Graph Reranker**: Huấn luyện `M2DinoGraphReranker` với CDN (25% nhiễu dương/âm/split/merge + 50% modality dropout) trên đầu ra WBF của tập train; kiểm định song song hai chế độ **PDF text** và **Lazy OCR** (`max_boxes ∈ {5, 10, 15}`) trên tập test để chốt ngưỡng tối ưu.

---

## 5. Cấu trúc 12 Section trong Notebook duy nhất

[Cascade_3_0_M2_DINO_EndToEnd.ipynb](file:///d:/Học%20kì%201%20năm%204/Đồ%20án%20chuyên%20ngành/Do-an-chuyen-nganh-261/method_uni/Cascade_3_0_M2_DINO_EndToEnd.ipynb) tổ chức gọn trong 1 file tự chạy được cả trên **Google Colab (T4/L4/A100)** lẫn **Local Python 3.12 (Windows/Linux)**:

- **Section 0**: Kiểm tra phần cứng, bootstrap workspace & Google Drive (tùy chọn).
- **Section 1**: Cài đặt thư viện & Khóa cứng `Cascade3Config` + Taxonomy 11 lớp DocLayNet.
- **Section 2**: Nạp dữ liệu DocLayNet / PDF / Ảnh & Chính sách Văn bản Lai (`Potion-8M` + `16D Typo` + `Lazy OCR`).
- **Section 3**: Tầng 1 — Nhánh A (`DocLayout-YOLO`), Nhánh B (`DEIM-D-FINE-L` Selective FP16 + FPN Hook), và `MockStage1Pair`.
- **Section 4**: `Class-Aware WBF` bảo toàn phân phối hai nhánh + `Lazy OCR Gating` + Bộ tối ưu trọng số lớp.
- **Section 5**: `Graph Builder` (`60D Node`, `24D Edge`, tensor đặc có mặt nạ không phụ thuộc PyG).
- **Section 6**: `M2-DINO Graph Reranker` (đúng **6,722,496 tham số**) + Cell kiểm chứng tham số & gradient LFT.
- **Section 7**: Bộ giải mã tất định 6 hành động (`Keep/Delete`, `Relabel`, `LFT Box`, `Union-Find Merge`, `1D Gap-Snapped Split`, `Non-Overlap`) + Hook Stage-3 SoM VLM tùy chọn.
- **Section 8**: Bộ tăng cường `Contrastive DeNoising (CDN)` & Vòng lặp huấn luyện giám sát sâu 4 tầng.
- **Section 9**: `Cascade3M2DinoRunner` thường trú một tiến trình & Hướng dẫn/Export `ONNX Selective FP16`.
- **Section 10**: Đánh giá chuẩn DocLayNet 11 lớp (`COCO mAP@0.5:0.95`, `AP50`, `F1@0.5`, 4 lớp yếu) & Bảng so sánh Ablation 3 mốc + Trực quan hóa.
- **Section 11**: Smoke Test End-to-End tự động (xác nhận `6,722,496` tham số, LAVT gate, DINO LFT gradient, `Stage1DiskCache` FP16, huấn luyện CDN tự thích nghi GPU + kiểm chứng nhánh T4 FP16+GradScaler, resume checkpoint, unit test đủ 6 hành động decoder, và chạy pipeline hoàn chỉnh trên 5 ảnh thật từ `datasets/doclaynet_val`).

---

## 6. Phân định Thành phần Train vs Đóng băng & Chiến lược Tối ưu Huấn luyện Theo GPU

### 6.1. Khi train ta sẽ train những phần nào?

| Thành phần | Trạng thái | Tham số | Chi tiết thực thi |
|---|---|---:|---|
| **Nhánh A** (`DocLayout-YOLO`) | **Đóng băng (Frozen)** | ~20.1M | Nạp thẳng trọng số 11 lớp DocLayNet công khai (`79.7% mAP`), không train lại. |
| **Nhánh B** (`DEIM-D-FINE-L`) | **Tùy chọn Pha A** | ~31.0M | Ngày đầu dùng thẳng `docling-layout-egret-large` (đóng băng); nếu có GPU ≥ 16 GB thì fine-tune 11 lớp bằng `ShihuaHuang95/DEIM` (gợi ý qua `build_branch_b_finetune_recipe`) rồi xuất **Selective FP16**. |
| **Hybrid Text / Lazy OCR + `potion-base-8M`** | **Đóng băng (Frozen)** | ~30 MB | Trích `PyMuPDF`/`pdf_oxide`, `PP-OCRv5_mobile` và embedding tĩnh 256D không cập nhật gradient. |
| **Trọng số `Class-Aware WBF`** (`w_A[c], w_B[c]`) | **Hiệu chỉnh trên `val`** | 22 số | Quét lưới theo từng lớp bằng `optimize_wbf_class_weights` trên tập validation. |
| **`M2DinoGraphReranker`** | **Train chính (Pha B — Bắt buộc)** | **6,722,496** | Train toàn bộ 7 khối con (RoI Enc, Text/Typo Enc, LAVT Gate, DetGeo+Pos, Edge Enc, 4× Edge-Cond GT + LFT, 4 Heads) bằng CDN (25% mẫu tổng hợp) + Modality Dropout 50%. |
| **Ngưỡng Decoder** (`tau_keep, tau_merge, tau_split`) | **Hiệu chỉnh sau train** | 3 số | Quét ngưỡng trên validation sau khi train xong bằng `calibrate_decoder_thresholds` để tối đa `F1@0.5`. |

### 6.2. Ma trận Tối ưu Tự động Theo GPU (`GPUTrainingProfile`)

Notebook tự nhận diện VRAM và Compute Capability qua `detect_gpu_profile()` để cấu hình `train_m2dino_reranker()` tối ưu cho đúng phần cứng:

| Tier GPU | Ví dụ phần cứng | AMP Precision | TF32 | GradScaler | Grad Ckpt | Fused AdamW | Grad Accum (`eff_lr`) | `torch.compile` |
|---|---|---|:---:|:---:|:---:|:---:|---|:---:|
| `cpu` | Máy không GPU | `fp32` | Tắt | Tắt | Tắt | Tắt | `4` (`1.0e-4`) | Tắt |
| `low_vram_4gb` | RTX 3050 Ti / GTX 1650 (4–6 GB, `sm_86`) | `bf16` (Ampere+) / `fp16` | Bật (Ampere+) | Chỉ khi `fp16` | **Bật** | Bật | `16` (`2.0e-4`) | Tắt |
| `mid_vram_16gb` | NVIDIA T4 (`sm_75`), RTX 4060/3060 (8–16 GB) | `fp16` (Turing) / `bf16` (Ada+) | Bật (`sm>=80`) | **Bật** (T4 `fp16`) | Tắt | Bật | `16` (`2.0e-4`) | Tắt |
| `high_vram_24gb` | L4 / RTX 3090 / RTX 4090 (24 GB) | `bf16` | **Bật** | Tắt | Tắt | Bật | `32` (`2.83e-4`) | Bật (Linux) |
| `datacenter_40gb_plus` | A100 / H100 (40–80 GB) | `bf16` | **Bật** | Tắt | Tắt | Bật | `64` (`4.0e-4`) | Bật (Linux) |

### 6.3. Quy trình 2 Pha Tránh Tràn RAM/VRAM (`Stage1DiskCache` + `unload_stage1`)
1. **Pha Cache Tầng 1**: Chạy Nhánh A + Nhánh B (đóng băng) một lượt trên các trang train/val, lưu `dets_a`, `dets_b` và `{P3, P4, P5}` dưới dạng `FP16 CPU` từng trang vào `Stage1DiskCache` (`stage1_cache/<split>_<image_id>.pt`, có thể resume nếu bị ngắt).
2. **Giải phóng & Train Tầng 2**: Gọi `runner.unload_stage1()` để xả hoàn toàn model Tầng 1 khỏi VRAM, sau đó train `M2DinoGraphReranker` trực tiếp từ `Stage1DiskCache` với `MultiScaleRoIAlign` chạy ở FP32 (bên trong `autocast(enabled=False)`) để tránh sai số tọa độ và lỗi dtype dưới `bf16`/`fp16`. Hỗ trợ lưu & resume checkpoint (`m2dino_reranker_last.pt` và `m2dino_reranker_best.pt`).
