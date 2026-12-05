# Kiến trúc Cascaded Layout hiện tại (`cascade-2.1`)

Tài liệu hợp nhất mới nhất mô tả **kiến trúc và thuật toán đang chạy** trong `method2/src/cascaded/` (`ALGORITHM_VERSION = 'cascade-2.1'`, `schema_version = 'cascaded-layout-v2.1'`), được sử dụng bởi:
- `method2/Cascaded_Layout_V3_Colab_EndToEnd.ipynb`
- `method2/Cascaded_Layout_V3_YOLO_MinerU.ipynb`
- `method2/Cascaded_Layout_S_YOLO_MinerU.ipynb`

> **Lưu ý:** `cascaded_layout_architecture_current.md` là snapshot lịch sử bản v1 (đã lỗi thời). Mọi chi tiết dưới đây phản ánh trực tiếp mã nguồn hiện hành tại `method2/src/cascaded/`.

---

## 1. Thành phần model & Cơ chế thực thi

### 1.1. Các model tham gia

| Thành phần | Model mặc định | Vai trò trong pipeline | Nguồn code |
|---|---|---|---|
| **Detector chính** | `PP-DocLayout-S` (`variant='s'`) hoặc `PP-DocLayoutV3` (`variant='v3'`) | Cung cấp baseline mạnh (`score >= 0.45`); bản V3 có thêm polygon/mask và reading order | `adapters.py`, `v3_geometry.py` |
| **Detector bổ sung** | `DocLayout-YOLO-DocStructBench` (`imgsz=1024`, `conf >= 0.10`) | Chỉ xét **bbox nhỏ** (`area <= 2%` trang và `height <= 8%` trang) để hỗ trợ/bắt sót hoặc phát hiện xung đột | `fusion.py` (`small`) |
| **OCR** | `PP-OCRv5_mobile_det` + `PP-OCRv5_mobile_rec` | Cung cấp polygon dòng, `rec_score`, `transcript`. Polygon dòng là bằng chứng hình học cốt lõi cho gating & attribution | `core.py`, `attribution.py` |
| **VLM vùng khó** | `opendatalab/MinerU2.5-2509-1.2B` (`layout_detect`, FP16/SDPA) | Phân tích lại các vùng crop `true_conflict` hoặc `orphan` có dòng OCR; không gọi nhận dạng nội dung | `runner.py`, `inference_policy.py` |
| **Semantic Head (tùy chọn)** | `potion-base-8M` (256D) + 14 đặc trưng hình học/văn bản (270D) | Thay/bổ sung heuristic `S_lex` cho semantic gate và trọng tài xung đột PP–YOLO khi bật cờ semantic | `semantic.py`, `semantic_features.py` |

### 1.2. Thực thi 3 pha tuần tự (`runner.py`)
Để chạy ổn định trên GPU VRAM thấp (như Windows 4GB), `Experiment` chạy tuần tự theo pha và lưu cache trung gian theo hash cấu hình (`outputs/cascaded_layout/<s|v3>/<real|mock>/v2.1/<hash>/`):

```text
Pha 1: Paddle (PP-DocLayout + PP-OCRv5) trong subprocess → lưu cache → đóng tiến trình Paddle
Pha 2: DocLayout-YOLO toàn trang                        → lưu cache → giải phóng YOLO
Pha 3: prepare_layout() → MinerU crop (batch=1) → finish_layout() → lưu result.json + giải phóng MinerU
```

---

## 2. Sơ đồ luồng xử lý tổng thể

```mermaid
flowchart TD
    IMG[Ảnh trang gốc] --> PP[PP-DocLayout S/V3]
    IMG --> OCR[PP-OCRv5 det + rec]
    IMG --> YOLO[DocLayout-YOLO imgsz=1024]

    PP --> F1[PP score >= 0.45 → Strong Baseline]
    YOLO --> F2[Lọc bbox nhỏ: area<=2% & h<=8%]
    F1 --> FUSION
    F2 --> FUSION[Tầng 1-2: fusion.prepare_layout]
    OCR --> FUSION

    FUSION --> KEEP1[Vùng đã chốt + Recovery + Expansion]
    FUSION --> ARB{Bật Semantic Arbitration?}
    ARB -->|Có & đủ an toàn| COMMIT_ARB[RELABEL / KEEP trực tiếp]
    ARB -->|Không / Abstain| TARGETS[Targets: true_conflict + orphan]

    TARGETS --> POLICY[inference_policy: Crop + Layout size + Token cap]
    POLICY --> MINERU[MinerU2.5 layout_detect]
    MINERU --> ATTR[Tầng 3: attribution.finish_layout]
    KEEP1 --> ATTR

    ATTR --> OUT[final_detections + review_evidence + decisions]
```

---

## 3. Cấu hình & Tham số mặc định (`types.py::Config`)

| Nhóm | Tham số | Mặc định | Ý nghĩa |
|---|---|---:|---|
| **Detector & Gating** | `low` / `high` | `0.10` / `0.45` | Ngưỡng lọc proposal / ngưỡng baseline mạnh |
| | `nms_iou` | `0.50` | Ngưỡng IoU khớp vùng & khử trùng |
| | `line_coverage` | `0.80` | Tỷ lệ diện tích polygon dòng nằm trong bbox để gán chủ |
| | `yolo_max_area` / `yolo_max_height` | `0.02` / `0.08` | Giới hạn kích thước vai trò box nhỏ của YOLO |
| **Inference (MinerU)** | `max_crops` / `crop_edge` / `max_tokens` | `8` / `768` / `512` | Ngân sách tối đa mỗi trang (`batch_size=1`) |
| **Attribution v2.1** | `min_replace_gain` | `0.10` | Mức tăng `Q` tối thiểu để REPLACE/ADD/ABSORB thắng KEEP |
| | `min_semantic_score` | `0.60` | Ngưỡng semantic tối thiểu cho recovery & MinerU |
| | `max_foreign_ink` | `0.10` | Tỷ lệ diện tích chữ ngoại lai tối đa trong candidate độc lập |
| | `max_nontext_overlap` / `protected_iou` | `0.15` / `0.15` | Bảo vệ vùng phi chữ (`image`, `chart`, `table`, `formula`) |
| | `snap_cov_x` / `snap_cov_y` / `snap_center_margin` | `0.85` / `0.50` / `0.10` | Điều kiện snap trục Y cho dòng ngang (`<= 10°`) |
| | `orphan_line_fraction` | `0.80` | Tỷ lệ số dòng mục tiêu tối thiểu cho partition nhánh orphan |
| | `partition_iou` / `candidates` / `beam` | `0.30` / `24` / `32` | Ràng buộc & kích thước tìm kiếm beam search partition |
| **Cờ bật/tắt** | `enable_yolo`, `enable_recovery`, `enable_mineru` | `True` | Bật các nhánh chính |
| | `enable_wbf` | `False` | WBF tùy chọn cho cặp PP–YOLO 1-1 cùng nhãn |
| **Cờ V3 (opt-in)** | `enable_v3_polygons`, `enable_v3_reading_order` | `False` | Khai thác mask polygon & đồ thị thứ tự đọc của PP-DocLayoutV3 |
| | `enable_geometry_refinement`, `enable_adaptive_inference` | `False` | Tinh chỉnh bbox candidate & crop/token thích ứng |
| | `enable_semantic_arbitration`, `enable_semantic_quality` | `False` | Dùng learned semantic head cho trọng tài xung đột & tính `Q` |

---

## 4. Chi tiết Thuật toán từng Tầng

### 4.1. Chuẩn hóa nhãn (`types.py::label_for`)
- Ánh xạ các alias tương đương về taxonomy chuẩn (11 lớp `CATEGORIES`):
  - `figure`, `picture` → `image`
  - `plain text`, `abstract`, `content`, `reference_content` → `text`
  - `figure_caption`, `figure_title`, `table_caption`, `image_caption`, `table_title`, `chart_title` → `caption`
  - `display_formula`, `inline_formula`, `equation`, `isolate_formula` → `formula`
  - `formula_caption` → `formula_number`; `table_footnote`, `page_footnote` → `footnote`
  - `section_header` → `paragraph_title`; `list`, `list-item` → `list_item`; `abandon` → `unknown`
- **Giữ riêng** `doc_title`, `paragraph_title`, và `title` (chỉ xem là `compatible` khi đối chiếu PP–YOLO, không gộp mất subtype).

---

### 4.2. Tầng 1–2: Fusion, Recovery & Tạo Targets (`fusion.py::prepare_layout`)

1. **Khởi tạo Baseline PP:**
   - Lọc mọi proposal `score >= 0.10`.
   - Các proposal của PP có `score >= 0.45` và `label != 'unknown'` đưa vào `regions` (`stage='strong'`).
   - Gán dòng OCR (`assign`): dòng `L` thuộc vùng `B` nếu `coverage(L, B) = area(L ∩ B) / area(L) >= 0.80` (dùng V3 polygon nếu `enable_v3_polygons=True`). Chọn vùng có coverage cao nhất, hòa thì chọn diện tích nhỏ nhất.

2. **Xử lý DocLayout-YOLO (theo `score` giảm dần):**
   - Bỏ qua nếu `not enable_yolo` hoặc không thỏa kích thước nhỏ (`area <= 0.02` và `height <= 0.08`).
   - Tìm `matches` (`IoU >= 0.50`) và `nested` (`area(q ∩ r) / area(q) >= 0.80`) trong `regions`:
     - **Cùng nhãn / tương thích:** Giữ PP (`KEEP`), cộng dồn `source_ids`. Nếu bật `enable_wbf` và khớp 1-1 cùng nhãn, `yolo.score >= 0.25`: tính trung bình có trọng số theo score, chỉ nhận nếu giữ nguyên toàn bộ dòng cũ, không nuốt dòng mới và không chạm vùng khác (`IoU < 0.15`).
     - **Nằm trong vùng PP (`nested`):** Ghi nhận quan hệ vùng con (`KEEP`), không tạo detection trùng.
     - **Khác nhãn (`matches` có PP):**
       - Nếu `yolo.score < 0.25` hoặc `pp_score - yolo.score >= 0.35`: PP thắng (`KEEP`, `pp_dominance`).
       - Nếu `yolo.score >= 0.25`, `pp_score >= 0.30` và `|pp_score - yolo.score| < 0.35`: đưa vào `conflicts`.
       - Còn lại: giữ PP vì score hai model chưa hiệu chuẩn.
     - **Độc lập (`candidates`):** Nếu `q.score >= 0.45`, có dòng chưa gán (`>= 0.80`), đạt `passes_recovery_semantics`, không tranh chấp dòng với candidate khác nhãn, và không đè vùng `locked` (`IoU >= 0.15` hoặc phủ `>= 80%`) → `ADD` (`stage='yolo_small'`).

3. **Recovery (khi `enable_recovery=True`):**
   - **Khung yếu (`0.10 <= score < 0.45`):** Duyệt PP yếu (trừ `image`) và YOLO nhỏ yếu; chỉ `ADD` (`stage='recovery'`) nếu có dòng chưa gán, qua semantic gate (`>= 0.60`), không tranh chấp và không đè vùng `locked`.
   - **Mở rộng biên (`text`, `list_item`):** Dòng chưa có chủ `L` được nhập vào vùng `R` (không nằm trong `conflicts`) nếu `expansion_supported` đúng (`rec_score >= 0.75`, chiều cao lệch `< 20%`, không mở đầu heading/caption/list mới), chồng lấp ngang `>= 0.80`, khoảng cách dọc `<= median_h`, không làm tăng giao cắt với vùng khác, và thỏa lệch lề trái `<= h` (hoặc có bằng chứng `reading_graph` cho dòng thụt đầu dòng). Chỉ mở rộng khi có đúng 1 chủ hợp lệ.
   - **Ảnh yếu (`weak_images`):** Proposal PP `label='image'` có `score < 0.45` và không giao cắt với bất kỳ vùng nào trong `regions` → `ADD` (`line_ids=[]`, bảo toàn chủ dòng cũ nếu có).

4. **Trọng tài xung đột & Tạo Targets:**
   - Nếu `enable_semantic_arbitration=True`: Với xung đột 1-1 cùng nhóm `TEXT`, đủ an toàn hình học & `rec_score >= 0.75`, tính điểm kết hợp cho cả hai nhãn trên bbox của PP:
     $$\text{joint} = 0.55 \times \text{det\_score} + 0.45 \times P_{\text{semantic}}(\text{label})$$
     Nếu $\max(\text{joint}) \ge 0.65$ và $\text{margin} \ge 0.15$ → commit nhãn thắng (`RELABEL` hoặc `KEEP`), loại khỏi `conflicts`.
   - Các `conflicts` còn lại được gộp thành phần liên thông theo `fallback_baseline` thành target `reason='true_conflict'`.
   - Các dòng chưa có chủ còn lại được gom cụm (`cluster_orphans`) thành target `reason='orphan'`.

---

### 4.3. Chính sách Crop & Gọi MinerU (`inference_policy.py`, `runner.py`)
- Chỉ gọi MinerU cho các target có `line_ids` khác rỗng, tối đa `max_crops = 8` crop/trang.
- **Chế độ mặc định (`enable_adaptive_inference=False`):**
  - `context_box`: mở rộng mỗi cạnh `20%` kích thước target (tối thiểu `2 * median_line_height`), clamp trong trang.
  - Resize về `(768, 768)`, `max_new_tokens = 512`.
- **Chế độ thích ứng (`enable_adaptive_inference=True`):**
  - Crop chặt: mở rộng mỗi cạnh $\max(1, \min(0.10 \times \text{size}, 1.5 \times h))$.
  - Kích thước cạnh mục tiêu: `448` (nếu $\le 3$ dòng và $\le 1$ fallback) hoặc `560`, làm tròn xuống bội số `28px` theo ngân sách diện tích.
  - Token cap động: $\min(768, \max(96, 32 + 28 \times \max(|\text{lines}|, |\text{sources}|)))$.

---

### 4.4. Tầng 3: Hậu xử lý MinerU v2.1 (`attribution.py::finish_layout`)

Nguyên tắc cốt lõi: **Cố định ownership dòng OCR trước khi xét bất kỳ target nào**, không clip bbox MinerU theo target và không dùng tỷ lệ diện tích nằm trong target.

1. **Bước 1 — Quy đổi tọa độ & Lọc ngữ cảnh (`candidate_boxes`):**
   - Quy đổi bbox chuẩn hóa từ crop về trang gốc. Tùy chọn chạy `refine_candidate_bbox` nếu `enable_geometry_refinement=True`.
   - Nếu không chạm dòng mục tiêu nào → `PURE_CONTEXT_BOX` (loại).

2. **Bước 2 — Liên kết dòng, Snap & Kiểm tra nhiễm (`candidate_boxes`):**
   - Mỗi dòng mục tiêu chạm bbox phải đạt `coverage >= 0.80` (`normal`) hoặc đủ điều kiện `snap` trục Y: dòng gần ngang ($\le 10^\circ$), `CovX >= 0.85`, `CovY >= 0.50`, tâm dọc cách mép bbox $\ge 0.10 \times h$. Nếu vi phạm → `HORIZONTAL_SPLIT_UNVERIFIED` hoặc `LINE_BISECTION`.
   - Nếu có dòng `snap`, nới cạnh trên/dưới theo envelope dòng rồi kiểm tra lại toàn bộ liên kết.
   - Kiểm tra cụm dòng liên thông (`len(cluster(own)) == 1`), bảo vệ vùng `VISUAL` (`protected_overlap <= 0.15`), và `scored_semantics >= 0.60`.
   - **Phân nhánh `ABSORB` vs Độc lập:**
     - Nếu bbox chạm dòng của **đúng 1 hàng xóm `text`** (chưa bị sửa trong trang, MinerU cũng đoán `text`, không có `fallback`, không lẫn orphan khác): gọi `absorb_region` kiểm tra cùng cột (`overlap >= 0.85`, lệch lề trái `<= h` hoặc có `reading_order`), liên thông, tạo **envelope(neighbor cũ + dòng mục tiêu)** (`stage='mineru_absorb'`, `score=None`), kiểm tra không quét thêm dòng ngoại lai và đạt semantic `>= 0.60`.
     - Nếu là candidate độc lập: yêu cầu `non_target_ink_ratio <= 0.10` và không trùng `IoU >= 0.50` với vùng đã chốt.

3. **Bước 3 — Tìm Partition tối ưu (`best_partition`):**
   - Giữ tối đa `24` candidate tốt nhất; chạy beam search (`beam = 32`) chọn tập hợp các candidate không trùng dòng, không giao nhau `IoU > 0.30`, và tối đa 1 candidate nhánh `ABSORB`.
   - Điều kiện khả thi: nhánh `REPLACE` phải phủ **100%** dòng mục tiêu + toàn bộ dòng của `keep`; nhánh `orphan` phải phủ **$\ge 80\%$ số dòng** mục tiêu.

4. **Bước 4 — Đánh giá `Q` & Commit Atomic:**
   - Tính điểm chất lượng trên tập dòng đánh giá:
     $$Q = 0.45 \times \text{Coverage}_{\text{area}} - 0.30 \times \text{SplitPenalty}_{\text{area}} + 0.25 \times \text{Semantic}$$
     *(trong đó `SplitPenalty` phạt các dòng có `0.20 < coverage < 0.70`)*.
   - Chấp nhận (`REPLACE` / `ADD` / `ABSORB`) khi $Q_{\text{new}} > Q_{\text{keep}} + 0.10$ **và** vượt qua kiểm tra atomic rollback (không trùng dòng, không mất dòng của `base`, mỗi dòng được gán đều đạt `coverage >= 0.80`, không `IoU >= 0.50` với vùng khác).
   - Nếu không đạt → giữ nguyên baseline (`KEEP` / `REVIEW`) và ghi log vào `review_evidence`.

5. **Kiểm toán dòng cuối trang:** Đảm bảo 100% dòng OCR của trang hoặc thuộc đúng 1 detection trong `final_detections`, hoặc nằm trong `review_evidence` (không bỏ sót, không trùng chủ).

---

## 5. Semantic Gate (`semantic_gate.py`, `semantic.py`, `semantic_features.py`)

* **Chế độ Heuristic (`S_lex` — mặc định):** Chấm điểm dựa trên hình học + văn bản (`rec_score >= 0.75`):
  - `caption`: tiền tố `Hình/Bảng/Figure/Table/...`, vị trí gần vùng `VISUAL`.
  - `formula`: ký hiệu toán học/biến/toán tử.
  - `table`: nhiều dòng tách cột ngang.
  - `doc_title` / `paragraph_title` / `title`: độ dài ngắn, tỷ lệ chữ hoa, cỡ chữ tương đối, dấu câu kết thúc.
  - `header` / `footer` / `page_number` / `footnote`: vị trí biên trên/dưới trang.
* **Chế độ Learned Head (khi bật `enable_semantic_arbitration` hoặc `enable_semantic_quality`):**
  - Trích xuất vector **270 chiều**: `256D` embedding từ `potion-base-8M` + `14` đặc trưng hình học/văn bản (`region_features`).
  - Dùng classifier đã hiệu chuẩn xác suất; nếu mô hình `abstain` ở nhánh recovery/arbitration thì chặn commit thay vì đoán bừa.

---

## 6. Ghi chú mở rộng cho các bước tiếp theo
* **Vùng `VISUAL` lớn từ YOLO bị bỏ qua:** Hiện tại ở `prepare_layout`, các box YOLO lớn hơn ngưỡng `yolo_max_area=0.02` / `yolo_max_height=0.08` đều bị loại sớm (`outside_small_box_role`), và `runner.py` bỏ qua target có `line_ids` rỗng. Hướng thử nghiệm tiếp theo (đã ghi chú trong `cascaded_layout_v2_1.md`) là cho phép gửi các box YOLO `VISUAL` lớn (`score >= 0.45`) không trùng PP sang MinerU kiểm chứng chéo bằng đồng thuận hình học `IoU >= 0.50`.
