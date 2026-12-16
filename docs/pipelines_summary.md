# Tổng hợp tất cả Pipeline / Phương pháp xuất hiện trong Báo cáo (Chương 5 & Chương 6)

Tài liệu này thống kê toàn bộ các mô hình, biến thể và pipeline được trình bày trong báo cáo tiếng Việt (`latex_hcmut-research-diary_1.2.0/tex/dacn_vi/`) để tiện đối chiếu và kiểm tra tính nhất quán.

---

## 1. Các mô hình đối chứng có sẵn (Baselines)

Đánh giá trên DocLayNet TEST (4.999 trang cho detector; 50–200 trang đầu cho VLM do chi phí suy luận):

| Tên trong báo cáo | Kiến trúc / Trọng số | Đầu vào | Strict F1 (IoU 0,5) | mAP (Max-Setting 4.999 trang) | Tốc độ (s/trang) | Ghi chú |
|---|---|---|---:|---:|---:|---|
| **Docling (Heron / Heron-101)** | RT-DETRv2 (`docling-layout-heron` / `heron-101`) | Ảnh | 0,858 (Heron) / 73,70% (Heron-101 Max) | 60,6% (Heron) / 68,18% (Heron-101) | 0,16 | Hậu xử lý gộp `Title` $\to$ `Section-header` (Strict F1 `Title` = 0) |
| **PaddleOCR-VL** | PP-DocLayoutV2 (tầng bố cục) | Ảnh | 0,638 (Loose 0,837) | -- | 0,06 | Thiếu lớp `List-item`, tách `Text` khác quy ước |
| **M2Doc** | Cascade Mask R-CNN R50 + mBERT | Ảnh + `pdf_cells` | 0,871 | 80,40% (AP95: 26,35%) | 0,28 | Chạy qua lớp thay thế PyTorch `mmcv_shim.py` |
| **DINO+M2Doc** | DINO-4scale R50 + mBERT | Ảnh + `pdf_cells` | 0,898 | 83,35% (AP95: 33,63%) | 0,51 | Baseline đa phương thức chính cho chuỗi Method 15–31 |
| **dots.ocr** | VLM $\approx 1{,}7\text{B}$ | Ảnh | 0,857 (150 trang) | (43,3%)$^*$ | 14,6 | Không có confidence theo hộp; `max_new_tokens=2048` |
| **dots.mocr** | VLM $\approx 3\text{B}$ | Ảnh | 0,863 (200 trang) | --$^*$ | 11,1 | Dùng PyTorch SDPA thay FlashAttention trên Windows |
| **Chandra (4-bit)** | `chandra-ocr-2` (4-bit) | Ảnh | 0,608 (50 trang) | --$^*$ | 108,6 | Sinh HTML toàn trang; `max_new_tokens=4096` |

---

## 2. Các thử nghiệm hai giai đoạn & ngữ cảnh sách đời đầu (Method 1–12, `heron_ft`)

| Tên / Mã | Mô tả ngắn | Phạm vi đánh giá | Strict F1 | mAP (Max-Setting) | Ghi chú |
|---|---|---|---:|---:|---|
| **Method 1** | Two-Stage: YOLOv8n định vị + bộ phân loại BERT/Transformer 11 lớp | 4.999 trang test | 0,659 (Max: 69,40%) | 28,67% | Giai đoạn định vị F1 0,836; phân loại yếu ở lớp hiếm (Macro F1 0,418) |
| **Method 4** | Chú ý chéo ngữ cảnh vào truy vấn | Tập nhỏ | 0,054 (nền: 0,294) | -- | Thử nghiệm sớm thất bại |
| **Method 5** | Heron (17$\to$11 lớp) + encoder 64 trang | 4.999 trang test | 0,841 (nền: 0,620) | 65,1% (nội bộ) | 8,3 trang/s |
| **Method 7** | Heron (tiền xử lý đúng) + Sidecar từ dự đoán | 4.999 trang test | -- | 71,8% (nền: 68,6%) | Sửa preprocessor tăng +11,2 điểm mAP |
| **Method 8** | Sidecar RT-DETRv2 (Heron + BookMap 22 kênh) | 4.999 trang test | 0,856 (Max: 79,39%) | 79,35% (AP95: 39,66%) | 40,0 trang/s (AMP); nhiều hộp trùng nếu không lọc |
| **Method 9** | Sidecar YOLO26 (+ BookMap 22 kênh LOO) | 4.999 trang test | 0,871 (Max: 87,40%) | 71,94% (thống nhất: 75,9%) | 50,8 trang/s (AMP); nhanh nhất nhóm Sidecar |
| **Method 10** | Heron + BookFeat (LOO Frozen-Backbone) | 4.999 trang test | Max: 77,78% | 78,27% (cổng=0: 78,02%) | Thí nghiệm cổng=0 cho thấy ngữ cảnh đóng góp +0,24 điểm mAP |
| **Method 11** | Heron + Residual-Concat Book Context | 4.999 trang test | Max: 83,11% | 78,73% (AP95: 40,06%) | 23,9 trang/s; tốt nhất nhánh Heron ngữ cảnh |
| **Method 12** | YOLO26-DocLayNet (Stage-01 / Stage-02) | 4.999 trang test | S01: 0,863 / S02: 86,85% | S01: 60,7% / S02: 63,41% | 22 trang/s (S01) |
| **`heron_ft`** | RT-DETRv2 (Heron) tinh chỉnh không ngữ cảnh (~6,1k trang, 3 epoch) | 4.999 trang test | -- | 77,46% | Đã vá lỗi mặt nạ khử nhiễu (DN mask) trong Transformers 4.49 |

---

## 3. Chuỗi cải tiến đơn trang trên nền `DINO+M2Doc` (Method 15–25)

Đánh giá đồng bộ trên toàn bộ **4.999 trang DocLayNet TEST** trong bảng Max-Setting 25 mô hình (`benchmarks/overall_max_eval/`):

| Method | Tên kiến trúc | Cơ chế chính | mAP | AP95 | Strict F1 | Ghi chú cấu hình suy luận |
|---|---|---|---:|---:|---:|---|
| **Method 15** | `Relation-DINO` | 8 đặc trưng hình học cặp giữa 900 hộp tham chiếu vào Decoder Self-Attention | 84,94% | 44,47% | 89,91% | Đầu ra trực tiếp |
| **Method 16** | `Align-DINO` | IoU-Aware VFL + ghép một–nhiều ($k=4$) + phạt gộp/tách | 84,35% | 43,03% | 88,81% | **Bắt buộc NMS IoU 0,5** (không NMS: 81,99% mAP); Merge thấp nhất nhóm (3,21%) |
| **Method 17** | `TypoOCR-DINO` | Lưới 8 kênh từ `pdf_cells` + 64 cụm truy vấn + `cell-snap` | **91,41%** | **84,19%** | 89,91% | Bật `cell-snap` khi đánh giá |
| **Method 18** | `HiRes5S-DINO` | Thêm mức đặc trưng $P_2$ (stride 4) vào Decoder (`resnet50_p2dec`) | 85,01% | 45,04% | **89,97%** | Strict F1 cao nhất toàn bảng Max-Setting |
| **Method 19** | `StructRel-DINO` | Đầu phụ đa nhiệm học quan hệ *Caption-Of*, *Section-Parent*, *Reading-Next* | 84,78% | 43,33% | 89,91% | 0 ms overhead khi suy luận |
| **Method 20** | `DFINE-DINO` | $P_2$-Decoder + phân phối cạnh FDR + tự chưng cất GO-LSD | **85,13%** | 44,13% | 89,89% | Cao nhất nhóm thuần mạng (không `cell-snap`); Macro F1 **88,34%** |
| **Method 21** | `DEIM-Align-DINO` | Matchability-Aware Loss (MAL) + Document Dense-O2O + phạt gộp/tách | 84,60% | 43,74% | 89,45% | Chạy không cần NMS; Merge 3,53% |
| **Method 22** | `Synergy-DINO` | Hợp nhất chọn lọc Method 16–19 ($P_2$ + lưới chữ + StructRel + phạt gộp/tách) | **91,41%** | 84,14% | 89,79% | Bật `cell-snap`; ClsAcc cao nhất (96,63%) |
| **Method 23** | `DEIM-DFINE-DocLayout` | Thuần thị giác RGB ($640\times 640$, không cần `pdf_cells`/mBERT) + MAL + thứ tự đọc | 65,76% | 23,44% | 69,56% | Tốc độ **47,5 trang/s** (0,021 s/trang) |
| **Method 24** | `CellGraph-DINO` | Mạng chú ý đồ thị cạnh (`CellGraphRefiner`, ~0,6M) trên đồ thị $k$-NN các `pdf_cells` | 62,30% | 50,25% | 73,97% | AP95 cao nhất trong nhóm không dùng `cell-snap` |
| **Method 25** | `Axial-RoDLA-DINO` | Chú ý dải ngang/dọc khởi tạo 0 + tăng cường nhiễu tài liệu RoDLA | 84,84% | 44,08% | 89,88% | Đầu ra trực tiếp |

---

## 4. Chuỗi khai thác ngữ cảnh tài liệu trên nền `DINO+M2Doc` (Method 26–31, Leave-One-Out)

Huấn luyện 700 trang phân tầng (chọn cấu hình trên 300 trang validation), đánh giá trên **4.999 trang DocLayNet TEST**:

| Method | Tên kiến trúc | Cơ chế ngữ cảnh (LOO, Zero-Init) | mAP | AP95 | $\text{AP}_{\text{S}}$ | Strict F1 | s/trang |
|---|---|---|---:|---:|---:|---:|---:|
| **Method 26** | `BookMap-DINO` | Bản đồ mật độ 22 kênh LOO vào 4 tầng neck $P_3$–$P_6$ | 85,52% | 46,75% | 67,51% | 89,71% | 0,427 |
| **Method 27** | `BookProto-DINO` | 11 nguyên mẫu phong cách theo lớp (`[11, 16]`, ~11 KB/tài liệu) + Cross-Attn | 85,19% | 45,36% | 67,68% | 89,76% | 0,430 |
| **Method 28** | `BookFeat-DINO` | Ghép phần dư đặc trưng $P_4/P_5$ memmap từ trang tham chiếu + Context Dropout | -- | -- | -- | -- | -- |
| **Method 29** | `AnchorQuery-DINO` | Tiêm mềm tối đa 48 hộp neo từ 3–5 trang neo + Late Cross-Attn | 85,28% | 45,86% | 67,66% | 89,71% | 0,429 |
| **Method 30** | `BookTypo-DINO` | Lưới chữ 12 kênh chuẩn hóa theo tài liệu + chẵn/lẻ trang + `cell-snap` | **91,45%** | **84,31%** | **79,72%** | 89,73% | 0,427 |
| **Method 31** | `BookConsist-DINO` | D-FINE (FDR + GO-LSD) + chú ý cửa sổ $t\pm 1, t\pm 2$ + loss nhất quán | 85,43% | 46,00% | 67,74% | 89,80% | 0,440 |

*Ghi chú:* **Method 28 (`BookFeat-DINO`)** đã hoàn tất huấn luyện 700 trang và đạt **87,56% mAP**, **52,30% AP95** và **91,10% Strict F1** trên tập xác thực 300 trang, hiện chưa chạy đánh giá trên tập test.

---

## 5. Nhánh kiến trúc đa tầng độc lập (`DualSkip-Layout` $\to$ `Cascaded-Layout` $\to$ `GraphCascade-DINO`)

Nhánh phát triển độc lập với `DINO+M2Doc` (trình bày tại mục 5.4 và mục 6.9):

| Giai đoạn / Tên | Kiến trúc & Cơ chế | Tập đánh giá | Kết quả chính | Hạn chế / Nút thắt |
|---|---|---|---|---|
| **Giai đoạn 1: `DualSkip-Layout`** | Zero-training: `PP-DocLayoutV3` (bố cục thô) + `PP-OCRv5` (dòng chữ) + `GLM-OCR 0.9B` (đọc vùng nghi vấn/sót) + hoàn tác | 20 trang mẫu | Trung bình **52,31 s/trang** (trung vị 37,01 s/trang; 10,5 lượt GLM/trang) | Gọi VLM cục bộ quá chậm; quy tắc thủ công; `PP-DocLayoutV3` thiếu `List-item` |
| **Giai đoạn 2: `Cascaded-Layout`** | 3 pha tuần tự: `PP-DocLayout` + `PP-OCRv5` $\to$ `DocLayout-YOLO` (bắt vùng nhỏ, recovery) $\to$ bộ phân loại ngữ nghĩa (`potion-base-8M` + 14 đặc trưng) + `MinerU2.5-1.2B` crop | 20 trang valid (226 hộp GT) | Strict F1@0,5: `paddle` 56,06% $\to$ `ensemble` 59,12% $\to$ `recovery` **59,36%** $\to$ `final` 59,23% (Loose 75,17%); Semantic Head: **87,13%** acc | Lệch hệ nhãn 10/25 lớp; cắt crop gửi `MinerU2.5` mất ngữ cảnh; chạy 3 tiến trình rời rạc + OCR toàn trang chậm |
| **Giai đoạn 3: `GraphCascade-DINO`** | 1 tiến trình (<2 GB VRAM), khóa 11 lớp: Tầng 1 (`DocLayout-YOLO` 11 lớp + `DEIM-D-FINE-L` + `Class-Aware WBF`) + Hybrid Text/Lazy OCR (`potion-base-8M` + kiểu chữ) + Tầng 2 (Graph Reranker LAVT + LFT + CDN + giải mã 6 hành động) | 600 ảnh test phân tầng (`tau_keep_coco=0,05`) | Bản đa miền: **89,34% Strict F1**, **85,35% Macro F1**, **47,67% Perfect Page**, **79,47% AP75**, **0,189 s/trang** ($\approx 5{,}3$ FPS); khắc phục `Formula` $0\% \to 80{,}05\%$ AP | AP95 tụt còn 17,72% (mAP 69,55%); Merge 4,93–5,24% cao hơn WBF (1,33%); cần mở rộng đánh giá lên đủ 4.999 trang |

---

## 6. Ghi chú kiểm tra nhanh
- Các số hiệu **Method 2, 3, 6, 13, 14** không được đánh số thành mục riêng trong báo cáo (nguyên mẫu xử lý dòng và đọc của `method2/` chính là tiền thân của nhánh `DualSkip-Layout` $\to$ `Cascaded-Layout`).
- Khi đối chiếu số liệu, cần lưu ý 3 quy mô tập test khác nhau trong báo cáo: **4.999 trang** (`overall_max_eval`, ngưỡng 0,001), **600 ảnh phân tầng** (`GraphCascade-DINO`, ngưỡng 0,05), và **20–200 trang** (VLM, `DualSkip-Layout`, `Cascaded-Layout`).
