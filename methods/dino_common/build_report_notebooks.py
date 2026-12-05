"""Build report-only Jupyter notebooks for Methods 15-19.

Each notebook is placed at `methods/<method>/notebooks/<method>_report.ipynb`
and analyzes the full DocLayNet TEST (4,999 pages) evaluation results produced
by `methods/dino_common/full_train.py` + `scripts/evaluate_predictions.py`
(`src/common/metrics.py`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]


def md_cell(text: str) -> dict[str, Any]:
    lines = text.strip("\n").splitlines()
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in lines[:-1]] + ([lines[-1]] if lines else []),
    }


def code_cell(code: str) -> dict[str, Any]:
    lines = code.strip("\n").splitlines()
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in lines[:-1]] + ([lines[-1]] if lines else []),
    }


METHOD_SPECS: dict[str, dict[str, str]] = {
    "method15": {
        "title": "Method 15 — Relation-DINO (2D Geometric Relation Self-Attention)",
        "overview": """- **Nền tảng**: Phát triển trực tiếp từ `DINO_w_M2Doc` (`dino_m2doc_r50.pth`), thuần đơn trang (**không dùng Book-Context**).
- **Cải tiến cốt lõi**: Chèn **Progressive 2D Geometric Relation Bias** vào từng tầng Self-Attention của DINO Decoder (`GeometricRelationBias2D`).
- **Suy luận**: Suy luận thô, không hậu xử lý.
- **Trọng số**: `method15_relation_dino_best.pth` (~950 MB, checkpoint `ep1_q1`).""",
        "design": """### Ý tưởng thiết kế cụ thể — Method 15 (`Relation-DINO`)
1. **Điểm nghẽn của `DINO+M2Doc` gốc**: Trong Self-Attention của DINO Decoder, 900 object queries chỉ tương tác dựa trên vector nội dung (`content`) và mã hóa vị trí tuyệt đối (`sine positional encoding`), **không có thông tin hình học tương đối trực tiếp giữa các cặp box $(b_i, b_j)$** (như khoảng cách có dấu, tỷ lệ diện tích, độ chồng lấp `IoU`, hay quan hệ bao hàm `Contain`). Hệ quả là mô hình dễ nhầm các cặp lớp phụ thuộc vị trí tương đối (`Caption ↔ Picture/Table`, `Title ↔ Section-header`) và khó căn biên siêu khít ở ngưỡng `IoU ≥ 0.95`.
2. **Ý tưởng cốt lõi (cảm hứng từ *Relation-DETR*, ECCV 2024)**:
   - Tại **mỗi tầng decoder** $l \\in \\{1..6\\}$, trích xuất trực tiếp `reference_points` $b^{(l)} \\in [0, 1]^{B \\times N \\times 4}$ và tính tensor đặc trưng hình học cặp 8 chiều `[B, N, N, 8]`:
     - Độ lệch có dấu chuẩn hóa: $\\Delta x / w_i, \\Delta y / h_i$ (clamp `[-5, 5]/5`) — giúp phân biệt khối ở *trên/dưới/trái/phải*.
     - Khoảng cách log-scale: $\\log(|\\Delta x|/w_i + 1), \\log(|\\Delta y|/h_i + 1)$.
     - Tỷ lệ kích thước log-scale: $\\log(w_j/w_i), \\log(h_j/h_i)$ — giúp phân biệt `Caption`/`Footnote` nhỏ cạnh `Table`/`Picture` lớn.
     - Quan hệ chồng lấp & bao hàm: $\\text{IoU}(b_i, b_j)$ và $\\text{Contain}(b_i, b_j) = \\text{Inter}(b_i, b_j) / \\text{Area}(b_i)$.
   - Chiếu qua MLP 2 tầng `Linear(8 → 64) → LayerNorm → ReLU → Linear(64 → 8 heads)` nhân với cổng học được `rel_gate`, tạo ma trận bias `[B·H, N, N]` cộng trực tiếp vào attention logits (kết hợp cùng CDN `self_attn_mask`).
3. **Cơ chế ổn định Warm-Start & Tiết kiệm VRAM**:
   - **Zero-Init tầng cuối của MLP**: Tại bước huấn luyện 0, `Bias_2D ≡ 0`, đảm bảo đầu ra khớp **100%** với `dino_m2doc_r50.pth` pretrained và không gây sốc gradient.
   - **Gradient Checkpointing**: Vì ma trận cặp có kích thước $N \\times N$ (~1.2M cặp khi kèm CDN queries), MLP được bọc `torch.utils.checkpoint` khi train để tiết kiệm ~2.5 GB VRAM trên GPU 8 GB.""",
        "insights": """### Nhận xét chuyên sâu — Method 15 (Relation-DINO)
1. **Cải thiện mạnh độ chính xác vị trí ở ngưỡng cao (`AP95`)**: `mAP@[.5:.95]` đạt **84.94%** (+1.59 pp so với `DINO+M2Doc` 83.35%), trong đó riêng **AP95 tăng vọt +10.84 pp** (từ 33.63% lên **44.47%**). Độ lệch biên trung vị giảm xuống chỉ **0.56 px** (92.0% cặp box lệch ≤ 1 px).
2. **Các lớp phụ thuộc ngữ cảnh hình học tăng mạnh nhất**: `Title` (+4.36 AP), `Page-header` (+3.81 AP), `Section-header` (+3.14 AP), `Caption` (+2.39 AP), `List-item` (+2.24 AP) — đúng như kỳ vọng của 2D Geometric Relation Self-Attention.
3. **Điểm hạn chế cần lưu ý**:
   - `Page-footer` giảm nhẹ AP (-2.04 pp, còn 73.96%) do dung sai cạnh của `Page-footer` cực nhỏ (chỉ 0.26 px ở IoU ≥ 0.95).
   - `Merge GT rate` (4.11% ở IoU 0.50; 4.97% ở IoU 0.95) chưa giảm so với baseline (4.05%) khi chỉ tinh chỉnh 1 lượt trên 1,400 trang với backbone đóng băng.
   - Tốc độ suy luận ~0.514 s/trang (~1.95 FPS), chậm hơn nhẹ (~15–20%) so với Method 16/17/18 do chi phí tính ma trận quan hệ $900 \\times 900$ ở mỗi tầng decoder.""",
    },
    "method16": {
        "title": "Method 16 — Align-DINO (IoU-Aware VFL + Hybrid One-to-Many + Merge/Split Suppression)",
        "overview": """- **Nền tảng**: Phát triển trực tiếp từ `DINO_w_M2Doc` (`dino_m2doc_r50.pth`), thuần đơn trang (**0 ms overhead kiến trúc khi inference**).
- **Cải tiến cốt lõi**: Nâng cấp toàn bộ mục tiêu huấn luyện (`loss_align_vfl`, `loss_hybrid_o2m`, `loss_merge_split_suppress`) mà không thêm tham số kiến trúc.
- **Suy luận**: **Bắt buộc NMS class-wise IoU 0.5** (chọn trên tập `valid`).
- **Trọng số**: `method16_align_dino_best.pth` (~950 MB, checkpoint `ep1_q1`).""",
        "design": """### Ý tưởng thiết kế cụ thể — Method 16 (`Align-DINO`)
1. **Điểm nghẽn của `DINO+M2Doc` gốc**:
   - **Lệch pha giữa điểm phân loại và độ khít box**: Focal Loss dùng nhãn cứng `1.0` nên nhiều box có điểm tin cậy cao nhưng biên lại lệch, làm giảm `AP75`/`AP95`.
   - **Thiếu tín hiệu gradient cho lớp nhỏ/hiếm**: Cơ chế ghép 1-1 (Hungarian Matching) chỉ giám sát đúng 1 query/GT, khiến các lớp ít mẫu (`Footnote`, `Caption`, `Title`) học chậm.
   - **Lỗi gộp khối (`Merge GT rate = 4.05%`)**: DINO không có cơ chế phạt rõ ràng khi 1 query bao trùm 2 đoạn văn liền kề hoặc cắt đôi 1 đoạn.
2. **Ý tưởng cốt lõi (0 ms overhead kiến trúc — chỉ can thiệp hàm mất mát lúc huấn luyện)**:
   - **Mục tiêu 1 — IoU-Aware Varifocal Loss (`loss_align_vfl`, trọng số 0.50)**: Gán nhãn mục tiêu của query khớp tốt nhất bằng **IoU thực tế** thay vì `1.0`, dùng trọng số bất đối xứng Varifocal ($w_+ = \\text{IoU}$, $w_- = \\alpha p^\\gamma$ với $\\alpha=0.75, \\gamma=2.0$) để đồng bộ `cls_score` với độ khít biên.
   - **Mục tiêu 2 — Hybrid One-to-Many Matching (`k = 4`)**: Giám sát đồng thời top-4 queries có `IoU > 0.25` cho mỗi GT (`loss_hybrid_o2m_cls × 0.35 + loss_hybrid_o2m_bbox L1 × 1.0`), tăng gấp 4 lần mật độ gradient cho lớp nhỏ/hiếm.
   - **Mục tiêu 3 — Document Merge/Split Trap Suppression (`loss_merge_split_suppress`)**: Tự động tổng hợp trên từng trang các **bẫy gộp** (hợp của 2 GT kề nhau theo trục Y) và **bẫy tách** (nửa trên của một GT) làm mẫu âm khó để ép decoder từ chối sinh box gộp/tách.
3. **Đánh đổi thiết kế & Hậu xử lý bắt buộc**:
   - Huấn luyện One-to-Many khiến nhiều query cùng tự tin vào một đối tượng → tạo box trùng lặp nếu suy luận thô. Do đó, thiết kế đi kèm bước **Class-Wise NMS (IoU = 0.50)** được chọn minh bạch trên tập `valid` (tốn <1 ms/trang).""",
        "insights": """### Nhận xét chuyên sâu — Method 16 (Align-DINO)
1. **Đạt tỷ lệ lỗi gộp (Merge), tách (Split) và bỏ sót (Missed) THẤP NHẤT trong toàn bộ 6 mô hình**:
   - `Merge GT rate` giảm còn **3.21%** (-0.83 pp so với baseline 4.05%) — chứng minh hiệu quả trực tiếp của `loss_merge_split_suppress`.
   - `Split GT rate` giảm còn **0.27%** và `Missed rate` giảm một nửa xuống **0.45%** (so với 0.91% ở baseline).
   - `Strict Micro Recall` đạt **93.38%** (cao nhất trong 6 mô hình) và `AP_small` đạt **67.78%** (+2.62 pp, cao nhất trong nhóm không dùng cell-snap).
2. **Đánh đổi (Trade-off) rõ rệt về Precision & Perfect-Page Rate**:
   - Do huấn luyện One-to-Many ($k=4$), mô hình vẫn tạo nhiều box dự đoán hơn (73,373 pred vs 66,531 GT, tỷ lệ `Pred/GT = 1.103`), kéo `Strict Micro Precision` xuống **84.67%** và `Strict F1` xuống **88.81%** (-1.01 pp), `Perfect-page rate` còn **37.63%**.
   - **Vai trò sống còn của hậu xử lý NMS**: không có NMS, `Strict F1` chỉ đạt 69.65% và `Perfect-page` chỉ 3.02%. Bật NMS class-wise IoU 0.5 đẩy `Strict F1` tăng **+19.17 pp** và `mAP` tăng **+2.36 pp** (lên **84.35%**).
3. **Tốc độ nhanh**: ~0.427 s/trang (median 0.400 s, ~2.34 FPS) do không thêm module nặng vào kiến trúc.""",
    },
    "method17": {
        "title": "Method 17 — TypoOCR-DINO (Typography Grid + OCR-Guided Queries + Cell-Snapped Boundary)",
        "overview": """- **Nền tảng**: Phát triển trực tiếp từ `DINO_w_M2Doc` (`dino_m2doc_r50.pth`), thuần đơn trang, khai thác sâu metadata `pdf_cells` của DocLayNet.
- **Cải tiến cốt lõi**: Kết hợp **8-ch Typography Grid Sidecar**, **OCR-Cluster Guided Query Injection**, và **Cell-Snapped Boundary Alignment**.
- **Suy luận**: Bật **cell-snap** theo ô text PDF (được chọn trên tập `valid` 300 trang).
- **Trọng số**: `method17_typoocr_dino_best.pth` (~950 MB, checkpoint `ep1_q1`).""",
        "design": """### Ý tưởng thiết kế cụ thể — Method 17 (`TypoOCR-DINO`)
1. **Điểm nghẽn của `DINO+M2Doc` gốc**: `M2Doc` chỉ dùng `mBERT` để mã hóa *nội dung từ ngữ* (chargrid) mà **bỏ phí hoàn toàn thông tin trình bày (typography)** vốn có sẵn trong `pdf_cells` (cỡ chữ tương đối, căn lề, khoảng cách dòng, tọa độ chính xác từng dòng chữ). Ngoài ra, ở ngưỡng `IoU ≥ 0.95`, chỉ cần lệch biên 0.5–1 px ở các lớp mảnh (`Page-footer`, `Page-header`, `Footnote`) đã làm rơi khỏi ngưỡng IoU 0.95.
2. **Ý tưởng cốt lõi — Khai thác `pdf_cells` đồng bộ ở cả 3 tầng kiến trúc**:
   - **Tầng 1 — Feature Neck (`TypographyGridSidecarCNN`)**: Dựng lưới 8 kênh không gian mã hóa hình thái chữ (cỡ chữ tương đối so với median trang, mật độ ký tự, tỷ lệ khung, vị trí dọc chuẩn hóa, lề trái, độ căn giữa, khoảng cách dòng, mask chữ), đi qua nhánh CNN nhẹ (`Stem 8→64→256` + 4 `Level Convs` dùng `GroupNorm+SiLU`) và hòa trộn vào 4 tầng Neck bằng cổng **Zero-Gate** (`feat_l + typo_gate[l] · delta_l`, khởi tạo `0` để bảo toàn step-0).
   - **Tầng 2 — Decoder Queries (`OCR-Cluster Guided Query Injection`)**: Gom cụm các dòng `pdf_cells` nội trang thành tối đa `K = 64` đề xuất vùng chữ và thay thế 64 encoder proposals có điểm tin cậy thấp nhất trong `pre_decoder` (kèm embedding học được `ocr_query_embed`), đảm bảo các khối chữ nhỏ (`Footnote`, `Title`, `Page-header/footer`) luôn có query khởi tạo chuẩn xác.
   - **Tầng 3 — Boundary Alignment (`Cell-Snap Loss` + `--cell-snap`)**: Khi huấn luyện, phạt `Smooth-L1 (β=0.02)` kéo box dự đoán của các lớp chứa chữ về đúng bao lồi các `pdf_cells` nằm bên trong (`IoA ≥ 0.55`). Khi suy luận, áp dụng bước hậu xử lý `--cell-snap` để kéo khít biên box theo bao lồi ô text PDF.
3. **Phạm vi áp dụng**: Thiết kế tối ưu cho **tài liệu PDF kỹ thuật số** có lớp text chuẩn xác (như DocLayNet); không dùng Book-Context.""",
        "insights": """### Nhận xét chuyên sâu — Method 17 (TypoOCR-DINO)
1. **Dẫn đầu tuyệt đối về độ chính xác hình học (`mAP` & `AP95`)**:
   - `mAP@[.5:.95]` đạt **91.41%** (+8.06 pp so với baseline 83.35%), `AP95` nhảy vọt **+50.55 pp** (từ 33.63% lên **84.19%**), `AP_small` đạt **77.48%** (+12.32 pp).
   - Ở thang đo tham chiếu IoU ≥ 0.95: độ lệch biên trung vị chạm **0.00 px** (tương đương `<0.5 px` jitter!), với **96.4%** cặp box lệch ≤ 1 px và **88.9%** cặp box vượt ngưỡng IoU ≥ 0.95 (so với 72.9% ở M15 và 59.5% ở baseline).
2. **Phân tích trung thực nguồn gốc mức tăng (Ablation trên Valid)**:
   - Không có `cell-snap` (`ep1_q1` trên valid 300 trang): `mAP = 87.32%`, `AP95 = 48.51%` — đã cao hơn nhẹ so với M15 (87.09%) và M18 (87.22%).
   - Khi bật `cell-snap` (`best+cellsnap` trên valid): `mAP` tăng vọt từ 87.32% → **92.24%** (+4.92 pp) và `AP95` từ 48.51% → **86.49%** (+37.98 pp).
   - Các lớp chứa chữ được hưởng lợi cực mạnh: `Page-footer` (+20.46 AP → 96.47%), `Page-header` (+14.40 AP → 95.44%), `Footnote` (+13.68 AP → 89.83%), `Section-header` (+11.49 AP → 94.21%), trong khi `Picture` (-0.22 AP) và `Table` (-0.10 AP) gần như giữ nguyên.
3. **Lưu ý ứng dụng thực tế**: `cell-snap` phát huy tối đa sức mạnh trên tài liệu **PDF kỹ thuật số có lớp text/cell chuẩn xác** (như DocLayNet); với ảnh scan hoặc OCR nhiễu, hiệu quả sẽ phụ thuộc trực tiếp vào chất lượng trích xuất ô chữ. Ở ngưỡng IoU 0.50, `Strict F1` (89.91%) tương đương M15/M18/M19.""",
    },
    "method18": {
        "title": "Method 18 — HiRes5S-DINO (5-Scale P2 Stride-4 Decoder Cross-Attention)",
        "overview": """- **Nền tảng**: Phát triển trực tiếp từ `DINO_w_M2Doc` (`dino_m2doc_r50.pth`), thuần đơn trang — mở khóa đặc trưng phân giải cao `P2` (stride 4).
- **Cải tiến cốt lõi**: Biến thể **`resnet50_p2dec`** đưa bản đồ `P2` (stride 4) trực tiếp vào Cross-Attention của Decoder + thuật toán phẫu thuật trọng số 4→5 tầng.
- **Suy luận**: Suy luận thô với `backbone_mode=resnet50_p2dec`, không dùng hậu xử lý NMS hay cell-snap.
- **Trọng số**: `method18_hires5s_p2dec_dino_best.pth` (~950 MB, checkpoint `ep1_q1`).""",
        "design": """### Ý tưởng thiết kế cụ thể — Method 18 (`HiRes5S-DINO`, biến thể `resnet50_p2dec`)
1. **Điểm nghẽn của `DINO+M2Doc` gốc**: Backbone ResNet-50 chỉ xuất 3 tầng `C3–C5` (stride `8, 16, 32`) và Neck sinh 4 tầng `P3–P6` (stride `8, 16, 32, 64`). Ở stride nhỏ nhất là `8 px`, các dòng chữ mảnh (`Page-header`, `Page-footer`, `Footnote`, `Caption`, `Formula`) chỉ cao 1–2 ô đặc trưng nên biên hộp bị lượng tử hóa thô, khó đạt `IoU ≥ 0.95`.
2. **Ý tưởng cốt lõi — Kiến trúc bất đối xứng 4-Scale Encoder / 5-Scale Decoder (`resnet50_p2dec`)**:
   - **Mở khóa `C2 → P2` (stride 4)**: Bổ sung stage `C2` (256-ch) của ResNet-50 vào `ChannelMapper(num_outs=5)` để sinh bản đồ phân giải gấp **4 lần diện tích** (`P2`, stride 4) bên cạnh `P3–P6`.
   - **Bỏ qua Encoder cho `P2` để vừa GPU 8 GB VRAM**: Đưa `P2` (kích thước $256 \\times 256 \\approx 65,536$ tokens) vào 6 tầng Self-Attention của Encoder sẽ gây tràn bộ nhớ (OOM) trên GPU 8 GB. Thay vào đó, Encoder chỉ chạy trên 4 tầng `P3–P6` pretrained, rồi **nối trực tiếp `P2_flat` vào đầu `memory` của Decoder** (`[P2_flat, Mem_P3..P6]`, cập nhật `spatial_shapes`, `level_start_index`, `valid_ratios`). Nhờ vậy, 900 Decoder Queries vẫn có thể lấy mẫu trực tiếp chi tiết biên sắc nét từ `P2` qua 5-Level Deformable Cross-Attention với chi phí VRAM rất thấp.
3. **Thuật toán Phẫu thuật Trọng số 4 → 5 tầng (`transfer_4scale_to_5scale_state_dict`)**:
   - Dịch toàn bộ trọng số pretrained `neck.convs.{0..2} → {1..3}` và `level_embed[0..3] → [1..4]`.
   - Mở rộng `sampling_offsets` & `attention_weights` của Decoder từ 4→5 tầng, sao chép khởi tạo từ tầng stride-8 và **dịch bias logit của tầng `P2` xuống `-4.0`** (`P2_ATTN_LOGIT_OFFSET = -4.0`, tương ứng trọng số softmax ban đầu $\\approx 2\\%$) — tránh việc zero-init thông thường vẫn chiếm tỷ trọng softmax lớn gây nhiễu pretrained weights.""",
        "insights": """### Nhận xét chuyên sâu — Method 18 (HiRes5S-DINO, `resnet50_p2dec`)
1. **Mô hình thuần thị giác + mBERT (KHÔNG hậu xử lý) mạnh toàn diện nhất**:
   - Đạt **mAP = 85.01%** (+1.67 pp) và **AP95 = 45.04%** (+11.41 pp) — **cao nhất trong cả 4 mô hình không dùng cell-snap** (M15, M16, M18, M19).
   - Dẫn đầu toàn bảng (kể cả so với M17!) về **Strict Micro F1 (89.97%)**, **Strict Micro Precision (87.85%)**, **Loose Micro F1 (92.12%)**, và **Perfect-Page Rate ở IoU ≥ 0.50 (43.09%)**.
2. **Hiệu quả của đặc trưng phân giải cao `P2` (stride 4) trong Decoder**:
   - Các lớp biên mảnh/nhỏ đều tăng AP ấn tượng so với baseline: `Title` (+4.36), `Page-header` (+4.29), `Section-header` (+3.21), `Caption` (+2.55), `List-item` (+2.42), `Footnote` (+1.28).
   - Ở IoU ≥ 0.95, tỷ lệ cặp box đạt độ khít (`Đạt`) đạt **73.6%** (cao nhất nhóm không cell-snap), với độ lệch biên trung vị **0.55 px**.
3. **Cân bằng tốt giữa chất lượng và tốc độ**: ~0.444 s/trang (median 0.418 s, ~2.25 FPS) — nhanh hơn M15/M19 khoảng 13–15% mà đạt điểm cao hơn hầu hết các tiêu chí. Lưu ý `methods/method18/run_inference.py` chưa hỗ trợ `resnet50_p2dec`, cần dùng `methods/dino_common/full_train.py --method method18 --eval-only`.""",
    },
    "method19": {
        "title": "Method 19 — StructRel-DINO (Multi-Task Layout Detection + Intra-Page Structural Relations)",
        "overview": """- **Nền tảng**: Phát triển trực tiếp từ `DINO_w_M2Doc` (`dino_m2doc_r50.pth`), thuần đơn trang (**0 ms overhead ở đầu phụ khi inference**).
- **Cải tiến cốt lõi**: Học đa nhiệm **Layout Detection + Intra-Page Structural Relation Head** (`rel_loss_weight=0.5`) kết hợp 2D Geometric Relation Bias (`with_geo_bias=True`).
- **Suy luận**: Chạy với `--with-geo-bias`, tắt đầu phụ lúc inference, không hậu xử lý.
- **Trọng số**: `method19_structrel_dino_best.pth` (~950 MB, checkpoint `ep1_q1`).""",
        "design": """### Ý tưởng thiết kế cụ thể — Method 19 (`StructRel-DINO`)
1. **Điểm nghẽn của `DINO+M2Doc` gốc**: Trong tài liệu, nhiều lớp có ngoại hình rất giống nhau (`Text` vs `List-item`, `Section-header` vs `Page-header`, `Caption` vs `Text`, `Title` vs `Section-header`) và chỉ phân biệt rạch ròi nhờ **vai trò cấu trúc logic** trên trang (ví dụ: `Caption` luôn gắn liền với `Picture/Table` gần nhất; `Section-header` đứng đầu đoạn `Text/List-item` cùng cột). Huấn luyện phát hiện độc lập từng box khiến không gian đặc trưng query thiếu ràng buộc cấu trúc toàn trang.
2. **Ý tưởng cốt lõi — Học đa nhiệm Cấu trúc Nội trang (Single-Page Multi-Task Learning)**:
   - **Tự động suy nhãn quan hệ từ GT đơn trang (0 chi phí gán nhãn thêm)**: Trên mỗi trang train, hàm `derive_intrapage_relation_targets` tự động xây ma trận quan hệ có hướng $[G, G]$ gồm 4 lớp:
     - `0: No-Relation` (weight `0.15` để cân bằng mất cân đối lớp)
     - `1: Caption-Of` (`Caption → Picture/Table` gần nhất, weight `2.50`)
     - `2: Section-Parent` (`Title/Section-header → Text/List-item` kế tiếp cùng cột, weight `2.00`)
     - `3: Reading-Next` (khối kế tiếp theo thứ tự đọc top-down cùng cột, weight `1.50`)
   - **Đầu phụ `IntraPageStructRelationHead` (`rel_loss_weight = 0.5`)**: Khớp từng GT với decoder query có IoU cao nhất (`[G, 256]`), chiếu thành `h_src` (128-d) và `h_dst` (128-d), ghép cùng 8 đặc trưng hình học cặp (`[G, G, 264]`) và phân loại qua MLP `264 → 128 → LN → SiLU → Dropout(0.1) → 4`.
   - **Kết hợp 2D Geometric Relation Bias (`with_geo_bias=True`)**: Giữ tầng Self-Attention hình học của Method 15 để truyền thông tin quan hệ giữa các queries trước khi vào cả 2 đầu.
3. **Lợi ích khi suy luận**: Đầu `IntraPageStructRelationHead` chỉ đóng vai trò **bộ điều chuẩn ngữ nghĩa (semantic regularizer)** lúc huấn luyện và được tắt hoàn toàn khi inference (**0 ms overhead** từ đầu phụ), giúp tăng `Cls-Accuracy` và `Strict Macro F1` lên cao nhất toàn bảng.""",
        "insights": """### Nhận xét chuyên sâu — Method 19 (StructRel-DINO)
1. **Dẫn đầu toàn bộ 6 mô hình về phân loại ngữ nghĩa (`Cls-Accuracy` & `Strict Macro F1`)**:
   - `Cls-Accuracy` đạt **96.62%** (IoU ≥ 0.50) và **97.31%** (IoU ≥ 0.95) — cao nhất trong tất cả các phương pháp.
   - `Strict Macro F1` đạt **88.30%** (+0.14 pp, cao nhất toàn bảng), nhờ cân bằng tốt trên các lớp khó/ít mẫu: dẫn đầu `Title` AP (86.35%, +4.61 pp), `Formula` F1 (94.11%), `Picture` F1 (81.93%), `Section-header` F1 (88.62%).
2. **Đánh giá so với Method 15 (chỉ có 2D Geo Bias)**:
   - Bổ sung `IntraPageStructRelationHead` giúp cải thiện **Strict Macro F1** (88.30% vs 88.17%) và **Cls-Accuracy** (96.62% vs 96.60%), chứng tỏ tín hiệu giám sát quan hệ cấu trúc nội trang giúp phân tách ngữ nghĩa các lớp tốt hơn.
   - Tuy nhiên, ở khía cạnh định vị siêu khít (`AP95 = 43.33%` vs M15 `44.47%`; `mAP = 84.78%` vs M15 `84.94%`), việc chia sẻ ngân sách gradient cho đầu phụ trong chỉ 1 epoch ngắn (1,400 trang) làm độ khít biên giảm nhẹ ~1.1 pp AP95.
3. **Chi phí suy luận**: ~0.506 s/trang (~1.98 FPS) — tương đương M15 do vẫn sử dụng `with_geo_bias=True`.""",
    },
    "method20": {
        "title": "Method 20 — DFINE-DINO (Fine-grained Distribution Refinement + GO-LSD + P2 Decoder)",
        "overview": """- **Nền tảng**: Phát triển từ **D-FINE** (*ICLR 2025*) kết hợp tầng **P2 Decoder Cross-Attention** của Method 18 trên nền `DINO_w_M2Doc`.
- **Cải tiến cốt lõi**: Hồi quy phân phối xác suất rời rạc trên 4 cạnh (`FDRDistributionHead`, `reg_max=16`, bins phi tuyến tập trung quanh 0) + chưng cất tự thân từ tầng decoder cuối về các tầng nông (`GO-LSD`, 0 ms inference overhead).
- **Suy luận**: **Suy luận thô (KHÔNG cần `cell-snap`, KHÔNG cần NMS)**.
- **Huấn luyện**: Cùng giao thức 1,400 trang phân tầng, backbone đóng băng, chọn checkpoint `ep1_q1` trên valid 300 trang (25.4 phút).""",
        "design": """### Ý tưởng thiết kế cụ thể — Method 20 (`DFINE-DINO`)
1. **Điểm nghẽn cần giải quyết**: Các mô hình không dùng `cell-snap` (M15, M18, M19) hồi quy tọa độ cứng `(cx, cy, w, h)` theo phân phối Dirac delta, không mô hình hóa được độ bất định biên ở các lớp chữ mảnh (`Page-footer`, `Footnote`, `Caption`, dung sai chỉ 0.26–0.42 px).
2. **Ý tưởng cốt lõi (từ *D-FINE*, ICLR 2025 + *P2 Decoder*, Method 18)**:
   - **`FDRDistributionHead` (Zero-Init, `reg_max=16`)**: Tại mỗi tầng decoder, dự đoán phân phối rời rạc 17 bins phi tuyến (bậc 2, mật độ dày quanh `0`) cho 4 cạnh `(dx1, dy1, dx2, dy2)`. Kỳ vọng độ lệch biên $\\Delta = \\sum P(n) W(n)$ tinh chỉnh box ở mức dưới pixel.
   - **Global Optimal Localization Self-Distillation (`loss_golsd`)**: Chưng cất KL-Divergence ($T=2.0$) từ phân phối sắc nét của tầng decoder cuối (teacher) ngược về các tầng nông hơn (student) với **0 ms overhead khi suy luận**.
   - **Kết hợp `P2` Stride-4 Decoder (M18)**: Cung cấp bản đồ đặc trưng phân giải cao ngay tại Cross-Attention để đầu FDR nhìn rõ biên chữ mảnh.
3. **Đảm bảo ổn định Warm-Start**: Tầng cuối `FDRDistributionHead` khởi tạo bằng `0` → phân phối đều đối xứng → $\\Delta_{\\text{step 0}} \\equiv 0$, giữ nguyên 100% đầu ra `dino_m2doc_r50.pth` ở bước 0.""",
        "insights": """### Nhận xét chuyên sâu — Method 20 (`DFINE-DINO`)
1. **Lập kỷ lục MỚI #1 trong toàn bộ nhóm suy luận thô (KHÔNG hậu xử lý `cell-snap`/NMS)**:
   - **`mAP@[.5:.95]` đạt 85.13%** (+1.78 pp so với baseline 83.35%), vượt qua cả **Method 18** (`85.01%`), **Method 15** (`84.94%`) và **Method 19** (`84.78%`).
   - Dẫn đầu toàn bảng nhóm không cell-snap về **`AP75` (92.01%)**, **`AP_small` (65.92%, +0.77 pp)**, **`Page-footer AP` (75.20% — phục hồi +1.50 pp so với M18 73.70%)**, **`Section-header AP` (86.13%)**, và **`Text AP` (92.96%)**.
2. **Dẫn đầu TUYỆT ĐỐI toàn bộ chuỗi M15–M25 về `Strict Macro F1` (88.34%, +0.18 pp)**:
   - Cải thiện đồng đều các lớp hiếm & khó: `Title` (+4.54 AP), `Page-header` (+3.87 AP), `Section-header` (+3.41 AP), `Caption` (+2.44 AP), `Formula F1` đạt **94.21%** và `Footnote F1` đạt **87.85%**.
3. **Giá trị khoa học cao**: Chứng minh trực tiếp rằng **FDR + GO-LSD + P2 Decoder** giúp đẩy mạnh độ chính xác định vị thuần mạng mà không phụ thuộc vào hậu xử lý PDF `cell-snap`.""",
    },
    "method21": {
        "title": "Method 21 — DEIM-Align-DINO (Matchability-Aware Loss + Merge/Split Suppression)",
        "overview": """- **Nền tảng**: Phát triển từ **DEIM** (*CVPR 2025*) kết hợp **Method 16 (`Align-DINO`)** trên nền `DINO_w_M2Doc` (**0 ms overhead kiến trúc**).
- **Cải tiến cốt lõi**: Thay One-to-Many + Varifocal Loss của M16 bằng **DEIM Matchability-Aware Loss (`loss_deim_mal`, $\\gamma=1.5$)** trên ghép 1-1 chặt chẽ + **Document Merge/Split Trap Suppression**.
- **Suy luận**: Post-hoc Class-Wise NMS IoU 0.5 (được chọn trên tập `valid` 300 trang).
- **Huấn luyện**: Cùng giao thức 1,400 trang phân tầng, backbone đóng băng, chọn checkpoint `ep1_q1` (23.7 phút).""",
        "design": """### Ý tưởng thiết kế cụ thể — Method 21 (`DEIM-Align-DINO`)
1. **Điểm nghẽn của Method 16**: One-to-Many matching ($k=4$) giúp giảm `Merge` xuống 3.21% nhưng sinh quá nhiều box trùng lặp, khiến `Strict F1` raw tụt thảm còn **69.65%** (và kể cả sau NMS vẫn tụt -1.01 pp còn **88.81%**).
2. **Ý tưởng cốt lõi (từ *DEIM*, CVPR 2025 + *Merge/Split Suppression*, Method 16)**:
   - **Matchability-Aware Loss (`loss_deim_mal`, $\\gamma = 1.5$)**: Thay vì giám sát top-$k$ queries trùng nhau, giữ **ghép 1-1** và dùng mục tiêu lũy thừa $\\text{IoU}^{1.5}$ với trọng số mẫu dương không bị triệt tiêu ở IoU trung bình (`pos_weight = 1.0`).
   - **Document Merge/Split Trap Suppression**: Giữ nguyên cơ chế tổng hợp bẫy gộp (hợp 2 GT kề nhau) và bẫy tách (cắt đôi GT) để chặn lỗi gộp khối.
   - **0 ms overhead kiến trúc**: Không thêm bất kỳ lớp hay tham số nào vào mạng lúc suy luận.
3. **So sánh trực diện với Method 16**: Kiểm chứng xem bỏ One-to-Many + chuyển sang DEIM MAL có khắc phục được chứng "trùng box" của M16 mà vẫn giữ lợi thế chống Merge & `AP_small` hay không.""",
        "insights": """### Nhận xét chuyên sâu — Method 21 (`DEIM-Align-DINO`)
1. **Vượt trội Method 16 trên hầu hết mọi tiêu chí quan trọng**:
   - **Raw output (chưa NMS)**: `Strict Micro F1` nhảy vọt từ **69.65%** (M16) lên **83.89%** (**+14.24 pp**!), `Perfect-page` từ 3.02% lên **14.84%**, `mAP` raw từ 81.99% lên **83.43%** (+1.44 pp) — chứng minh DEIM MAL giảm mạnh hiện tượng box trùng của One-to-Many.
   - **Sau Post-hoc NMS 0.5 (chọn trên valid)**: đạt **`mAP = 84.60%`** (vượt M16 `84.35%`), **`AP50 = 93.87%` (CAO NHẤT TOÀN BỘ 20 MÔ HÌNH!)**, **`Strict F1 = 89.45%`** (+0.64 pp so với M16 `88.81%`), **`Perfect-page = 40.49%`** (+2.86 pp so với M16 `37.63%`), và **`Title AP = 86.51%`** (+4.77 pp).
2. **Vẫn giữ ưu thế mạnh về chống lỗi cấu trúc & đối tượng nhỏ**:
   - `Merge GT rate` giảm còn **3.53%** (-0.52 pp vs baseline), `Split` **0.31%**, `Missed` **0.60%** (-0.32 pp), `AP_small` đạt **67.41%** (+2.25 pp — top 2 nhóm không cell-snap).
3. **Kết luận**: Method 21 là bản nâng cấp rõ rệt và cân bằng hơn hẳn so với Method 16.""",
    },
    "method22": {
        "title": "Method 22 — Synergy-DINO (Hợp Nhất Chọn Lọc M16 + M17 + M18 + M19)",
        "overview": """- **Nền tảng**: Hợp nhất có chọn lọc 4 mảnh ghép bổ trợ tốt nhất từ chuỗi M16–M19 trên nền `DINO_w_M2Doc`.
- **Cải tiến cốt lõi**: `P2` Decoder (M18) + `TypographyGridSidecarCNN` 5-scale (M17) + `IntraPageStructRelationHead` (M19, 0 ms infer) + `Merge/Split Trap Suppression` O2O-safe (M16, bỏ O2M).
- **Suy luận**: Bật `cell-snap` theo ô text PDF (được chọn trên tập `valid` 300 trang).
- **Huấn luyện**: Cùng giao thức 1,400 trang phân tầng, backbone đóng băng, chọn `ep1_q1` (26.2 phút).""",
        "design": """### Ý tưởng thiết kế cụ thể — Method 22 (`Synergy-DINO`)
1. **Động lực thiết kế**: Mỗi method 16–19 mạnh ở một khía cạnh khác nhau (M16 giảm Merge, M17 tận dụng typography/cell-snap, M18 mạnh nhất về biên `P2` và `Strict F1`, M19 mạnh nhất về `Cls-Acc` & `Macro F1`). Câu hỏi đặt ra là: *ghép các thành phần bổ trợ (và loại bỏ các thành phần xung đột) có tạo ra tổng thể mạnh hơn?*
2. **Kiến trúc hợp nhất 4 thành phần không xung đột**:
   - **Tầng đặc trưng**: `P2` Stride-4 Decoder (`resnet50_p2dec`, M18) + `TypographyGridSidecarCNN` Zero-Gated vào cả 5 tầng Neck `P2–P6` (M17).
   - **Tầng giám sát đa nhiệm (0 ms overhead lúc suy luận)**: `IntraPageStructRelationHead` (`rel_loss_weight=0.5`, M19) + `Merge/Split Trap Suppression` (M16, **không dùng O2M** nên không cần NMS).
   - **Chủ động loại bỏ**: Ma trận 2D Geo Bias $900\\times 900$ (giữ tốc độ nhanh ~0.44s/trang) và One-to-Many matching.
3. **Báo cáo minh bạch**: Đánh giá trên `valid` cả trước (`87.28% mAP`) và sau `cell-snap` (`92.16% mAP`) trước khi khóa chọn trên `test`.""",
        "insights": """### Nhận xét chuyên sâu — Method 22 (`Synergy-DINO`)
1. **Đồng hạng #1 toàn dự án về `mAP@[.5:.95]` (91.41%, +8.07 pp vs baseline)**:
   - Đạt `mAP = 91.41%`, `AP50 = 93.71%` (nhỉnh hơn M17 `93.70%`), `AP95 = 84.14%` (+50.51 pp), `AP_small = 77.30%` (+12.15 pp).
   - **Cải thiện vượt M17 ở các mục tiêu của M16 & M19**: `Merge GT rate` giảm còn **3.95%** (thấp hơn M17 `3.99%` và baseline `4.05%`), `Split` giảm còn **0.36%**, đồng thời đạt `Footnote AP` **89.92%**, `Page-header AP` **95.51%**, `Title AP` **88.68%**, `Section-header AP` **94.26%** (đều nhỉnh hơn M17!).
2. **Phát hiện thực nghiệm quan trọng (Budget Constraint)**:
   - Trong ngân sách tinh chỉnh ngắn **1,400 trang (1 epoch)**, việc tối ưu đồng thời 4 mục tiêu mới làm `Strict Micro F1` (89.79%) thấp hơn nhẹ M17/M18 (~0.12–0.18 pp) do cạnh tranh gradient giữa nhiều đầu phụ. Điều này chỉ ra rằng kiến trúc đa thành phần như `Synergy-DINO` sẽ phát huy hết biên độ tăng trưởng khi huấn luyện dài hơn trên toàn bộ 69,375 trang.""",
    },
    "method23": {
        "title": "Method 23 — DEIM-DFINE-DocLayout (Pure-Vision Real-Time Detector, 0 mBERT)",
        "overview": """- **Nền tảng**: Nhánh kiến trúc **thuần thị giác 100%** (KHÔNG `mBERT`, KHÔNG `pdf_cells`), xây dựng trên **D-FINE-Large** (`ustc-community/dfine-large-coco`, *ICLR 2025*) + **DEIM MAL** (*CVPR 2025*) + **Column-Aware ReadingOrderAuxHead** (*RT-DocLayout*, *ECCV 2026*).
- **Suy luận**: Ảnh RGB thuần `640×640` — chạy trực tiếp trên cả **ảnh scan / ảnh chụp điện thoại** với tốc độ thực thi thời gian thực.
- **Huấn luyện**: 1 epoch trên **56,000 trang train** phân tầng từ pretrained COCO (103.7 phút trên RTX 4060 8 GB), chọn checkpoint `ep1_s7000`.""",
        "design": """### Ý tưởng thiết kế cụ thể — Method 23 (`DEIM-DFINE-DocLayout`)
1. **Động lực mở rộng ngoài `DINO+M2Doc`**: Toàn bộ M15–M22 đều phụ thuộc `mBERT` + `pdf_cells` (nặng, ~2 FPS và giảm chất lượng nếu không có lớp text PDF sạch). Trong thực tế (ảnh scan, chụp điện thoại), cần một mô hình **thuần thị giác tốc độ cao** tương tự hướng đi của **Docling Heron** và **RT-DocLayout (ECCV 2026)**.
2. **Kiến trúc & Khung huấn luyện**:
   - **Backbone & Decoder**: `D-FINE-Large` (`HGNetv2` + Hybrid Encoder + 300-query FDR Decoder, `640×640`) khởi tạo từ trọng số COCO (chưa từng thấy dữ liệu tài liệu trước đó).
   - **DEIM Matchability-Aware Loss (`MAL`, $\\gamma=1.5$, weight `0.30`)**: Đẩy nhanh tốc độ hội tụ từ miền ảnh tự nhiên (COCO) sang miền tài liệu (DocLayNet) trong chỉ 1 epoch.
   - **Column-Aware `ReadingOrderAuxHead` (weight `0.25`, 0 ms overhead lúc suy luận)**: Tự suy nhãn thứ tự đọc có nhận diện cột (`left_of | (same_col & top_down)`) để điều chuẩn không gian biểu diễn query.
3. **Ý nghĩa so sánh**: Cho thấy rõ khoảng cách và đường cong hội tụ khi huấn luyện 1 mô hình thuần thị giác hiện đại từ COCO sang DocLayNet trong ngân sách GPU 8 GB.""",
        "insights": """### Nhận xét chuyên sâu — Method 23 (`DEIM-DFINE-DocLayout`)
1. **Tốc độ hội tụ ấn tượng từ ảnh tự nhiên (COCO) chỉ sau 1 epoch**:
   - Trên tập `valid` (300 trang), `mAP` tăng đều đặn qua từng mốc: **58.31%** (14k trang) → **65.67%** (28k) → **67.51%** (42k) → **67.96%** (56k trang) — đường cong vẫn đang đi lên rõ rệt (chưa bão hòa!).
   - Trên Full TEST (4,999 trang): đạt **`mAP = 65.76%`**, **`AP50 = 81.71%`**, **`AP75 = 71.62%`**, **`Strict F1 = 69.56%`**.
2. **Điểm sáng nổi bật — Lỗi Gộp (`Merge`) cực thấp & 0 phụ thuộc OCR**:
   - `Merge GT rate` chỉ **1.82%** — thấp hơn hơn 2 lần so với toàn bộ họ `DINO+M2Doc` (~4.0%) và tiệm cận **Docling Heron-101** (`mAP 68.18%`, `Merge 1.73%`) dù `Docling Heron-101` được IBM huấn luyện đủ lịch trình trên 150,000 tài liệu còn M23 mới chạy đúng **1 epoch (103 phút)**.
3. **Hướng phát triển tiếp**: Vì đường cong valid ở mốc 56k trang vẫn tăng, chỉ cần huấn luyện tiếp 6–12 epochs (trên Colab A100/L4), `DEIM-DFINE-DocLayout` hoàn toàn có tiềm năng vượt mốc **78–82% mAP** thuần thị giác ở tốc độ real-time.""",
    },
    "method24": {
        "title": "Method 24 — CellGraph-DINO (Hybrid Top-Down DINO + Bottom-Up Learnable GAT)",
        "overview": """- **Nền tảng**: Lấy cảm hứng từ **VGT** (*ICCV 2023*), **DLAFormer** (*ICDAR 2024*) và **DocGCN** — thử nghiệm nâng cấp hậu xử lý `cell-snap` cố định (rule-based) thành mạng **Edge-Conditioned Graph Attention Network (`CellGraphRefiner`, ~0.6M params)** học được trên đồ thị `pdf_cells`.
- **Cơ chế**: Dự đoán đồng thời nhãn nút (11 lớp + BG) và xác suất liên kết cùng khối `p_ij` trên đồ thị k-NN ($k=8$), sau đó gom cụm bằng Connected Components (`link_thr=0.5`) cho các lớp chữ và giữ nguyên `Picture/Table/Formula` từ `DINO+M2Doc`.
- **Lưu ý chấm điểm**: Đánh giá trực tiếp trên đầu ra exported (`score ≥ 0.30`) của `dino_m2doc` (baseline exported `mAP = 78.66%`, `AP95 = 32.18%`).""",
        "design": """### Ý tưởng thiết kế cụ thể — Method 24 (`CellGraph-DINO`)
1. **Câu hỏi nghiên cứu**: Bước `--cell-snap` của Method 17 chỉ là quy tắc hình học cố định (kéo biên theo ô chữ, không sửa được lỗi gộp/nhầm lớp). Liệu một mạng **GNN/GAT cực nhẹ** (~0.6M tham số) hoạt động trực tiếp trên đồ thị `pdf_cells` có thể *vừa* tạo biên pixel-exact *vừa* tự học quyết định tách/gộp đoạn văn?
2. **Thiết kế đồ thị & Kiến trúc thuần PyTorch**:
   - **Nút (Node `[N, 24]`)**: mỗi `pdf_cell` mang 4 tọa độ chuẩn hóa + 8 đặc trưng typography + 12 tín hiệu Top-Down (phân phối xác suất 11 lớp + confidence) từ `DINO+M2Doc`.
   - **Cạnh (Edge `[E, 8]`)**: đồ thị không gian k-NN ($k=8$) mang 8 đặc trưng cặp (`dx, dy, log|dx|, log|dy|, h_overlap_ioa, v_gap, log(h_j/h_i), same_dino_box`).
   - **3 tầng Edge-Conditioned GAT (4 heads, 128-d)** → 2 đầu: `node_cls_head` (12 lớp) và `edge_link_head` (xác suất cùng khối `p_ij`).
   - **Tái tạo khối**: Tìm thành phần liên thông (Connected Components) các cạnh cùng lớp có $p_{ij} \\ge 0.5$ và lấy khung bao ngoài các ô chữ trong mỗi cụm.""",
        "insights": """### Nhận xét chuyên sâu — Method 24 (`CellGraph-DINO`) — Phân Tích Thất Bại Có Giá Trị Khoa Học
1. **Chứng minh được giả thuyết về độ khít biên siêu cao (`AP95`)**:
   - So với `dino_m2doc` exported (`AP95 = 32.18%`), `CellGraph-DINO` đẩy **`AP95` tăng vọt +18.07 pp lên 50.25%**!
   - Riêng các lớp đơn dòng / ranh giới rõ đạt kết quả cực ấn tượng: **`Page-footer AP` tăng +17.14 pp (73.60% → 90.73%)**, **`Page-header AP` tăng +2.38 pp (78.56% → 80.94%)**.
2. **Chẩn đoán chính xác nguyên nhân `mAP` tổng thể giảm (62.30% vs 78.66%)**:
   - **Lỗi tách vỡ (Over-Splitting) nặng ở khối nhiều dòng**: `Split GT rate` tăng vọt từ `0.38%` lên **5.23%** (`split_frag_rate = 10.33%`), kéo `List-item AP` tụt còn **25.24%**, `Footnote AP` **32.50%**, `Title AP` **34.19%**, `Text AP` **59.84%**.
   - **2 nguyên nhân gốc rễ**: (a) Thuật toán giải mã **Connected Components** rất nhạy với chỉ 1 cạnh bị đứt (miss 1 cạnh giữa 2 dòng là cả đoạn bị tách đôi); (b) Tập huấn luyện dùng mô phỏng nhiễu từ GT thay vì đầu ra thật của DINO nên có độ lệch phân phối (*train-test distribution shift*) ở đặc trưng `same_dino_box`.
3. **Giá trị cho báo cáo đồ án**: Đây là một *negative result* rất sáng giá để thảo luận về giới hạn của giải mã đồ thị thuần túy (bottom-up connected components) so với định vị top-down + căn biên mềm (`cell-snap`), đồng thời chỉ ra hướng sửa cụ thể (dùng đồ thị làm **bộ tinh chỉnh biên/nhãn trên từng box DINO** thay vì phá vỡ hoàn toàn cấu trúc cụm của DINO).""",
    },
    "method25": {
        "title": "Method 25 — Axial-RoDLA-DINO (Axial/Strip Pooling Attention + Document Robustness)",
        "overview": """- **Nền tảng**: Phát triển từ **DocLayout-YOLO** (*2024/2025*, *Axis-Aware Attention*) và **RoDLA** (*CVPR 2024*) trên nền `DINO_w_M2Doc`.
- **Cải tiến cốt lõi**: Chèn `MultiLevelAxialNeckEnhancer` gồm 2 nhánh **Horizontal Strip Pooling `(1×W)`** và **Vertical Strip Pooling `(H×1)`** + Depthwise Conv + **Zero-Gate** vào cả 4 tầng Neck `P3–P6`, kèm cơ chế nhiễu tài liệu `DocumentPerturbationDataset`.
- **Suy luận**: Suy luận thô, không hậu xử lý (tốc độ nhanh, train 23.9 phút).""",
        "design": """### Ý tưởng thiết kế cụ thể — Method 25 (`Axial-RoDLA-DINO`)
1. **Điểm nghẽn của `DINO+M2Doc` gốc**: Các lớp tích chập cục bộ $3\\times 3$ ở Neck không nắm bắt trực tiếp cấu trúc **căn thẳng hàng theo toàn bộ chiều ngang/dọc trang** — vốn là đặc trưng hình học mạnh nhất của tài liệu (dòng tiêu đề ngang, header/footer, cột báo, lề danh sách).
2. **Ý tưởng cốt lõi (`AxialStripAttentionBlock` — Zero-Gated vào 4 tầng Neck)**:
   - **Nhánh Ngang (`H-Pool 1×W` + Conv `1×5`)**: Tổng hợp hồ sơ đặc trưng theo từng cột dọc để nhận diện ranh giới cột và lề trái/phải.
   - **Nhánh Dọc (`V-Pool H×1` + Conv `5×1`)**: Tổng hợp hồ sơ đặc trưng theo từng hàng ngang để bắt `Page-header`, `Page-footer`, `Section-header`, `Caption`.
   - **Cổng `Zero-Gate` (`axial_gate = 0`)**: Nhân cổng học được khởi tạo 0 trước khi cộng residual (`x + axial_gate * DWConv(x * σ(H + V))`), đảm bảo bước 0 khớp 100% pretrained và chi phí tính toán cực nhỏ.
3. **Khả năng mở rộng độ bền (RoDLA)**: Tích hợp sẵn `DocumentPerturbationDataset` (bóng đổ ánh sáng, lệch tương phản, mờ scan, nhiễu cảm biến) để huấn luyện & đánh giá độ bền `--eval-perturbed` kiểu DocLayNet-P.""",
        "insights": """### Nhận xét chuyên sâu — Method 25 (`Axial-RoDLA-DINO`)
1. **Cải thiện ổn định và rất nhẹ về chi phí tính toán**:
   - Đạt **`mAP = 84.84%`** (+1.49 pp so với baseline 83.35%), **`AP95 = 44.08%`** (+10.45 pp), **`Strict F1 = 89.88%`** — hiệu năng tiệm cận Method 15 (`84.94%`) và vượt Method 19 (`84.78%`) trong khi **không tốn chi phí ma trận $900\\times 900$** (thời gian train chỉ **23.9 phút** so với 32.4 phút ở M15 — nhanh hơn **26%**!).
2. **Phát huy đúng thế mạnh ở các lớp bám trục ngang/dọc**:
   - **`Caption F1` đạt 84.39%** (cao nhất trong các mô hình suy luận thô!), `Title AP` tăng **+4.50 pp** (86.24%), `Page-header AP` **+3.47 pp** (84.50%), `Section-header AP` **+2.80 pp** (85.53%), `List-item AP` **+2.18 pp** (90.43%).
3. **Tổng kết**: `AxialStripAttentionBlock` là module plug-and-play cực nhẹ, dễ tích hợp và cho tỷ lệ hiệu quả / chi phí tính toán (efficiency-to-gain ratio) rất cao.""",
    },
    "method26": {
        "title": "Method 26 — BookMap-DINO (22-ch LOO Book Layout Prior Heatmap Sidecar)",
        "overview": """- **Nền tảng**: Chuyển giao Sidecar 22 kênh Book-Context từ Method 8/9 lên nền chuẩn `DINO_w_M2Doc` (`dino_m2doc_r50.pth`) với cơ chế **Zero-Leakage Leave-One-Out (LOO)**.
- **Cải tiến cốt lõi**: `BookHeatmapSidecarCNN` mã hóa bản đồ prior bố cục LOO 22 kênh `[B, 22, 80, 80]` (11 kênh trung bình + 11 kênh nhất quán sắc nét từ các trang khác trong sách) hòa trộn vào 4 tầng Neck bằng cổng **Zero-Gate** (`book_map_gates = 0`).
- **Suy luận**: Suy luận thô, **không dùng cell-snap**, không dùng NMS.""",
        "design": """### Ý tưởng thiết kế cụ thể — Method 26 (`BookMap-DINO`)
1. **Động lực (RQ3 trên nền mạnh nhất)**: Ở Method 8/9, ngữ cảnh sách được gắn lên detector nhẹ (Heron/YOLO26) và bị giới hạn bởi năng lực mô hình nền. `BookMap-DINO` đưa bản đồ phân bố không gian 22 kênh LOO trực tiếp vào 4 tầng Neck của `DINO+M2Doc`.
2. **Đảm bảo toán học Zero-Leakage LOO & Zero-Init**:
   - Với trang $i$ thuộc tài liệu $\\mathcal{B}(i)$, bản đồ 22 kênh chỉ tổng hợp từ `base_preds` trên $\\mathcal{B}(i)\\setminus\\{i\\}$ (tuyệt đối không chạm trang $i$ hay GT), tự động lật ngang đồng bộ khi augmentation.
   - `feat_l + book_map_gates[l] * level_conv_l(resize(stem(book_heatmap)))` với `book_map_gates = 0` → bước 0 khớp 100% pretrained.""",
        "insights": """### Nhận xét chuyên sâu — Method 26 (`BookMap-DINO`) — #1 THUẦN MẠNG TOÀN ĐỒ ÁN
1. **Thiết lập kỷ lục mới cho mô hình THUẦN MẠNG (không `cell-snap`)**:
   - Đạt **`mAP = 85.52%`** (**+2.17 pp** so với `DINO+M2Doc` gốc 83.35%), vượt qua toàn bộ 11 mô hình đơn trang trước đó (kể cả #1 cũ là Method 20 `DFINE-DINO` 85.13% tới **+0.39 pp**!).
   - **`AP95 = 46.75%`** (**+13.12 pp** so với baseline 33.63%) — cao nhất trong tất cả các mô hình không dùng `cell-snap` hay GAT!
2. **Giảm đồng thời cả lỗi gộp lẫn bỏ sót**:
   - `Merge GT rate` giảm xuống **3.80%** (thấp nhất trong nhóm 1-to-1 DINO chuẩn, so với 4.05% ở baseline), `Missed rate` giảm xuống **0.86%**, `AP_small` nhảy lên **67.51%** (+2.35 pp).
3. **Ý nghĩa cho RQ3**: Chứng minh rõ ràng rằng khi mô hình nền đủ mạnh và không bị lỗi DN-mask, **ngữ cảnh không gian LOO toàn sách mang lại cải thiện thực chất và vượt trội hơn mọi kỹ thuật đơn trang thuần mạng**.""",
    },
    "method27": {
        "title": "Method 27 — BookProto-DINO (11-Class LOO Book Style Prototypes Cross-Attention)",
        "overview": """- **Nền tảng**: Lấy cảm hứng từ **Comp-HRDoc** (*CVPR 2024*) & Prototype Memory Banks trên nền `DINO_w_M2Doc`.
- **Cải tiến cốt lõi**: Nén phong cách từng lớp của cả cuốn sách thành **11 nguyên mẫu LOO `[B, 11, 16]`** (~11 KB/sách) + lớp `BookPrototypeCrossAttention` (Zero-Gate) gắn ngay tầng cuối Decoder.
- **Suy luận**: Suy luận thô, không `cell-snap`, overhead cực nhẹ.""",
        "design": """### Ý tưởng thiết kế cụ thể — Method 27 (`BookProto-DINO`)
1. **Điểm nghẽn của trung bình 2D**: Khi các trang trong cùng tài liệu có bố cục khác nhau (trang 1 cột xen trang 2 cột), việc cộng trung bình bản đồ 2D có thể gây nhòe tín hiệu.
2. **Ý tưởng cốt lõi**:
   - Trích xuất 11 vector nguyên mẫu phong cách 16 chiều (tọa độ trung bình, phương sai, tỷ lệ khung, tần suất vùng header/footer, tỷ lệ chẵn/lẻ) theo cơ chế LOO.
   - Kết hợp với 11 `class_embeds` học được thành `[B, 11, 256]`, cho 900 query ở tầng cuối Decoder thực hiện Cross-Attention qua cổng `book_proto_gate = 0` (có mask an toàn cho lớp vắng mặt / sách 1 trang).""",
        "insights": """### Nhận xét chuyên sâu — Method 27 (`BookProto-DINO`)
1. **Hiệu quả ấn tượng với dung lượng ngữ cảnh siêu nhỏ (~11 KB/sách)**:
   - Đạt **`mAP = 85.19%`** (+1.84 pp so với baseline 83.35%), vượt cả `M20 DFINE-DINO` (85.13%) và `M18 HiRes5S` (85.01%) dù chỉ lưu 11 vector 16 chiều/sách!
   - **`AP95 = 45.36%`** (+11.73 pp), **`AP_small = 67.68%`** (+2.52 pp), **`Merge = 3.86%`** (-0.19 pp), **`Perfect-Page = 43.07%`**.
2. **Ưu điểm triển khai**: Không cần lưu memmap hàng GB hay bản đồ 2D, cực kỳ dễ đóng gói vào hệ thống IDP xử lý tài liệu lớn.""",
    },
    "method28": {
        "title": "Method 28 — BookFeat-DINO (LOO Visual Memmap Residual-Concat + Context Dropout)",
        "overview": """- **Nền tảng**: Nâng cấp kỹ thuật Residual-Concat Book-Context của Method 10/11 lên nền `DINO_w_M2Doc`.
- **Cải tiến cốt lõi**: Nạp đặc trưng thị giác LOO đa tỉ lệ `P4 [256,40,40]` & `P5 [256,20,20]` từ memmap float16, hợp nhất vào 4 tầng Neck qua `ResidualConcatBookFeatFusion` (Zero-Init Conv 1×1) kèm **Context Dropout (`p = 0.1`)**.
- **Suy luận**: Suy luận thô, không `cell-snap`.""",
        "design": """### Ý tưởng thiết kế cụ thể — Method 28 (`BookFeat-DINO`)
1. **Ý tưởng cốt lõi**: Kết hợp đặc trưng thị giác tổng quát của toàn cuốn sách (từ backbone đóng băng) với đặc trưng trang hiện tại ở cả 4 tầng Neck bằng phép nối `Concat(512) → Conv3×3 → GroupNorm → SiLU → Zero-Init Conv1×1(256)`.
2. **Context Dropout (`p = 0.1`)**: Xóa ngẫu nhiên toàn bộ nhánh ngữ cảnh sách ở 10% mẫu huấn luyện để mạng không lệ thuộc quá mức vào sách và giữ hiệu năng cao ngay cả trên tài liệu 1 trang.""",
        "insights": """### Nhận xét chuyên sâu — Method 28 (`BookFeat-DINO`) — #1 `AP_small` THUẦN MẠNG
1. **Dẫn đầu tuyệt đối về vật thể nhỏ (`AP_small`) trong toàn bộ các mô hình không dùng `cell-snap`**:
   - **`AP_small = 68.27%`** (**+3.11 pp** so với `DINO+M2Doc` gốc 65.16%, vượt cả M16 `67.78%` và M21 `67.41%`!).
   - **`mAP = 85.13%`** (+1.78 pp, ngang bằng #1 đơn trang cũ M20), **`AP95 = 45.70%`** (+12.07 pp), **`Merge = 3.92%`**.
2. **Nhận xét**: Tín hiệu thị giác LOO đặc biệt hữu ích để nhận diện các khối nhỏ/mảnh nằm ở vùng quen thuộc của cuốn sách.""",
    },
    "method29": {
        "title": "Method 29 — AnchorQuery-DINO (Few-Shot LOO Anchor-Page Query Injection & Cross-Attention)",
        "overview": """- **Nền tảng**: Lấy cảm hứng từ **Few-Shot Template Prompting / Visual In-Context Learning** trên nền `DINO_w_M2Doc`.
- **Cải tiến cốt lõi**: Chọn 3–5 trang neo phân bố đều trong sách (LOO), trích xuất tối đa `K = 48` hộp neo ưu tiên lớp template, pha mềm vào đuôi 900 query ở `pre_decoder` (`g = tanh(box_gate)`) kết hợp **Late Anchor Cross-Attention** ở tầng cuối Decoder.
- **Suy luận**: Suy luận thô, không `cell-snap`.""",
        "design": """### Ý tưởng thiết kế cụ thể — Method 29 (`AnchorQuery-DINO`)
1. **Ý tưởng cốt lõi**: Thay vì tổng hợp toàn bộ sách (tốn chi phí), chỉ cần đọc 3–5 trang neo đại diện (LOO) để lấy các hộp lặp lại (`Page-header`, `Page-footer`, `Footnote`, `Title`, `Section-header`).
2. **Cơ chế chèn 2 tầng Zero-Init**:
   - **Pre-Decoder**: pha mềm đuôi 48 query yếu nhất về tọa độ anchor theo `g = tanh(book_anchor_box_gate)` (bảo toàn 100% nhóm CDN đứng đầu).
   - **Final Decoder**: toàn bộ 900 query cross-attend tới tập descriptor 16D của các hộp neo qua `book_anchor_attn_gate = 0`.""",
        "insights": """### Nhận xét chuyên sâu — Method 29 (`AnchorQuery-DINO`)
1. **Đạt mAP thuần mạng cao thứ 3 toàn bảng (`85.28%`) và tỉ lệ bỏ sót thấp nhất nhóm 1-to-1 chuẩn**:
   - **`mAP = 85.28%`** (+1.93 pp so với baseline 83.35%), **`AP95 = 45.86%`** (+12.23 pp), **`AP_small = 67.66%`**.
   - **`Missed rate = 0.84%`** (giảm rõ so với 0.91% ở baseline và thấp hơn cả M15/M18/M19/M20/M25), **`Merge = 3.86%`**.
2. **Giá trị thực tế**: Chỉ cần xử lý 3–5 trang neo (thay vì chạy toàn bộ hàng trăm trang của sách ở lượt 1) → giảm mạnh chi phí suy luận hai lượt của Book-Context!""",
    },
    "method30": {
        "title": "Method 30 — BookTypo-DINO (12-ch Book-Normalized Typography & Page-Parity + Cell-Snap)",
        "overview": """- **Nền tảng**: Nâng cấp Method 17 (`TypoOCR-DINO`) lên cấp tài liệu với **0% dự đoán hay nhãn cần trước** (chỉ dùng tọa độ `pdf_cells` không nhãn + `page_no`).
- **Cải tiến cốt lõi**: Lưới **12 kênh Book-Normalized Typography & Page-Parity** (`h / book_median_h`, `P90`, độ gần Gauss tới `header_y`/`footer_y`/`left_margin` của cả sách, và cờ trang chẵn/lẻ `page_no % 2`) + `BookTypographySidecarCNN` (Zero-Gate) + **`cell-snap`**.
- **Suy luận**: Bật `--cell-snap` (chọn trên tập `valid` 300 trang).""",
        "design": """### Ý tưởng thiết kế cụ thể — Method 30 (`BookTypo-DINO`)
1. **Khắc phục nhược điểm đơn trang của Method 17**: Ở Method 17, chiều cao chữ chuẩn hóa theo *median của chính trang đó* — dễ sai lệch trên trang ít chữ hoặc trang toàn bảng. `BookTypo-DINO` chuẩn hóa theo **median & P90 của cả cuốn sách** (tính hoàn toàn từ `pdf_cells` không nhãn).
2. **Bổ sung cấu trúc sách & tính chẵn/lẻ**:
   - Kênh 8–10: độ gần Gauss tới vị trí `header_y`, `footer_y`, `left_margin` lặp lại của sách.
   - Kênh 11: cờ chẵn/lẻ `page_no % 2` giúp phân biệt lề đối xứng trang trái/phải.
   - Hoàn toàn **1 lượt suy luận duy nhất** (không cần chạy detector lượt 1 như M26–M29!).""",
        "insights": """### Nhận xét chuyên sâu — Method 30 (`BookTypo-DINO`) — #1 TOÀN BẢNG 26 MÔ HÌNH
1. **Phá kỷ lục toàn bộ đồ án trên mọi chỉ số định vị chính**:
   - **`mAP = 91.45%`** (**+8.10 pp** so với baseline 83.35%, vượt cả Method 17 & Method 22 `91.41%`!).
   - **`AP95 = 84.31%`** (**+50.68 pp**, kỷ lục mới toàn bảng!).
   - **`AP_small = 79.72%`** (**+14.56 pp** so với baseline và vượt M17 `77.48%` tới **+2.24 pp**!).
   - **`Merge GT rate = 3.84%`** (tốt hơn cả M17 `3.99%` và M22 `3.95%`), **`Perfect-Page = 42.99%`**.
2. **Ưu thế vượt trội khi triển khai thực tế**: Chỉ tốn **1 lượt suy luận duy nhất** (không cần cache `base_preds` lượt 1), 100% Zero-Leakage, là ứng viên **#1 cho chế độ Chính xác cực đại trên PDF số hóa**.""",
    },
    "method31": {
        "title": "Method 31 — BookConsist-DINO (D-FINE + Neighbor Window t±1,2 + Cross-Page Consistency Loss)",
        "overview": """- **Nền tảng**: Kiến trúc **Flagship Book-Context** kết hợp Method 20 (`DFINE-DINO` 4-scale) + cửa sổ trang láng giềng `t±1, t±2` + hàm mất mát nhất quán liên trang.
- **Cải tiến cốt lõi**: `FDRDistributionHead` (17-bin 4 cạnh + GO-LSD) + `NeighborWindowCrossAttention` (token 18D gồm độ lệch trang & cờ `same_parity`) + `loss_book_consist` (BCE mềm trên 5 lớp template lặp lại khi prior láng giềng ≥ 0.70, **0 ms overhead**).
- **Suy luận**: Suy luận thô, không `cell-snap`.""",
        "design": """### Ý tưởng thiết kế cụ thể — Method 31 (`BookConsist-DINO`)
1. **Khắc phục nhược điểm trung bình toàn sách**: Sách dài thường thay đổi bố cục theo từng chương; chỉ nhìn cửa sổ láng giềng **`t±1, t±2`** (kèm cờ cùng chẵn/lẻ `same_parity`) giúp nắm bắt đúng ngữ cảnh cục bộ mà không bị nhiễu bởi các chương xa.
2. **Ba trụ cột cộng hưởng**:
   - **D-FINE (FDR + GO-LSD)**: tinh chỉnh biên 4 cạnh mức sub-pixel.
   - **Zero-Gated Neighbor Window Cross-Attention**: tầng cuối Decoder chú ý tới tối đa 64 token láng giềng 18D.
   - **Cross-Page Consistency Loss (`loss_book_consist`)**: lấy mẫu prior láng giềng tại tâm box dự đoán bằng `F.grid_sample` và ràng buộc nhất quán nhãn cho `Page-header`, `Page-footer`, `Footnote`, `Title`, `Section-header` (0 ms overhead suy luận).""",
        "insights": """### Nhận xét chuyên sâu — Method 31 (`BookConsist-DINO`) — #2 THUẦN MẠNG & CÂN BẰNG NHẤT NHÓM BOOK-CONTEXT
1. **Đạt cân bằng xuất sắc giữa mAP, AP95, F1 và độ chính xác phân loại**:
   - **`mAP = 85.43%`** (+2.08 pp so với baseline 83.35%, đứng **#2 thuần mạng toàn bảng** chỉ sau M26 `85.52%`, vượt M20 `DFINE-DINO` đơn trang tới **+0.30 pp**!).
   - **`AP95 = 46.00%`** (+12.37 pp), **`Strict F1 = 89.80%`** (cao nhất nhóm M26–M31!), **`Macro F1 = 88.24%`** (cao nhất nhóm M26–M31!), **`Cls-Acc = 96.62%`** (cao nhất nhóm M26–M31!), **`Perfect-Page = 43.07%`**.
2. **Khẳng định giá trị của Neighbor Consistency**: Việc bổ sung cửa sổ láng giềng `t±1, t±2` + `loss_book_consist` giúp bảo toàn và nâng cao độ chính xác phân loại (`Cls-Acc 96.62%`, `Macro F1 88.24%`) trong khi vẫn đẩy `mAP` và `AP95` vượt xa bản đơn trang M20.""",
    },
}


def build_single_method_notebook(method: str) -> dict[str, Any]:
    spec = METHOD_SPECS[method]
    cells: list[dict[str, Any]] = []

    # Title & Overview
    cells.append(
        md_cell(
            f"""# Báo Cáo Đánh Giá: {spec['title']}

Notebook báo cáo phân tích chi tiết kết quả thực nghiệm của **`{method}`** trên tập chuẩn **DocLayNet TEST (4,999 trang, 66,531 GT boxes)**, sử dụng đầy đủ bộ tiêu chí của `src/common/metrics.py` và `scripts/evaluate_predictions.py`.

## 1. Tổng quan phương pháp
{spec['overview']}

> **Quy trình huấn luyện chuẩn hóa (chung cho cả 5 Method 15–19)**: Warm-start từ `dino_m2doc_r50.pth`, huấn luyện 1 lượt qua **1,400 trang train** lấy mẫu phân tầng theo `doc_category`, đóng băng backbone ResNet-50, `lr_transformer=1e-5`, `lr_new=2e-4`, `batch=1 × grad_accum=8`, `bf16 AMP`. Checkpoint và tùy chọn hậu xử lý được chọn **hoàn toàn trên tập valid (300 trang)**, không chạm tập test."""
        )
    )

    # Setup & load data
    cells.append(
        code_cell(
            f"""from pathlib import Path
import sys
import subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from IPython.display import display, Markdown

ROOT = Path.cwd().resolve()
while ROOT != ROOT.parent and not (ROOT / "methods" / "dino_common").is_dir():
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from methods.dino_common.report_parser import load_method_report, DOCLAYNET_CLASSES
from methods.dino_common.arch_diagrams import draw_architecture

METHOD = "{method}"
BASELINE = "dino_m2doc"

plt.rcParams.update({{
    "figure.dpi": 120,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "font.size": 10,
}})

rep = load_method_report(ROOT, METHOD)
base = load_method_report(ROOT, BASELINE)

tj = rep["test_json"]
bj = base["test_json"]
et = rep["eval_txt"]
bt = base["eval_txt"]
st = rep["train_state"]

print(f"Loaded report for : {{rep['meta']['label']}}")
print(f"Baseline          : {{base['meta']['label']}}")
print(f"Test split        : {{tj['num_images']:,}} images | GT={{et['n_gt']:,}} | Pred={{et['n_pred']:,}} (Pred/GT={{et['pred_gt_ratio']:.3f}})")
print(f"Best checkpoint   : {{st.get('best', {{}}).get('tag', 'n/a')}} | Train time: {{st.get('train_minutes', 'n/a')}} min")"""
        )
    )

    # Architecture diagram + detailed design rationale
    cells.append(
        md_cell(
            f"""## 1.2 Sơ đồ Kiến trúc & Ý tưởng Thiết kế Cụ thể

{spec['design']}"""
        )
    )

    cells.append(
        code_cell(
            """# Vẽ sơ đồ kiến trúc chi tiết đúng theo mã nguồn cài đặt của pipeline
fig_arch = draw_architecture(METHOD)
plt.show()"""
        )
    )

    # Optional re-run test cell
    cells.append(
        md_cell(
            """## 2. Tùy chọn chạy lại đánh giá trên tập TEST (Re-evaluation)

Mặc định `RERUN_TEST = False` để đọc trực tiếp kết quả chính thức đã chấm trên toàn bộ **4,999 trang DocLayNet TEST** tại `methods/<method>/report/`.
Nếu bạn đã tải trọng số `best.pth` từ Google Drive vào `methods/<method>/weights/best.pth` và muốn tái chạy suy luận + chấm điểm, đổi `RERUN_TEST = True`."""
        )
    )

    cells.append(
        code_cell(
            """RERUN_TEST = False

if RERUN_TEST:
    weights_path = ROOT / "methods" / METHOD / "weights" / "best.pth"
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Chưa tìm thấy trọng số tại {weights_path}. "
            "Hãy tải từ https://drive.google.com/drive/folders/1fxdJ6RY--Eo00tD2rXJzP4bt6b4lDMXm"
        )
    cmd_eval = [
        sys.executable, str(ROOT / "methods" / "dino_common" / "full_train.py"),
        "--method", METHOD, "--eval-only", "--resume", "--train-subset", "1400",
    ]
    cmd_metrics = [
        sys.executable, str(ROOT / "scripts" / "evaluate_predictions.py"),
        "--method", METHOD, "--split", "test", "--loose", "--plot",
    ]
    subprocess.run(cmd_eval, cwd=ROOT, check=True)
    subprocess.run(cmd_metrics, cwd=ROOT, check=True)
    rep = load_method_report(ROOT, METHOD)
    tj, et, st = rep["test_json"], rep["eval_txt"], rep["train_state"]
    print("Đã chạy lại và cập nhật kết quả TEST thành công.")
else:
    print("Sử dụng bộ kết quả chính thức đã lưu tại:", rep["report_dir"])"""
        )
    )

    # Training dynamics & validation selection
    cells.append(
        md_cell(
            """## 3. Quá trình huấn luyện & Chọn checkpoint trên tập Valid (300 trang)"""
        )
    )

    cells.append(
        code_cell(
            """steps_df = rep.get("train_steps")
curve = st.get("curve", [])

# Bảng chọn checkpoint / ablation trên Valid 300 trang
val_rows = []
base_val = base["train_state"].get("curve", [])
if base_val:
    bm = base_val[0]["metrics"]
    val_rows.append({
        "Checkpoint / Cấu hình": "DINO+M2Doc (Baseline)",
        "Samples": 0,
        "mAP (%)": bm["mAP"] * 100,
        "AP50 (%)": bm["AP50"] * 100,
        "AP75 (%)": bm["AP75"] * 100,
        "AP95 (%)": bm["AP95"] * 100,
        "Strict F1 (%)": bm["strict_micro_f1"] * 100,
        "Merge (%) ↓": bm["merge_gt_rate"] * 100,
        "Perfect Page (%)": bm["perfect_page_rate"] * 100,
    })
for c in curve:
    cm = c["metrics"]
    val_rows.append({
        "Checkpoint / Cấu hình": c["tag"],
        "Samples": c.get("samples_seen", -1) if c.get("samples_seen", -1) >= 0 else "post-hoc",
        "mAP (%)": cm["mAP"] * 100,
        "AP50 (%)": cm["AP50"] * 100,
        "AP75 (%)": cm["AP75"] * 100,
        "AP95 (%)": cm["AP95"] * 100,
        "Strict F1 (%)": cm["strict_micro_f1"] * 100,
        "Merge (%) ↓": cm["merge_gt_rate"] * 100,
        "Perfect Page (%)": cm["perfect_page_rate"] * 100,
    })

val_df = pd.DataFrame(val_rows)
if len(val_df) > 1:
    display(Markdown("### Bảng 3.1 — Kết quả chọn checkpoint & hậu xử lý trên Valid (300 trang)"))
    display(val_df.style.format({
        "mAP (%)": "{:.2f}", "AP50 (%)": "{:.2f}", "AP75 (%)": "{:.2f}",
        "AP95 (%)": "{:.2f}", "Strict F1 (%)": "{:.2f}", "Merge (%) ↓": "{:.2f}",
        "Perfect Page (%)": "{:.2f}",
    }).hide(axis="index"))
else:
    print("Không có dữ liệu chọn checkpoint nhiều mốc trên tập Valid (xem chi tiết trạng thái huấn luyện:", st, ")")

if steps_df is not None and not steps_df.empty:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.2))
    ax1.plot(steps_df["pos"], steps_df["loss"], marker="o", lw=2, color=rep["meta"]["color"], label="Total Loss")
    ax1.axvline(700, color="#ef4444", ls="--", lw=1.3, label="ep1_q1 (700 trang — Best)")
    ax1.set_title(f"{rep['meta']['short']} — Đường cong Training Loss", fontweight="bold")
    ax1.set_xlabel("Số trang huấn luyện đã duyệt")
    ax1.set_ylabel("Loss")
    ax1.legend()

    x = np.arange(len(val_df))
    w = 0.28
    ax2.bar(x - w, val_df["mAP (%)"], w, label="mAP", color="#2563eb")
    ax2.bar(x, val_df["Strict F1 (%)"], w, label="Strict F1", color="#10b981")
    ax2.bar(x + w, val_df["AP95 (%)"], w, label="AP95", color="#f59e0b")
    ax2.set_xticks(x)
    ax2.set_xticklabels(val_df["Checkpoint / Cấu hình"], rotation=20, ha="right", fontsize=8.5)
    ax2.set_ylabel("Điểm (%)")
    ax2.set_ylim(0, 102)
    ax2.set_title("So sánh các checkpoint trên Valid (300 trang)", fontweight="bold")
    ax2.legend(loc="lower right")
    plt.tight_layout()
    plt.show()
elif len(val_df) > 1:
    fig, ax = plt.subplots(figsize=(9, 4.0))
    x = np.arange(len(val_df))
    w = 0.26
    ax.bar(x - w, val_df["mAP (%)"], w, label="mAP", color="#2563eb")
    ax.bar(x, val_df["Strict F1 (%)"], w, label="Strict F1", color="#10b981")
    ax.bar(x + w, val_df["AP95 (%)"], w, label="AP95", color="#f59e0b")
    ax.set_xticks(x)
    ax.set_xticklabels(val_df["Checkpoint / Cấu hình"], rotation=18, ha="right", fontsize=8.5)
    ax.set_ylabel("Điểm (%)")
    ax.set_ylim(0, 102)
    ax.set_title(f"{rep['meta']['short']} — Tiến trình hội tụ trên Valid (300 trang)", fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.show()"""
        )
    )

    # Extra ablation cell for Method 16 & Method 21 (raw vs NMS on test)
    if method in ("method16", "method21"):
        cells.append(
            code_cell(
                """# Ablation đặc thù Method 16: So sánh Raw Output vs Post-hoc NMS (class-wise IoU 0.5) trên Full TEST (4,999 trang)
raw_j = rep.get("test_raw_json")
if raw_j:
    ab_keys = [
        ("mAP", "mAP@[.5:.95] (%)", 100),
        ("AP50", "AP50 (%)", 100),
        ("AP75", "AP75 (%)", 100),
        ("AP95", "AP95 (%)", 100),
        ("AP_small", "AP small (%)", 100),
        ("strict_micro_precision", "Strict Precision (%)", 100),
        ("strict_micro_recall", "Strict Recall (%)", 100),
        ("strict_micro_f1", "Strict Micro F1 (%)", 100),
        ("strict_macro_f1", "Strict Macro F1 (%)", 100),
        ("loose_micro_f1", "Loose Micro F1 (%)", 100),
        ("merge_gt_rate", "Merge GT rate (%) ↓", 100),
        ("split_gt_rate", "Split GT rate (%) ↓", 100),
        ("missed_rate", "Missed rate (%) ↓", 100),
        ("perfect_page_rate", "Perfect-page rate (%)", 100),
    ]
    ab_rows = []
    for k, label, scale in ab_keys:
        v0, v1 = raw_j[k] * scale, tj[k] * scale
        ab_rows.append({"Tiêu chí": label, f"{rep['meta']['short']} Raw (không NMS)": v0, f"{rep['meta']['short']} + NMS 0.5": v1, "Δ (NMS - Raw)": v1 - v0})
    display(Markdown("### Bảng 3.2 — Ablation trên Full TEST (4,999 trang): Tác động của Post-hoc NMS"))
    display(pd.DataFrame(ab_rows).style.format({
        f"{rep['meta']['short']} Raw (không NMS)": "{:.2f}", f"{rep['meta']['short']} + NMS 0.5": "{:.2f}", "Δ (NMS - Raw)": "{:+.2f}"
    }).hide(axis="index"))"""
            )
        )

    # Overall test metrics table
    cells.append(
        md_cell(
            """## 4. Tổng hợp toàn bộ tiêu chí đánh giá trên DocLayNet TEST (4,999 trang)

Bao gồm đầy đủ 4 nhóm tiêu chí từ `src/common/metrics.py` & `scripts/evaluate_predictions.py`:
1. **COCO mAP đầy đủ (`score ≥ 0.001`)**: `mAP@[.5:.95]`, `AP50`, `AP75`, `AP95`, `AP_small/medium/large`.
2. **COCO mAP & Average Recall trên file xuất (`score ≥ 0.30`)**: `mAP`, `AR@1/10/100`, `AR_small/medium/large`.
3. **Strict & Loose (Localization-only) tại IoU ≥ 0.50**: Micro/Macro Precision, Recall, F1, Mean IoU.
4. **Phân tích lỗi (IoU ≥ 0.50) & Tốc độ suy luận**: Cls-Accuracy, Merge/Split/Missed/BG rate, Perfect-page rate, Time/page & FPS."""
        )
    )

    cells.append(
        code_cell(
            """rows_summary = [
    ("COCO mAP (score ≥ 0.001)", "mAP@[.5:.95] (%)", bj["mAP"]*100, tj["mAP"]*100, False),
    ("COCO mAP (score ≥ 0.001)", "AP50 (%)", bj["AP50"]*100, tj["AP50"]*100, False),
    ("COCO mAP (score ≥ 0.001)", "AP75 (%)", bj["AP75"]*100, tj["AP75"]*100, False),
    ("COCO mAP (score ≥ 0.001)", "AP95 (%)", bj["AP95"]*100, tj["AP95"]*100, False),
    ("COCO mAP (score ≥ 0.001)", "AP small (%)", bj["AP_small"]*100, tj["AP_small"]*100, False),
    ("COCO mAP (score ≥ 0.001)", "AP medium (%)", bj["AP_medium"]*100, tj["AP_medium"]*100, False),
    ("COCO mAP (score ≥ 0.001)", "AP large (%)", bj["AP_large"]*100, tj["AP_large"]*100, False),
    ("COCO Export (score ≥ 0.30)", "mAP@[.5:.95] export (%)", bt["coco_exported"]["map"]*100, et["coco_exported"]["map"]*100, False),
    ("COCO Export (score ≥ 0.30)", "AR@1 / AR@10 / AR@100 (%)", bt["coco_exported"]["ar100"]*100, et["coco_exported"]["ar100"]*100, False),
    ("COCO Export (score ≥ 0.30)", "AR small / medium / large (%)", bt["coco_exported"]["ar_small"]*100, et["coco_exported"]["ar_small"]*100, False),
    ("Strict (IoU ≥ 0.50)", "Strict Micro Precision (%)", bj["strict_micro_precision"]*100, tj["strict_micro_precision"]*100, False),
    ("Strict (IoU ≥ 0.50)", "Strict Micro Recall (%)", bj["strict_micro_recall"]*100, tj["strict_micro_recall"]*100, False),
    ("Strict (IoU ≥ 0.50)", "Strict Micro F1 (%)", bj["strict_micro_f1"]*100, tj["strict_micro_f1"]*100, False),
    ("Strict (IoU ≥ 0.50)", "Strict Macro F1 (%)", bj["strict_macro_f1"]*100, tj["strict_macro_f1"]*100, False),
    ("Strict (IoU ≥ 0.50)", "Mean IoU (matched)", bt["strict"]["micro"]["mean_iou"]*100, et["strict"]["micro"]["mean_iou"]*100, False),
    ("Loose (IoU ≥ 0.50)", "Loose Micro Precision (%)", bt["loose"]["micro"]["precision"]*100, et["loose"]["micro"]["precision"]*100, False),
    ("Loose (IoU ≥ 0.50)", "Loose Micro Recall (%)", bt["loose"]["micro"]["recall"]*100, et["loose"]["micro"]["recall"]*100, False),
    ("Loose (IoU ≥ 0.50)", "Loose Micro F1 (%)", bj["loose_micro_f1"]*100, tj["loose_micro_f1"]*100, False),
    ("Loose (IoU ≥ 0.50)", "Loose Macro F1 (%)", bt["loose"]["macro"]["f1"]*100, et["loose"]["macro"]["f1"]*100, False),
    ("Error Analysis (IoU ≥ 0.50)", "Cls-Accuracy (%)", bj["cls_accuracy"]*100, tj["cls_accuracy"]*100, False),
    ("Error Analysis (IoU ≥ 0.50)", "Merge GT rate (%) ↓", bj["merge_gt_rate"]*100, tj["merge_gt_rate"]*100, True),
    ("Error Analysis (IoU ≥ 0.50)", "Split GT rate (%) ↓", bj["split_gt_rate"]*100, tj["split_gt_rate"]*100, True),
    ("Error Analysis (IoU ≥ 0.50)", "Missed GT rate (%) ↓", bj["missed_rate"]*100, tj["missed_rate"]*100, True),
    ("Error Analysis (IoU ≥ 0.50)", "Background pred rate (%) ↓", bj["bg_rate"]*100, tj["bg_rate"]*100, True),
    ("Error Analysis (IoU ≥ 0.50)", "Perfect-page rate (%)", bj["perfect_page_rate"]*100, tj["perfect_page_rate"]*100, False),
    ("Runtime", "Median s/page (↓)", bt.get("runtime", {}).get("median_s", 0.0), et.get("runtime", {}).get("median_s", 0.0), True),
    ("Runtime", "P95 s/page (↓)", bt.get("runtime", {}).get("p95_s", 0.0), et.get("runtime", {}).get("p95_s", 0.0), True),
    ("Runtime", "FPS (mean)", bj.get("fps", 0.0), tj.get("fps", 0.0), False),
]

df_sum = pd.DataFrame([
    {
        "Nhóm": g, "Tiêu chí": m,
        "DINO+M2Doc (Base)": b, rep["meta"]["short"]: v,
        "Δ vs Base": v - b,
        "Trạng thái": ("Tốt hơn" if (v < b if lower else v > b) else ("Ngang" if abs(v - b) < 1e-4 else "Kém hơn")),
    }
    for g, m, b, v, lower in rows_summary
])
display(df_sum.style.format({
    "DINO+M2Doc (Base)": "{:.2f}", rep["meta"]["short"]: "{:.2f}", "Δ vs Base": "{:+.2f}"
}).hide(axis="index"))"""
        )
    )

    # Per-class analysis
    cells.append(
        md_cell(
            """## 5. Phân tích hiệu năng chi tiết theo 11 lớp DocLayNet"""
        )
    )

    cells.append(
        code_cell(
            """cls_rows = []
for cls in DOCLAYNET_CLASSES:
    sc = et["strict"]["per_class"][cls]
    lc = et["loose"]["per_class"][cls]
    ap_m = tj["per_category"][cls]["ap"] * 100
    ap50_m = tj["per_category"][cls]["ap50"] * 100
    ap_b = bj["per_category"][cls]["ap"] * 100
    f1_m = tj["per_class_f1"][cls] * 100
    f1_b = bj["per_class_f1"][cls] * 100
    cls_rows.append({
        "Class": cls,
        "GT": sc["gt"],
        "Pred": sc["pred"],
        "AP (%)": ap_m,
        "ΔAP": ap_m - ap_b,
        "AP50 (%)": ap50_m,
        "Strict P (%)": sc["precision"] * 100,
        "Strict R (%)": sc["recall"] * 100,
        "Strict F1 (%)": f1_m,
        "ΔF1": f1_m - f1_b,
        "Loose F1 (%)": lc["f1"] * 100,
    })

df_cls = pd.DataFrame(cls_rows)
display(df_cls.style.format({
    "GT": "{:,}", "Pred": "{:,}", "AP (%)": "{:.2f}", "ΔAP": "{:+.2f}", "AP50 (%)": "{:.2f}",
    "Strict P (%)": "{:.2f}", "Strict R (%)": "{:.2f}", "Strict F1 (%)": "{:.2f}",
    "ΔF1": "{:+.2f}", "Loose F1 (%)": "{:.2f}",
}).hide(axis="index"))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.5), sharey=True)
y = np.arange(len(df_cls))
h = 0.36

ax1.barh(y - h/2, [bj["per_category"][c]["ap"]*100 for c in DOCLAYNET_CLASSES], h, label="DINO+M2Doc (Base)", color="#94a3b8")
ax1.barh(y + h/2, df_cls["AP (%)"], h, label=rep["meta"]["short"], color=rep["meta"]["color"])
ax1.set_yticks(y)
ax1.set_yticklabels(DOCLAYNET_CLASSES)
ax1.invert_yaxis()
ax1.set_xlim(min(65, max(0, float(df_cls["AP (%)"].min()) - 6)), 104)
ax1.set_xlabel("COCO AP@[.5:.95] (%)")
ax1.set_title("So sánh AP theo lớp (Full score ≥ 0.001)", fontweight="bold")
ax1.legend(loc="lower right")
for i, (ap, dap) in enumerate(zip(df_cls["AP (%)"], df_cls["ΔAP"])):
    ax1.text(ap + 0.4, i + h/2, f"{ap:.1f} ({dap:+.1f})", va="center", fontsize=8)

ax2.barh(y - h/2, df_cls["Strict F1 (%)"], h, label="Strict F1 (Vị trí + Nhãn)", color="#10b981")
ax2.barh(y + h/2, df_cls["Loose F1 (%)"], h, label="Loose F1 (Chỉ vị trí)", color="#8b5cf6")
ax2.set_xlim(min(65, max(0, float(df_cls["Strict F1 (%)"].min()) - 6)), 104)
ax2.set_xlabel("F1-Score (%)")
ax2.set_title("So sánh Strict F1 vs Loose F1 theo lớp (IoU ≥ 0.50)", fontweight="bold")
ax2.legend(loc="lower right")
for i, (sf, lf) in enumerate(zip(df_cls["Strict F1 (%)"], df_cls["Loose F1 (%)"])):
    ax2.text(lf + 0.4, i + h/2, f"gap={lf - sf:.1f}", va="center", fontsize=8, color="#4c1d95")

fig.suptitle(f"{rep['meta']['label']} — Hiệu năng theo từng lớp DocLayNet TEST", fontweight="bold", fontsize=13)
plt.tight_layout()
plt.show()"""
        )
    )

    # 2-stage Error Analysis + Multi-IoU + Confusion Matrix
    cells.append(
        md_cell(
            """## 6. Phân tích lỗi 2 giai đoạn (Detection → Classification, Tách / Gộp & Confusion Matrix)"""
        )
    )

    cells.append(
        code_cell(
            """# 6.1 Bảng tóm tắt đa ngưỡng IoU (0.50, 0.75, 0.95)
mi_df = pd.DataFrame(et["multi_iou"])
mi_df.columns = [
    "IoU ≥", "Det-P", "Det-R", "Det-F1", "Cls-Acc", "E2E-P", "E2E-R", "E2E-F1",
    "Lệch", "BịTách", "BịGộp", "BỏSót", "Thừa (BG)", "Hoàn hảo (%)"
]
display(Markdown("### Bảng 6.1 — Tóm tắt phân tích lỗi đa ngưỡng IoU"))
display(mi_df.style.format({
    "IoU ≥": "{:.2f}", "Det-P": "{:.3f}", "Det-R": "{:.3f}", "Det-F1": "{:.3f}",
    "Cls-Acc": "{:.3f}", "E2E-P": "{:.3f}", "E2E-R": "{:.3f}", "E2E-F1": "{:.3f}",
    "Lệch": "{:,}", "BịTách": "{:,}", "BịGộp": "{:,}", "BỏSót": "{:,}",
    "Thừa (BG)": "{:,}", "Hoàn hảo (%)": "{:.2f}%",
}).hide(axis="index"))

# 6.2 Bảng A (Số phận GT tại IoU >= 0.95) và Bảng B (Nguồn gốc Pred)
ea = et["error_analysis_95"]
df_ta = pd.DataFrame(ea["table_a"])
df_tb = pd.DataFrame(ea["table_b"])
display(Markdown("### Bảng 6.2 — Số phận GT theo lớp tại ngưỡng khắt khe IoU ≥ 0.95 (Bảng A)"))
display(df_ta.style.format({
    "gt": "{:,}", "correct": "{:,}", "cls_wrong": "{:,}", "loc": "{:,}", "both": "{:,}",
    "split": "{:,}", "merged": "{:,}", "complex": "{:,}", "missed": "{:,}",
    "split_fragments": "{:,}", "det_recall": "{:.3f}", "cls_accuracy": "{:.3f}", "e2e_recall": "{:.3f}"
}).hide(axis="index"))

# 6.3 Top tổ hợp gộp & Top cặp nhầm nhãn
col_mc = pd.DataFrame(ea["merge_combos"], columns=["Tổ hợp lớp bị gộp (IoU ≥ 0.95)", "Số box gộp"])
col_cw = pd.DataFrame(ea["top_confused_pairs"], columns=["GT", "Pred", "Số lượng"])
display(Markdown("### Bảng 6.3 — Top tổ hợp lớp bị gộp & Top cặp nhầm nhãn nhiều nhất"))
display(col_mc.head(8).style.format({"Số box gộp": "{:,}"}).hide(axis="index"))
display(col_cw.head(10).style.format({"Số lượng": "{:,}"}).hide(axis="index"))"""
        )
    )

    # Visualization of GT Fates + Confusion Matrix Heatmap
    cells.append(
        code_cell(
            """fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8), gridspec_kw={"width_ratios": [1.15, 1.0]})

# Stacked horizontal bar of GT fates (IoU >= 0.95)
ta_cls = df_ta[df_ta["class"] != "TỔNG"].copy()
fates = [
    ("correct", "Đúng", "#10b981"),
    ("cls_wrong", "Sai nhãn", "#f59e0b"),
    ("loc", "Lệch biên", "#3b82f6"),
    ("both", "Lệch+Sai", "#6366f1"),
    ("split", "Bị tách", "#ec4899"),
    ("merged", "Bị gộp", "#ef4444"),
    ("complex", "Phức tạp", "#8b5cf6"),
    ("missed", "Bỏ sót", "#64748b"),
]
y = np.arange(len(ta_cls))
left = np.zeros(len(ta_cls))
for col, label, color in fates:
    pct = ta_cls[col].values / ta_cls["gt"].values * 100.0
    ax1.barh(y, pct, left=left, label=label, color=color, height=0.68)
    left += pct
ax1.set_yticks(y)
ax1.set_yticklabels(ta_cls["class"])
ax1.invert_yaxis()
ax1.set_xlim(0, 100)
ax1.set_xlabel("Tỷ lệ trên tổng GT của lớp (%)")
ax1.set_title("Phân bố số phận GT theo lớp (IoU ≥ 0.95)", fontweight="bold")
ax1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=4, fontsize=8.5)

# Confusion matrix heatmap (row-normalized on Det-TP + BG)
row_names = list(ea["confusion_rows"].keys())
mat = np.array([ea["confusion_rows"][k] for k in row_names], dtype=float)
row_sums = mat.sum(axis=1, keepdims=True)
mat_norm = np.divide(mat, np.maximum(row_sums, 1.0)) * 100.0

im = ax2.imshow(mat_norm, cmap="Blues", vmin=0, vmax=100, aspect="auto")
short_labels = [n[:10] for n in row_names]
ax2.set_xticks(range(len(short_labels)))
ax2.set_xticklabels(short_labels, rotation=45, ha="right", fontsize=8)
ax2.set_yticks(range(len(short_labels)))
ax2.set_yticklabels(short_labels, fontsize=8)
for i in range(mat_norm.shape[0]):
    for j in range(mat_norm.shape[1]):
        val = mat_norm[i, j]
        if val >= 1.5:
            ax2.text(j, i, f"{val:.0f}", ha="center", va="center",
                     color="white" if val > 55 else "#0f172a", fontsize=7)
ax2.set_title("Confusion Matrix chuẩn hóa theo hàng (% — IoU ≥ 0.95)", fontweight="bold")
ax2.set_xlabel("Predicted")
ax2.set_ylabel("Ground Truth")
plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

plt.tight_layout()
plt.show()"""
        )
    )

    # Localization reference scale (jitter_ceiling & equivalent_jitter_px)
    cells.append(
        md_cell(
            """## 7. Thang đo tham chiếu độ khít biên (`jitter_ceiling` & `equivalent_jitter_px` ở IoU ≥ 0.95)

Đánh giá trực tiếp sai lệch từng cạnh theo đơn vị **pixel** trên các cặp box đã khớp (IoU ≥ 0.50), đối chiếu với trần lý thuyết nếu GT bị nhiễu ngẫu nhiên ±1, ±2, ±3, ±5 px mỗi cạnh."""
        )
    )

    cells.append(
        code_cell(
            """lr_df = pd.DataFrame(et["loc_reference"])
show_cols = [
    "class", "pairs", "tolerance_px", "edge_err_median_px", "edge_err_p90_px",
    "le_1px_pct", "le_2px_pct", "pass_95_pct", "ceil_1px_pct", "ceil_2px_pct",
    "ceil_3px_pct", "ceil_5px_pct", "equiv_jitter_str"
]
lr_view = lr_df[show_cols].copy()
lr_view.columns = [
    "Lớp GT", "#Cặp", "Dung sai (px)", "Lệch biên Med (px)", "P90 (px)",
    "≤1px (%)", "≤2px (%)", "Đạt ≥0.95 (%)", "Trần ±1px (%)", "Trần ±2px (%)",
    "Trần ±3px (%)", "Trần ±5px (%)", "Tương đương"
]
display(lr_view.style.format({
    "#Cặp": "{:,}", "Dung sai (px)": "{:.2f}", "Lệch biên Med (px)": "{:.2f}",
    "P90 (px)": "{:.1f}", "≤1px (%)": "{:.1f}", "≤2px (%)": "{:.1f}",
    "Đạt ≥0.95 (%)": "{:.1f}", "Trần ±1px (%)": "{:.1f}", "Trần ±2px (%)": "{:.1f}",
    "Trần ±3px (%)": "{:.1f}", "Trần ±5px (%)": "{:.1f}",
}).hide(axis="index"))

lr_cls = lr_df[lr_df["class"] != "TỔNG"]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 4.8))
x = np.arange(len(lr_cls))
w = 0.28

ax1.bar(x - w, lr_cls["pass_95_pct"], w, label=f"{rep['meta']['short']} (Đạt ≥0.95)", color=rep["meta"]["color"])
ax1.bar(x, lr_cls["ceil_1px_pct"], w, label="Trần ±1 px", color="#10b981", alpha=0.8)
ax1.bar(x + w, lr_cls["ceil_2px_pct"], w, label="Trần ±2 px", color="#f59e0b", alpha=0.8)
ax1.set_xticks(x)
ax1.set_xticklabels(lr_cls["class"], rotation=32, ha="right", fontsize=8.5)
ax1.set_ylabel("Tỷ lệ đạt IoU ≥ 0.95 (%)")
ax1.set_ylim(0, 108)
ax1.set_title("Độ khít thực tế so với Trần nhiễu ±1px / ±2px", fontweight="bold")
ax1.legend(loc="lower right", fontsize=8.5)

ax2.barh(x, lr_cls["edge_err_median_px"], height=0.55, color=rep["meta"]["color"], alpha=0.85, label="Median edge error (px)")
ax2.scatter(lr_cls["tolerance_px"], x, color="#ef4444", zorder=5, s=45, label="Dung sai cạnh IoU 0.95 (px)")
ax2.set_yticks(x)
ax2.set_yticklabels(lr_cls["class"], fontsize=8.5)
ax2.invert_yaxis()
ax2.set_xlabel("Pixel (px)")
ax2.set_title("Lệch biên trung vị vs Dung sai cạnh (IoU ≥ 0.95)", fontweight="bold")
ax2.legend(loc="lower right", fontsize=8.5)

plt.tight_layout()
plt.show()"""
        )
    )

    # Insights markdown
    cells.append(md_cell(f"## 8. Kết luận & Nhận xét chuyên sâu\n\n{spec['insights']}"))

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12.0",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    for method in METHOD_SPECS:
        nb = build_single_method_notebook(method)
        out_path = ROOT_DIR / "methods" / method / "notebooks" / f"{method}_report.ipynb"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
