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
        "Samples": c["samples_seen"] if c["samples_seen"] >= 0 else "post-hoc",
        "mAP (%)": cm["mAP"] * 100,
        "AP50 (%)": cm["AP50"] * 100,
        "AP75 (%)": cm["AP75"] * 100,
        "AP95 (%)": cm["AP95"] * 100,
        "Strict F1 (%)": cm["strict_micro_f1"] * 100,
        "Merge (%) ↓": cm["merge_gt_rate"] * 100,
        "Perfect Page (%)": cm["perfect_page_rate"] * 100,
    })

val_df = pd.DataFrame(val_rows)
display(Markdown("### Bảng 3.1 — Kết quả chọn checkpoint & hậu xử lý trên Valid (300 trang)"))
display(val_df.style.format({
    "mAP (%)": "{:.2f}", "AP50 (%)": "{:.2f}", "AP75 (%)": "{:.2f}",
    "AP95 (%)": "{:.2f}", "Strict F1 (%)": "{:.2f}", "Merge (%) ↓": "{:.2f}",
    "Perfect Page (%)": "{:.2f}",
}).hide(axis="index"))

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
    plt.show()"""
        )
    )

    # Extra ablation cell for Method 16 (raw vs NMS on test)
    if method == "method16":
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
        ab_rows.append({"Tiêu chí": label, "M16 Raw (không NMS)": v0, "M16 + NMS 0.5": v1, "Δ (NMS - Raw)": v1 - v0})
    display(Markdown("### Bảng 3.2 — Ablation trên Full TEST (4,999 trang): Tác động của Post-hoc NMS"))
    display(pd.DataFrame(ab_rows).style.format({
        "M16 Raw (không NMS)": "{:.2f}", "M16 + NMS 0.5": "{:.2f}", "Δ (NMS - Raw)": "{:+.2f}"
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
    ("Runtime", "Median s/page (↓)", bt["runtime"]["median_s"], et["runtime"]["median_s"], True),
    ("Runtime", "P95 s/page (↓)", bt["runtime"]["p95_s"], et["runtime"]["p95_s"], True),
    ("Runtime", "FPS (mean)", bj["fps"], tj["fps"], False),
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
ax1.set_xlim(65, 102)
ax1.set_xlabel("COCO AP@[.5:.95] (%)")
ax1.set_title("So sánh AP theo lớp (Full score ≥ 0.001)", fontweight="bold")
ax1.legend(loc="lower right")
for i, (ap, dap) in enumerate(zip(df_cls["AP (%)"], df_cls["ΔAP"])):
    ax1.text(ap + 0.4, i + h/2, f"{ap:.1f} ({dap:+.1f})", va="center", fontsize=8)

ax2.barh(y - h/2, df_cls["Strict F1 (%)"], h, label="Strict F1 (Vị trí + Nhãn)", color="#10b981")
ax2.barh(y + h/2, df_cls["Loose F1 (%)"], h, label="Loose F1 (Chỉ vị trí)", color="#8b5cf6")
ax2.set_xlim(65, 102)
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
