"""Publication-quality architecture diagrams for Methods 15-19 (Single-Page DINO).

Each function renders a crisp, color-coded pipeline diagram matching the exact
PyTorch implementation in `methods/method15..19/models/*.py`.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch


# Consistent color palette across all 5 architecture diagrams
PALETTE = {
    "input":   ("#f1f5f9", "#475569", "#0f172a"),  # Slate light: inputs
    "base":    ("#e0f2fe", "#0284c7", "#0c4a6e"),  # Sky: frozen/pretrained DINO+M2Doc
    "new":     ("#dbeafe", "#2563eb", "#1e3a8a"),  # Blue: new trainable module
    "accent":  ("#dcfce7", "#059669", "#064e3b"),  # Emerald: key innovation / fusion
    "loss":    ("#fef3c7", "#d97706", "#78350f"),  # Amber: training-only auxiliary loss
    "post":    ("#f3e8ff", "#7c3aed", "#4c1d95"),  # Purple: inference post-processing
    "output":  ("#fee2e2", "#dc2626", "#7f1d1d"),  # Red light: final output
}


def _box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    style: str = "base",
    title_fs: float = 9.0,
    sub_fs: float = 7.6,
    lw: float = 1.6,
    ls: str = "-",
) -> None:
    fc, ec, tc = PALETTE[style]
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=3,
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(
            x + w / 2,
            y + h * 0.66,
            title,
            ha="center",
            va="center",
            fontsize=title_fs,
            fontweight="bold",
            color=tc,
            zorder=4,
        )
        ax.text(
            x + w / 2,
            y + h * 0.28,
            subtitle,
            ha="center",
            va="center",
            fontsize=sub_fs,
            color="#334155",
            zorder=4,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_fs,
            fontweight="bold",
            color=tc,
            zorder=4,
        )


def _arrow(
    ax,
    p1: tuple[float, float],
    p2: tuple[float, float],
    color: str = "#334155",
    lw: float = 1.5,
    ls: str = "-",
    rad: float = 0.0,
    label: str = "",
    label_pos: tuple[float, float] | None = None,
    label_fs: float = 7.4,
) -> None:
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>,head_length=6,head_width=3.5",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=2,
    )
    ax.add_patch(arr)
    if label:
        lx, ly = label_pos if label_pos else ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2 + 0.14)
        ax.text(
            lx,
            ly,
            label,
            ha="center",
            va="center",
            fontsize=label_fs,
            color=color,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85),
            zorder=5,
        )


def _legend(ax, items: list[tuple[str, str]]) -> None:
    handles = [
        Patch(facecolor=PALETTE[k][0], edgecolor=PALETTE[k][1], linewidth=1.4, label=lbl)
        for k, lbl in items
    ]
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=len(items),
        frameon=False,
        fontsize=8.3,
    )


def _init_canvas(title: str, subtitle: str, figsize=(15.0, 6.2), xlim=(0, 16), ylim=(0, 7.2)):
    fig, ax = plt.subplots(figsize=figsize, dpi=140)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    ax.text(
        (xlim[0] + xlim[1]) / 2,
        ylim[1] - 0.25,
        title,
        ha="center",
        va="top",
        fontsize=13.0,
        fontweight="bold",
        color="#0f172a",
    )
    ax.text(
        (xlim[0] + xlim[1]) / 2,
        ylim[1] - 0.65,
        subtitle,
        ha="center",
        va="top",
        fontsize=9.0,
        color="#475569",
    )
    return fig, ax


def draw_method15_arch():
    fig, ax = _init_canvas(
        "Method 15 — Relation-DINO: Kiến Trúc Progressive 2D Geometric Relation Self-Attention",
        "Thuần đơn trang (Single-Page) | Chèn 2D Geometric Bias [B·H, N, N] khởi tạo 0 vào 6 tầng DINO Decoder Self-Attention",
    )

    # Top main pipeline
    _box(ax, 0.3, 4.3, 2.2, 1.35, "Đầu vào đơn trang", "Ảnh RGB (1025px)\n+ mBERT Chargrid (64-ch)", "input")
    _box(ax, 2.95, 4.3, 2.5, 1.35, "ResNet-50 + Early Fusion", "Backbone đóng băng\n+ Neck 4 tầng (P3–P6, 256d)", "base")
    _box(ax, 5.9, 4.3, 2.35, 1.35, "DINO Encoder (6L)", "Deformable Attention\n+ Top-900 Mixed Queries", "base")

    # Decoder container
    dec_bg = FancyBboxPatch(
        (8.65, 1.05), 4.85, 4.85,
        boxstyle="round,pad=0.05,rounding_size=0.14",
        facecolor="#f8fafc", edgecolor="#2563eb", linewidth=1.8, linestyle="--", zorder=1
    )
    ax.add_patch(dec_bg)
    ax.text(11.07, 5.72, "Relation-Aware DINO Decoder (×6 tầng, l = 1..6)", ha="center", va="center",
            fontsize=9.2, fontweight="bold", color="#1e3a8a", zorder=4)

    _box(ax, 8.95, 4.35, 4.25, 1.05, "Multi-Head Self-Attention + 2D Relation Bias",
         "Attn = Softmax(QKᵀ/√d + Mask_CDN + γ · Bias_2D)", "accent")
    _box(ax, 8.95, 2.95, 4.25, 0.95, "Deformable Cross-Attention + FFN",
         "Truy vấn 4 tầng memory + Cập nhật Reference Boxes b^(l)", "base")
    _box(ax, 8.95, 1.30, 4.25, 1.15, "GeometricRelationBias2D (Zero-Init MLP)",
         "8D Pairwise Geo [B,N,N,8] → Linear(8→64)→LN→ReLU→Linear(64→8H)\nGradient Checkpointing | Step-0 Bias = 0", "new")

    # Output
    _box(ax, 13.9, 3.6, 1.85, 1.7, "Late-Fusion\n& BBox Head", "11 lớp DocLayNet\n(Suy luận thô,\nkhông hậu xử lý)", "output")

    # 8D descriptor callout box on bottom-left
    _box(ax, 0.3, 1.25, 7.95, 2.1, "8 Đặc Trưng Hình Học Cặp (b_i, b_j) Tính Trực Tiếp Từ Reference Boxes [B, N, 4]",
         "• (0–1) Độ lệch có dấu chuẩn hóa:  dx/w_i , dy/h_i  (clamped [-5, 5]/5)\n"
         "• (2–3) Log khoảng cách tương đối: log(|dx|/w_i + 1) , log(|dy|/h_i + 1)\n"
         "• (4–5) Tỷ lệ kích thước log-scale: log(w_j / w_i) , log(h_j / h_i)\n"
         "• (6–7) Chồng lấp & Bao hàm:       IoU(b_i, b_j)  và  Contain(b_i, b_j) = Inter / Area(b_i)",
         "new", title_fs=8.8, sub_fs=7.6)

    # Arrows
    _arrow(ax, (2.5, 4.98), (2.95, 4.98))
    _arrow(ax, (5.45, 4.98), (5.9, 4.98))
    _arrow(ax, (8.25, 4.98), (8.95, 4.88), label="900 Queries", label_pos=(8.55, 5.25))
    _arrow(ax, (11.07, 4.35), (11.07, 3.90))
    _arrow(ax, (11.07, 2.45), (11.07, 2.95), color="#2563eb", lw=0.0)  # placeholder
    # Ref boxes -> GeoBias -> Self-Attn
    _arrow(ax, (9.4, 2.95), (9.4, 2.45), color="#2563eb", label="ref_boxes b^(l)", label_pos=(9.98, 2.70))
    _arrow(ax, (12.6, 2.45), (12.6, 4.35), color="#059669", rad=-0.22, label="+Bias [B·H,N,N]", label_pos=(12.9, 3.45))
    _arrow(ax, (13.2, 3.45), (13.9, 4.45), color="#0f172a")
    _arrow(ax, (8.25, 2.0), (8.95, 1.88), color="#2563eb", ls="--")

    _legend(ax, [
        ("input", "Đầu vào"),
        ("base", "DINO+M2Doc Pretrained"),
        ("new", "Module mới (Zero-Init)"),
        ("accent", "Tích hợp Attention Bias"),
        ("output", "Đầu ra 11 lớp"),
    ])
    plt.tight_layout()
    return fig


def draw_method16_arch():
    fig, ax = _init_canvas(
        "Method 16 — Align-DINO: Kiến Trúc Huấn Luyện Chất Lượng Cao (0 ms Overhead Kiến Trúc)",
        "Giữ nguyên 100% kiến trúc DINO+M2Doc | Cải tiến 3 hàm mất mát + Bắt buộc Post-hoc Class-Wise NMS (IoU 0.5) lúc suy luận",
    )

    # Top inference path (exact DINO+M2Doc)
    _box(ax, 0.3, 4.45, 2.1, 1.3, "Đầu vào đơn trang", "Ảnh RGB (1025px)\n+ mBERT Chargrid", "input")
    _box(ax, 2.8, 4.45, 2.55, 1.3, "ResNet-50 + 4-Scale Neck", "Backbone đóng băng\nP3–P6 (256-d)", "base")
    _box(ax, 5.75, 4.45, 3.25, 1.3, "DINO Encoder + Decoder (6L + 6L)", "Không thêm tham số kiến trúc\n(0 ms overhead khi inference)", "base")
    _box(ax, 9.4, 4.45, 2.5, 1.3, "Cls / BBox Head\n(900 Queries)", "Logits [B, 900, 11]\nBoxes [B, 900, 4]", "base")
    _box(ax, 12.3, 4.45, 1.8, 1.3, "Class-Wise NMS", "IoU = 0.50\n(Chọn trên Valid)", "post")
    _box(ax, 14.45, 4.45, 1.3, 1.3, "Đầu ra\n11 lớp", "Merge ↓\n3.21%", "output")

    # Training-only container at bottom
    tr_bg = FancyBboxPatch(
        (0.3, 0.95), 15.45, 2.8,
        boxstyle="round,pad=0.04,rounding_size=0.12",
        facecolor="#fffbeb", edgecolor="#d97706", linewidth=1.7, linestyle="--", zorder=1
    )
    ax.add_patch(tr_bg)
    ax.text(8.0, 3.53, "CHỈ CHẠY KHI HUẤN LUYỆN — 3 Mục Tiêu Tối Ưu Mới Bổ Sung Vào DINO Loss",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color="#92400e", zorder=4)

    _box(ax, 0.65, 1.25, 4.65, 1.95, "1. IoU-Aware Varifocal Loss (×0.50)",
         "• Thay nhãn cứng 1.0 bằng IoU thực của box\n"
         "• Pos weight = IoU ; Neg weight = α·p^γ (0.75, 2.0)\n"
         "• Đồng bộ điểm tin cậy (cls_score) với độ khít box", "loss")

    _box(ax, 5.65, 1.25, 4.7, 1.95, "2. Hybrid One-to-Many Matching (k=4)",
         "• Giám sát đồng thời top-4 queries gần nhất (IoU>0.25)\n"
         "• loss_o2m_cls (×0.35) + loss_o2m_bbox L1 (×1.0)\n"
         "• Tăng mật độ gradient cho lớp nhỏ/hiếm → Recall ↑", "loss")

    _box(ax, 10.7, 1.25, 4.75, 1.95, "3. Merge / Split Trap Suppression",
         "• Tổng hợp bẫy Gộp (union 2 GT kề nhau)\n"
         "• Tổng hợp bẫy Tách (cắt đôi GT theo chiều dọc)\n"
         "• Phạt nặng query dự đoán trùng bẫy → Merge ↓ thấp nhất", "loss")

    # Arrows
    _arrow(ax, (2.4, 5.1), (2.8, 5.1))
    _arrow(ax, (5.35, 5.1), (5.75, 5.1))
    _arrow(ax, (9.0, 5.1), (9.4, 5.1))
    _arrow(ax, (11.9, 5.1), (12.3, 5.1), color="#7c3aed", label="Bắt buộc", label_pos=(12.1, 5.45))
    _arrow(ax, (14.1, 5.1), (14.45, 5.1))

    # Down arrows from Head to 3 training losses
    _arrow(ax, (10.2, 4.45), (3.0, 3.2), color="#d97706", ls="--")
    _arrow(ax, (10.65, 4.45), (8.0, 3.2), color="#d97706", ls="--")
    _arrow(ax, (11.1, 4.45), (13.0, 3.2), color="#d97706", ls="--")

    _legend(ax, [
        ("input", "Đầu vào"),
        ("base", "DINO+M2Doc (0 ms overhead)"),
        ("loss", "Hàm mất mát mới (Chỉ lúc Train)"),
        ("post", "Hậu xử lý NMS (Lúc Inference)"),
        ("output", "Đầu ra 11 lớp"),
    ])
    plt.tight_layout()
    return fig


def draw_method17_arch():
    fig, ax = _init_canvas(
        "Method 17 — TypoOCR-DINO: Typography Grid Sidecar + OCR-Guided Queries + Cell-Snap",
        "Thuần đơn trang | Khai thác sâu metadata `pdf_cells` ở cả 3 tầng: Feature Neck, Decoder Queries và Boundary Alignment",
    )

    # Top main visual stream
    _box(ax, 0.3, 4.6, 2.0, 1.25, "Ảnh trang PDF", "RGB (1025px)\n+ mBERT Chargrid", "input")
    _box(ax, 2.65, 4.6, 2.35, 1.25, "ResNet-50 + Neck", "4 tầng đặc trưng\nP3–P6 (256-d)", "base")
    _box(ax, 5.4, 4.6, 2.45, 1.25, "Zero-Gated Fusion\n& DINO Encoder", "feat_l + gate_l · typo_l\n(gate init = 0)", "accent")
    _box(ax, 8.25, 4.6, 2.7, 1.25, "Pre-Decoder +\nDINO Decoder (6L)", "836 Enc Queries +\n≤64 OCR Queries", "accent")
    _box(ax, 11.35, 4.6, 2.0, 1.25, "Cls / BBox Head", "Dự đoán 11 lớp\n(Raw boxes)", "base")
    _box(ax, 13.7, 4.6, 2.05, 1.25, "Cell-Snap\n(Inference)", "Kéo biên lớp chữ\nkhớp bao lồi pdf_cells\n→ AP95 84.19%", "post")

    # Bottom PDF-cells stream (3 innovations)
    _box(ax, 0.3, 1.2, 2.0, 2.4, "PDF Text Cells\n(Đơn trang)", "Tọa độ ô chữ,\ncỡ chữ, mật độ,\nlề & khoảng dòng", "input")

    _box(ax, 2.75, 1.2, 3.65, 2.4, "1. TypographyGridSidecarCNN",
         "• 8 kênh: cỡ chữ tương đối, mật độ ký tự,\n"
         "  tỷ lệ khung, vị trí Y, lề trái, căn giữa,\n"
         "  khoảng dòng, mask chữ\n"
         "• Stem(8→64→256) + 4 Level Convs (GN+SiLU)", "new")

    _box(ax, 6.85, 1.2, 3.7, 2.4, "2. OCR-Cluster Query Injection",
         "• Gom cụm dòng `pdf_cells` nội trang\n"
         "• Sinh tối đa K = 64 đề xuất vùng chữ\n"
         "• Thay thế 64 encoder queries tin cậy thấp\n"
         "  kèm `ocr_query_embed` học được", "new")

    _box(ax, 11.0, 1.2, 4.75, 2.4, "3. Cell-Snapped Boundary Loss (Train)",
         "• Chỉ áp dụng cho các lớp chứa chữ (score ≥ 0.25)\n"
         "• Tìm tập `pdf_cells` nằm trong box (IoA ≥ 0.55)\n"
         "• Smooth-L1 (β=0.02) kéo box pred về bao lồi ô chữ\n"
         "• Đồng bộ trực tiếp với bước `--cell-snap` lúc suy luận", "loss")

    # Arrows main stream
    _arrow(ax, (2.3, 5.22), (2.65, 5.22))
    _arrow(ax, (5.0, 5.22), (5.4, 5.22))
    _arrow(ax, (7.85, 5.22), (8.25, 5.22))
    _arrow(ax, (10.95, 5.22), (11.35, 5.22))
    _arrow(ax, (13.35, 5.22), (13.7, 5.22), color="#7c3aed", label="--cell-snap", label_pos=(13.52, 5.62))

    # Arrows PDF cells -> 3 modules -> top stream
    _arrow(ax, (2.3, 2.4), (2.75, 2.4), color="#2563eb")
    _arrow(ax, (1.3, 1.2), (8.7, 1.2), color="#2563eb", rad=0.10)
    _arrow(ax, (4.6, 3.6), (6.4, 4.6), color="#059669", label="+typo_gate·Δ", label_pos=(5.1, 4.18))
    _arrow(ax, (8.7, 3.6), (9.5, 4.6), color="#059669", label="≤64 Ref Boxes", label_pos=(9.65, 4.12))
    _arrow(ax, (12.35, 4.6), (12.35, 3.6), color="#d97706", ls="--", label="Train Loss", label_pos=(12.95, 4.1))
    _arrow(ax, (14.7, 3.6), (14.7, 4.6), color="#7c3aed", ls=":", label="pdf_cells", label_pos=(15.22, 4.1))

    _legend(ax, [
        ("input", "Đầu vào (Ảnh + pdf_cells)"),
        ("base", "DINO+M2Doc Pretrained"),
        ("new", "Sidecar & OCR Queries"),
        ("accent", "Điểm hòa trộn (Zero-Gate)"),
        ("loss", "Cell-Snap Loss (Train)"),
        ("post", "Cell-Snap (Inference)"),
    ])
    plt.tight_layout()
    return fig


def draw_method18_arch():
    fig, ax = _init_canvas(
        "Method 18 — HiRes5S-DINO (`resnet50_p2dec`): 5-Scale P2 Stride-4 Decoder Cross-Attention",
        "Giải quyết điểm nghẽn độ phân giải chữ mảnh mà vẫn vừa GPU 8 GB VRAM | Phẫu thuật trọng số 4→5 tầng",
    )

    # Input & Backbone
    _box(ax, 0.3, 3.55, 1.9, 1.4, "Đầu vào", "Ảnh RGB (1025px)\n+ mBERT Chargrid", "input")
    _box(ax, 2.55, 3.55, 2.35, 1.4, "ResNet-50 + Early", "Trích xuất 4 stage:\nC2(s4), C3(s8),\nC4(s16), C5(s32)", "base")
    _box(ax, 5.25, 3.55, 2.15, 1.4, "ChannelMapper\n(num_outs = 5)", "Sinh 5 tầng 256-d:\nP2(s4) + P3–P6", "new")

    # Split paths: Top = P2 high-res shortcut, Bottom = P3-P6 Encoder
    _box(ax, 7.85, 4.75, 3.1, 1.2, "Nhánh Cao Phân Giải P2 (Stride 4)",
         "Flatten P2 → [B, H2·W2, 256]\nBỎ QUA Encoder (tránh OOM 8 GB VRAM)", "accent")

    _box(ax, 7.85, 2.45, 3.1, 1.25, "DINO Encoder 4 Tầng (Pretrained)",
         "Chỉ xử lý P3–P6 (stride 8, 16, 32, 64)\nGiữ 100% trọng số pretrained + Top-900 Queries", "base")

    # 5-Scale Decoder
    _box(ax, 11.4, 3.35, 2.5, 1.95, "5-Scale DINO Decoder\n(Cross-Attention)",
         "Concat [P2_flat, Mem_P3..6]\n5-Level Deformable Attn\n(P2 init logit offset = -4.0)", "accent")

    _box(ax, 14.25, 3.6, 1.5, 1.45, "BBox Head\n11 lớp", "mAP 85.01%\nStrict F1\n89.97%", "output")

    # Weight surgery box at bottom
    _box(ax, 0.3, 1.0, 15.45, 1.15, "Thuật Toán Phẫu Thuật Trọng Số 4 → 5 Tầng (`transfer_4scale_to_5scale_state_dict`)",
         "• Dịch toàn bộ `neck.convs.{0..2}` → `{1..3}` và `level_embed[0..3]` → `[1..4]` (bảo toàn 100% tri thức pretrained `dino_m2doc_r50.pth`)\n"
         "• Mở rộng `sampling_offsets` & `attention_weights` của Decoder Cross-Attention từ 4→5 tầng; đặt bias P2 = −4.0 (trọng số softmax ban đầu ≈ 2% để tránh sốc gradient)",
         "new", title_fs=8.8, sub_fs=7.6)

    # Arrows
    _arrow(ax, (2.2, 4.25), (2.55, 4.25))
    _arrow(ax, (4.9, 4.25), (5.25, 4.25))
    _arrow(ax, (7.4, 4.65), (7.85, 5.35), color="#059669", label="P2 (s4)", label_pos=(7.45, 5.2))
    _arrow(ax, (7.4, 3.95), (7.85, 3.1), color="#0284c7", label="P3–P6", label_pos=(7.42, 3.25))
    _arrow(ax, (10.95, 5.35), (11.4, 4.75), color="#059669")
    _arrow(ax, (10.95, 3.1), (11.4, 3.85), color="#0284c7")
    _arrow(ax, (13.9, 4.32), (14.25, 4.32))

    _legend(ax, [
        ("input", "Đầu vào"),
        ("base", "Nhánh 4 tầng Pretrained (P3–P6)"),
        ("new", "5-Scale Neck & Weight Surgery"),
        ("accent", "Nhánh P2 Stride-4 & 5-Scale Decoder"),
        ("output", "Đầu ra 11 lớp (Thô)"),
    ])
    plt.tight_layout()
    return fig


def draw_method19_arch():
    fig, ax = _init_canvas(
        "Method 19 — StructRel-DINO: Kiến Trúc Đa Nhiệm (Layout Detection + Intra-Page Structural Relations)",
        "Thuần đơn trang | Học đồng thời 11 lớp Layout & 4 quan hệ cấu trúc nội trang (0 ms overhead ở đầu phụ khi inference)",
    )

    # Main detection path
    _box(ax, 0.3, 4.5, 2.05, 1.3, "Đầu vào đơn trang", "Ảnh RGB (1025px)\n+ mBERT Chargrid", "input")
    _box(ax, 2.7, 4.5, 2.4, 1.3, "ResNet-50 + Neck", "Backbone đóng băng\n4 tầng P3–P6 (256-d)", "base")
    _box(ax, 5.45, 4.5, 3.45, 1.3, "DINO Encoder + Relation Decoder", "6L Enc + 6L Dec\n(Kèm 2D Geo Bias từ M15)", "accent")
    _box(ax, 9.3, 4.5, 2.8, 1.3, "Nhiệm vụ 1 (Chính):\nLayout Detection Head", "900 Queries [B, 900, 256]\n→ 11 lớp DocLayNet + BBox", "base")
    _box(ax, 12.55, 4.5, 3.2, 1.3, "Đầu ra Inference (Suy luận)", "Cls-Accuracy: 96.62% (#1)\nStrict Macro F1: 88.30% (#1)\n(Tắt đầu phụ → 0 ms overhead)", "output")

    # Bottom Auxiliary Multi-Task Relation Head (Training only)
    aux_bg = FancyBboxPatch(
        (0.3, 0.95), 15.45, 2.85,
        boxstyle="round,pad=0.04,rounding_size=0.12",
        facecolor="#fffbeb", edgecolor="#d97706", linewidth=1.7, linestyle="--", zorder=1
    )
    ax.add_patch(aux_bg)
    ax.text(8.0, 3.58, "NHIỆM VỤ PHỤ KHI HUẤN LUYỆN — `IntraPageStructRelationHead` (rel_loss_weight = 0.5)",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color="#92400e", zorder=4)

    _box(ax, 0.65, 1.25, 3.5, 1.95, "1. Khớp GT → Decoder Queries",
         "• Chọn query có IoU cao nhất\n  cho mỗi GT trên trang → [G, 256]\n"
         "• Chiếu `src_proj` (128d) &\n  `dst_proj` (128d) cho mọi cặp (i, j)", "new")

    _box(ax, 4.55, 1.25, 4.0, 1.95, "2. Pairwise Structural Classifier",
         "• Ghép [h_src (128), h_dst (128), geo_8D]\n  → Tensor cặp [G, G, 264]\n"
         "• MLP: 264 → 128 → LN → SiLU → Drop\n  → Linear(128 → 4 lớp quan hệ)", "loss")

    _box(ax, 8.95, 1.25, 6.45, 1.95, "3. 4 Quan Hệ Cấu Trúc Tự Suy Từ GT Đơn Trang (Không Cần Nhãn Thêm)",
         "• (0) No-Relation       (weight = 0.15)  — Không có liên kết trực tiếp\n"
         "• (1) Caption-Of        (weight = 2.50)  — Caption → Picture / Table gần nhất\n"
         "• (2) Section-Parent    (weight = 2.00)  — Title / Section-header → Text / List cùng cột\n"
         "• (3) Reading-Next      (weight = 1.50)  — Khối đọc kế tiếp cùng cột (top-down)", "loss")

    # Arrows
    _arrow(ax, (2.35, 5.15), (2.7, 5.15))
    _arrow(ax, (5.1, 5.15), (5.45, 5.15))
    _arrow(ax, (8.9, 5.15), (9.3, 5.15))
    _arrow(ax, (12.1, 5.15), (12.55, 5.15))

    # Branch from Decoder Queries to Aux Head
    _arrow(ax, (7.15, 4.5), (2.4, 3.2), color="#d97706", ls="--", label="Decoder Queries [B,900,256]", label_pos=(4.2, 4.05))
    _arrow(ax, (4.15, 2.22), (4.55, 2.22), color="#d97706")
    _arrow(ax, (8.55, 2.22), (8.95, 2.22), color="#d97706", label="CE Loss", label_pos=(8.75, 2.55))

    _legend(ax, [
        ("input", "Đầu vào"),
        ("base", "DINO+M2Doc Pretrained"),
        ("accent", "2D Geo Bias Decoder"),
        ("new", "Query Matching"),
        ("loss", "Đầu quan hệ cấu trúc (Chỉ lúc Train)"),
        ("output", "Đầu ra Inference"),
    ])
    plt.tight_layout()
    return fig


DRAWERS = {
    "method15": draw_method15_arch,
    "method16": draw_method16_arch,
    "method17": draw_method17_arch,
    "method18": draw_method18_arch,
    "method19": draw_method19_arch,
}


def draw_architecture(method: str):
    if method not in DRAWERS:
        raise ValueError(f"Unsupported method for architecture diagram: {method}")
    return DRAWERS[method]()
