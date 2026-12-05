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


def draw_method20_arch():
    fig, ax = _init_canvas(
        "Method 20 — DFINE-DINO: Fine-grained Distribution Refinement (FDR) + GO-LSD + P2 Decoder",
        "Cảm hứng từ D-FINE (ICLR 2025) | Hồi quy phân phối rời rạc 4 cạnh (reg_max=16) + Chưng cất tầng sâu→nông (0 ms overhead)",
    )
    _box(ax, 0.3, 4.35, 2.0, 1.35, "Đầu vào đơn trang", "Ảnh RGB (1025px)\n+ mBERT Chargrid", "input")
    _box(ax, 2.65, 4.35, 2.55, 1.35, "ResNet-50 + 5-Scale Neck", "P2 (stride 4) + P3–P6\n(Phẫu thuật 4→5 tầng)", "base")
    _box(ax, 5.55, 4.35, 2.8, 1.35, "4-Scale Encoder +\n5-Scale P2 Decoder", "P2 chỉ đưa vào Decoder\n(vừa GPU 8 GB VRAM)", "accent")
    _box(ax, 8.75, 4.35, 3.85, 1.35, "FDRDistributionHead (×6 tầng Decoder)",
         "MLP(256→256→4×17) Zero-Init + Bins phi tuyến\nΔ_edge = Σ P(n)·W(n) → Tinh chỉnh 4 cạnh dưới pixel", "new")
    _box(ax, 13.0, 4.35, 2.75, 1.35, "Đầu ra (Suy luận thô)", "mAP 85.13% (#1 raw)\nMacro F1 88.34% (#1)\nKhông cần cell-snap!", "output")

    _box(ax, 0.3, 1.2, 15.45, 2.2, "CƠ CHẾ HUẤN LUYỆN D-FINE — Phân Phối Biên & Chưng Cất Tự Thân (GO-LSD)",
         "• (1) FDR Distribution Focal Loss (`loss_fdr_dfl`) + Smooth-L1 (`loss_fdr_l1`): giám sát phân phối xác suất 17 bins tập trung quanh 0 (bậc 2)\n"
         "• (2) Global Optimal Localization Self-Distillation (`loss_golsd`, T=2.0): chưng cất KL-Divergence từ phân phối sắc nét tầng Decoder 6 → các tầng 1..5\n"
         "• (3) Zero-Init Neutrality: tầng cuối MLP khởi tạo 0 → phân phối đều đối xứng → Δ_edge ≡ 0 ở bước 0 (khớp 100% pretrained DINO+M2Doc)",
         "loss", title_fs=9.0, sub_fs=7.7)

    _arrow(ax, (2.3, 5.02), (2.65, 5.02))
    _arrow(ax, (5.2, 5.02), (5.55, 5.02))
    _arrow(ax, (8.35, 5.02), (8.75, 5.02))
    _arrow(ax, (12.6, 5.02), (13.0, 5.02))
    _arrow(ax, (10.65, 4.35), (10.65, 3.4), color="#d97706", ls="--", label="Train Loss (DFL + GO-LSD)", label_pos=(12.0, 3.88))

    _legend(ax, [
        ("input", "Đầu vào"),
        ("base", "Backbone & Neck"),
        ("accent", "P2 Decoder (M18)"),
        ("new", "FDR Distribution Head"),
        ("loss", "DFL + GO-LSD (Chỉ Train)"),
        ("output", "Đầu ra (Thô)"),
    ])
    plt.tight_layout()
    return fig


def draw_method21_arch():
    fig, ax = _init_canvas(
        "Method 21 — DEIM-Align-DINO: Matchability-Aware Loss (MAL) + Merge/Split Suppression",
        "Cảm hứng từ DEIM (CVPR 2025) + M16 | 0 ms overhead kiến trúc | Đạt AP50 93.87% (#1 toàn bảng) & vượt M16 trên mọi tiêu chí F1/mAP",
    )
    _box(ax, 0.3, 4.45, 2.05, 1.3, "Đầu vào đơn trang", "Ảnh RGB (1025px)\n+ mBERT Chargrid", "input")
    _box(ax, 2.75, 4.45, 2.5, 1.3, "ResNet-50 + 4-Scale Neck", "Backbone đóng băng\nP3–P6 (256-d)", "base")
    _box(ax, 5.65, 4.45, 3.25, 1.3, "DINO Encoder + Decoder (6L + 6L)", "Giữ nguyên 100% kiến trúc\n(0 ms overhead kiến trúc)", "base")
    _box(ax, 9.3, 4.45, 2.4, 1.3, "Cls / BBox Head", "900 Queries\n(Strict 1-to-1)", "base")
    _box(ax, 12.1, 4.45, 1.85, 1.3, "Class-Wise NMS", "IoU = 0.50\n(Chọn trên Valid)", "post")
    _box(ax, 14.3, 4.45, 1.45, 1.3, "Đầu ra", "AP50 93.87%\nMerge 3.53%", "output")

    _box(ax, 0.3, 1.1, 7.5, 2.3, "1. DEIM Matchability-Aware Loss (`loss_deim_mal`, γ = 1.5)",
         "• Ghép 1-1 chặt chẽ (bỏ One-to-Many k=4 của M16 để giảm mạnh box trùng)\n"
         "• Nhãn mục tiêu lũy thừa `IoU^1.5` với trọng số mẫu dương không bị suy giảm\n"
         "• Raw F1 tăng từ 69.65% (M16) → 83.89% (+14.24 pp) trước cả khi bật NMS", "loss")

    _box(ax, 8.2, 1.1, 7.55, 2.3, "2. Document Merge/Split Suppression + Dense-O2O",
         "• Tổng hợp bẫy Gộp (union 2 GT kề nhau) & bẫy Tách (cắt đôi GT) mỗi trang\n"
         "• Phạt nặng query khớp bẫy → Merge giảm còn 3.53% (-0.52 pp vs baseline)\n"
         "• Tùy chọn `DocumentDenseO2ODataset`: ghép đồng bộ ảnh + GT + text_instances", "loss")

    _arrow(ax, (2.35, 5.1), (2.75, 5.1))
    _arrow(ax, (5.25, 5.1), (5.65, 5.1))
    _arrow(ax, (8.9, 5.1), (9.3, 5.1))
    _arrow(ax, (11.7, 5.1), (12.1, 5.1), color="#7c3aed")
    _arrow(ax, (13.95, 5.1), (14.3, 5.1))
    _arrow(ax, (10.1, 4.45), (4.5, 3.4), color="#d97706", ls="--")
    _arrow(ax, (10.9, 4.45), (12.0, 3.4), color="#d97706", ls="--")

    _legend(ax, [
        ("input", "Đầu vào"),
        ("base", "DINO+M2Doc (0 ms overhead)"),
        ("loss", "DEIM MAL + Merge/Split (Chỉ Train)"),
        ("post", "Post-hoc NMS (Chọn trên Valid)"),
        ("output", "Đầu ra 11 lớp"),
    ])
    plt.tight_layout()
    return fig


def draw_method22_arch():
    fig, ax = _init_canvas(
        "Method 22 — Synergy-DINO: Hợp Nhất Chọn Lọc Tinh Hoa M16 + M17 + M18 + M19",
        "P2-Dec (M18) + TypoSidecar 5-Scale (M17) + StructRel (M19) + Merge/Split (M16) | Đạt mAP 91.41% (#1) & Merge 3.95%",
    )
    _box(ax, 0.3, 4.5, 1.95, 1.3, "Ảnh + pdf_cells", "RGB (1025px)\n+ mBERT + Typo 8ch", "input")
    _box(ax, 2.6, 4.5, 2.3, 1.3, "ResNet-50 + 5-Scale", "C2–C5 → P2–P6\n(Weight Surgery)", "base")
    _box(ax, 5.25, 4.5, 2.65, 1.3, "Zero-Gated Typo\nSidecar (5 tầng)", "feat_l + gate_l·typo_l\n(từ Method 17)", "new")
    _box(ax, 8.25, 4.5, 2.75, 1.3, "4-Scale Enc +\n5-Scale P2 Dec", "P2 stride-4 ở Decoder\n(từ Method 18)", "accent")
    _box(ax, 11.35, 4.5, 2.0, 1.3, "Cls / BBox Head", "900 Queries\n(Bỏ 2D Geo Bias)", "base")
    _box(ax, 13.7, 4.5, 2.05, 1.3, "Cell-Snap\n(Inference)", "mAP 91.41% (#1)\nAP95 84.14%\nMerge 3.95%", "post")

    _box(ax, 0.3, 1.2, 7.5, 2.15, "Nhánh Phụ 1 (Train, 0 ms Infer): IntraPageStructRelationHead (M19)",
         "• Học 4 quan hệ cấu trúc nội trang: No-Relation, Caption-Of, Section-Parent, Reading-Next\n"
         "• Điều chuẩn không gian đặc trưng query để phân tách cặp lớp dễ nhầm (`Title`, `Footnote`, `Header`)", "loss")
    _box(ax, 8.2, 1.2, 7.55, 2.15, "Nhánh Phụ 2 (Train, 0 ms Infer): Merge/Split Trap Suppression (M16)",
         "• Chỉ lấy phần chống gộp/tách (KHÔNG dùng One-to-Many) → không sinh box trùng, không cần NMS\n"
         "• Hạ Merge GT rate xuống 3.95% (tốt hơn cả M17 3.99% và baseline 4.05%)", "loss")

    _arrow(ax, (2.25, 5.15), (2.6, 5.15))
    _arrow(ax, (4.9, 5.15), (5.25, 5.15))
    _arrow(ax, (7.9, 5.15), (8.25, 5.15))
    _arrow(ax, (11.0, 5.15), (11.35, 5.15))
    _arrow(ax, (13.35, 5.15), (13.7, 5.15), color="#7c3aed")
    _arrow(ax, (12.0, 4.5), (4.5, 3.35), color="#d97706", ls="--")
    _arrow(ax, (12.6, 4.5), (12.0, 3.35), color="#d97706", ls="--")

    _legend(ax, [
        ("input", "Đầu vào"),
        ("base", "Backbone & Head"),
        ("new", "TypoSidecar (M17)"),
        ("accent", "P2 Decoder (M18)"),
        ("loss", "StructRel (M19) + Suppress (M16)"),
        ("post", "Cell-Snap (Inference)"),
    ])
    plt.tight_layout()
    return fig


def draw_method23_arch():
    fig, ax = _init_canvas(
        "Method 23 — DEIM-DFINE-DocLayout: Detector Thuần Thị Giác Real-Time (0 mBERT, 0 PDF Text)",
        "Cảm hứng từ D-FINE (ICLR 2025) + DEIM (CVPR 2025) + RT-DocLayout (ECCV 2026) | Chạy độc lập trên ảnh scan 640px",
    )
    _box(ax, 0.3, 4.4, 2.1, 1.35, "Ảnh RGB thuần", "640 × 640 px\n(KHÔNG mBERT,\nKHÔNG pdf_cells)", "input")
    _box(ax, 2.8, 4.4, 3.0, 1.35, "HGNetv2 Backbone\n+ Hybrid Encoder", "Pretrained D-FINE-Large\n(ustc-community/dfine-large-coco)", "base")
    _box(ax, 6.2, 4.4, 3.3, 1.35, "D-FINE FDR Decoder", "300 Queries\nFine-grained Distribution\nRefinement + GO-LSD", "accent")
    _box(ax, 9.9, 4.4, 2.6, 1.35, "Cls / BBox Head", "11 lớp DocLayNet\n(Real-Time ~50+ FPS)", "new")
    _box(ax, 12.9, 4.4, 2.85, 1.35, "Đầu ra (1 Epoch, 56k)", "mAP 65.76% | AP50 81.71%\nMerge 1.82% (rất thấp!)\nChạy tốt trên ảnh scan", "output")

    _box(ax, 0.3, 1.2, 7.5, 2.1, "1. DEIM Matchability-Aware Loss (`MAL`, γ=1.5, ×0.30)",
         "• Đồng bộ điểm tin cậy phân loại với chất lượng box IoU trên ghép 1-1\n"
         "• Tăng tốc hội tụ khi huấn luyện từ COCO sang DocLayNet trong chỉ 1 epoch", "loss")
    _box(ax, 8.2, 1.2, 7.55, 2.1, "2. Column-Aware ReadingOrderAuxHead (×0.25, 0 ms Infer)",
         "• Dự đoán ma trận thứ tự đọc [G, G] nhận diện cột (cột trái → cột phải, trên → dưới)\n"
         "• Đóng vai trò điều chuẩn cấu trúc trang lúc train, tắt hoàn toàn khi suy luận", "loss")

    _arrow(ax, (2.4, 5.08), (2.8, 5.08))
    _arrow(ax, (5.8, 5.08), (6.2, 5.08))
    _arrow(ax, (9.5, 5.08), (9.9, 5.08))
    _arrow(ax, (12.5, 5.08), (12.9, 5.08))
    _arrow(ax, (10.8, 4.4), (4.5, 3.3), color="#d97706", ls="--")
    _arrow(ax, (11.5, 4.4), (12.0, 3.3), color="#d97706", ls="--")

    _legend(ax, [
        ("input", "Ảnh RGB thuần (Scan-ready)"),
        ("base", "D-FINE Backbone/Encoder"),
        ("accent", "FDR Decoder"),
        ("new", "Detection Head"),
        ("loss", "DEIM MAL + ReadingOrder (Train)"),
        ("output", "Đầu ra Real-Time"),
    ])
    plt.tight_layout()
    return fig


def draw_method24_arch():
    fig, ax = _init_canvas(
        "Method 24 — CellGraph-DINO: Lai Top-Down (DINO) + Bottom-Up Learnable Cell-Graph GAT",
        "Cảm hứng từ VGT (ICCV 2023) & DLAFormer (ICDAR 2024) | Nâng cấp `cell-snap` từ rule-based thành mạng GAT học được (~0.6M params)",
    )
    _box(ax, 0.3, 4.5, 2.2, 1.3, "Đầu vào đơn trang", "Dự đoán sơ bộ DINO\n+ Danh sách pdf_cells", "input")
    _box(ax, 2.9, 4.5, 3.1, 1.3, "Xây Đồ Thị Ô Chữ (k-NN, k=8)", "Node [N, 24]: coords + typo + DINO\nEdge [E, 8]: dx, dy, IoA, v_gap, same_box", "new")
    _box(ax, 6.4, 4.5, 3.3, 1.3, "3-Layer Edge-Conditioned GAT", "Thuần PyTorch (4 heads, 128-d)\nTruyền tin có điều kiện theo cạnh hình học", "accent")
    _box(ax, 10.1, 4.5, 2.55, 1.3, "2 Đầu Dự Đoán GAT", "• Node Class (11 + BG)\n• Edge Link p_ij ∈ (0,1)", "new")
    _box(ax, 13.05, 4.5, 2.7, 1.3, "Connected Components", "Gom ô chữ p_ij ≥ 0.5\n+ Giữ Picture/Table/Formula\n→ AP95 50.25% (+18 pp)", "post")

    _box(ax, 0.3, 1.2, 15.45, 2.1, "PHÂN TÍCH ĐẶC THÙ THIẾT KẾ & BÀI HỌC THỰC NGHIỆM",
         "• Ưu điểm: Khi ô chữ gom đúng cụm, biên box khớp pixel-exact (AP95 tăng từ 32.18% → 50.25%, Page-footer AP đạt 90.73% vs 73.60%)\n"
         "• Điểm nghẽn thực nghiệm: Tái tạo khối bằng Connected Components thuần túy dễ gây tách vỡ đoạn văn/danh sách dài (`split_gt_rate = 5.23%`, `List-item AP = 25.24%`)\n"
         "• Hướng khắc phục: Huấn luyện GAT trực tiếp trên dự đoán thật của DINO (thay vì mô phỏng nhiễu) + bổ sung ràng buộc mềm từ box DINO gốc",
         "loss", title_fs=8.8, sub_fs=7.6)

    _arrow(ax, (2.5, 5.15), (2.9, 5.15))
    _arrow(ax, (6.0, 5.15), (6.4, 5.15))
    _arrow(ax, (9.7, 5.15), (10.1, 5.15))
    _arrow(ax, (12.65, 5.15), (13.05, 5.15), color="#7c3aed")

    _legend(ax, [
        ("input", "Đầu vào (DINO + pdf_cells)"),
        ("new", "Graph Builder & GAT Heads"),
        ("accent", "Edge-Conditioned GAT"),
        ("post", "Graph Block Reconstruction"),
        ("loss", "Phân tích & Hướng cải tiến"),
    ])
    plt.tight_layout()
    return fig


def draw_method25_arch():
    fig, ax = _init_canvas(
        "Method 25 — Axial-RoDLA-DINO: Strip/Axial Pooling Attention + Document Robustness",
        "Cảm hứng từ DocLayout-YOLO (2024/2025) & RoDLA (CVPR 2024) | Chèn Axial Strip Attention Zero-Gate vào 4 tầng Neck",
    )
    _box(ax, 0.3, 4.4, 2.1, 1.35, "Đầu vào đơn trang", "Ảnh RGB (1025px)\n+ mBERT Chargrid\n(+ RoDLA Perturb)", "input")
    _box(ax, 2.8, 4.4, 2.45, 1.35, "ResNet-50 + Neck", "Backbone đóng băng\n4 tầng P3–P6 (256-d)", "base")
    _box(ax, 5.65, 4.4, 3.85, 1.35, "MultiLevelAxialNeckEnhancer (×4 tầng)",
         "H-Pool (1×W) + V-Pool (H×1) → Sigmoid Attn\n→ Depthwise Conv 3×3 → feat + axial_gate·Δ", "accent")
    _box(ax, 9.9, 4.4, 2.8, 1.35, "DINO Encoder + Decoder", "6L Enc + 6L Dec\n900 Queries (Thô)", "base")
    _box(ax, 13.1, 4.4, 2.65, 1.35, "Đầu ra 11 lớp", "mAP 84.84% (+1.49)\nAP95 44.08% (+10.45)\nCaption F1 84.39%", "output")

    _box(ax, 0.3, 1.2, 7.5, 2.1, "1. Cấu Trúc Dual-Branch Axial Strip Pooling",
         "• Horizontal Strip (1×W, kernel 1×5): nắm bắt ranh giới cột, lề trái/phải, danh sách\n"
         "• Vertical Strip (H×1, kernel 5×1): nắm bắt dòng ngang, Page-header/footer, Caption\n"
         "• Zero-Gate (`axial_gate = 0`): bảo toàn 100% đầu ra pretrained ở bước 0", "new")
    _box(ax, 8.2, 1.2, 7.55, 2.1, "2. RoDLA Document Perturbation Robustness",
         "• Mô phỏng nhiễu scan/chụp thực tế: bóng đổ ánh sáng, lệch tương phản, mờ nhẹ, nhiễu cảm biến\n"
         "• Không làm biến dạng tọa độ GT; hỗ trợ `--eval-perturbed` đo độ bền kiểu DocLayNet-P", "loss")

    _arrow(ax, (2.4, 5.08), (2.8, 5.08))
    _arrow(ax, (5.25, 5.08), (5.65, 5.08))
    _arrow(ax, (9.5, 5.08), (9.9, 5.08))
    _arrow(ax, (12.7, 5.08), (13.1, 5.08))
    _arrow(ax, (4.05, 3.3), (7.2, 4.4), color="#2563eb", ls="--")

    _legend(ax, [
        ("input", "Đầu vào"),
        ("base", "DINO+M2Doc Pretrained"),
        ("new", "Axial Strip Branches"),
        ("accent", "Zero-Gated Neck Enhancer"),
        ("loss", "RoDLA Perturbation"),
        ("output", "Đầu ra 11 lớp (Thô)"),
    ])
    plt.tight_layout()
    return fig


def _draw_bookctx_template(
    title: str,
    subtitle: str,
    ctx_title: str,
    ctx_sub: str,
    mod_title: str,
    mod_sub: str,
    inject_where: str,
    out_metrics: str,
    detail_left_title: str,
    detail_left_body: str,
    detail_right_title: str,
    detail_right_body: str,
    right_style: str = "loss",
):
    fig, ax = _init_canvas(title, subtitle)
    _box(ax, 0.3, 4.4, 2.5, 1.35, "Đầu vào + LOO Store", "Ảnh 1025×1025\n+ pdf_cells\n+ B(i)\\{i} (Zero-Leak)", "input")
    _box(ax, 3.15, 4.4, 2.75, 1.35, ctx_title, ctx_sub, "new")
    _box(ax, 6.25, 4.4, 3.25, 1.35, mod_title, mod_sub, "accent")
    _box(ax, 9.85, 4.4, 2.85, 1.35, "DINO+M2Doc Core", inject_where, "base")
    _box(ax, 13.05, 4.4, 2.7, 1.35, "Đầu ra 11 lớp", out_metrics, "output")

    _box(ax, 0.3, 1.2, 7.5, 2.1, detail_left_title, detail_left_body, "new")
    _box(ax, 8.2, 1.2, 7.55, 2.1, detail_right_title, detail_right_body, right_style)

    _arrow(ax, (2.8, 5.08), (3.15, 5.08))
    _arrow(ax, (5.9, 5.08), (6.25, 5.08))
    _arrow(ax, (9.5, 5.08), (9.85, 5.08))
    _arrow(ax, (12.7, 5.08), (13.05, 5.08))
    _arrow(ax, (4.05, 3.3), (7.8, 4.4), color="#2563eb", ls="--")

    _legend(ax, [
        ("input", "Đầu vào & BookContextStore LOO"),
        ("new", "Biểu diễn Book-Context"),
        ("accent", "Mô-đun Zero-Init Neutral"),
        ("base", "DINO+M2Doc Pretrained"),
        (right_style, "Cơ chế an toàn / Hậu xử lý"),
        ("output", "Kết quả TEST (4,999 trang)"),
    ])
    plt.tight_layout()
    return fig


def draw_method26_arch():
    return _draw_bookctx_template(
        "Method 26 — BookMap-DINO (22-ch LOO Book Layout Prior Sidecar)",
        "Cấu trúc thực tế: methods/method26/models/book_map_dino.py  |  #1 Thuần Mạng (0 Cell-Snap): mAP 85.52%, AP95 46.75%",
        "LOO Prior Heatmap", "22-ch [22, 80, 80]\n11 Mean + 11 Sharp\n(Loại trừ trang i)",
        "BookHeatmapSidecarCNN", "Stem 22→64→256\n4 Level Convs\n+ book_map_gates = 0",
        "4-Scale Neck Fusion\n6L Enc + 6L Dec\n900 Queries (Thô)",
        "mAP 85.52% (+2.17)\nAP95 46.75% (+13.12)\nMerge 3.80% (-0.25)",
        "1. Bản đồ Prior LOO 22 kênh (Zero-Leakage)",
        "• Tổng hợp từ base_preds các trang khác trong cùng cuốn sách B(i)\\{i}\n"
        "• 11 kênh phân bố trung bình + 11 kênh nhất quán sắc nét (lật ngang đồng bộ)\n"
        "• Khôi phục vị trí lặp của Page-header, Page-footer, Section-header, Footnote",
        "2. Zero-Gated Multi-Scale Neck Residual",
        "• Hòa trộn: feat_l + book_map_gates[l] · delta_l (khởi tạo 0 → step-0 diff = 0.0)\n"
        "• Vượt mọi mô hình thuần mạng trước đó (M20: 85.13% → M26: 85.52% mAP)",
        right_style="loss",
    )


def draw_method27_arch():
    return _draw_bookctx_template(
        "Method 27 — BookProto-DINO (11-Class LOO Book Style Prototypes Cross-Attention)",
        "Cấu trúc thực tế: methods/method27/models/book_proto_dino.py  |  Chỉ ~11 KB/book, mAP 85.19%, AP95 45.36%",
        "11 Class Prototypes", "Tensor [B, 11, 16]\nTọa độ, kích thước,\nnhất quán & parity",
        "BookPrototypeCrossAttn", "MLP 16→256 + ClsEmb\n8-Head Cross-Attn\n+ book_proto_gate = 0",
        "DINO Final Decoder\nhidden[-1] += gate·Attn\n(Không nhòe 2D)",
        "mAP 85.19% (+1.84)\nAP95 45.36% (+11.73)\nAP_small 67.68%",
        "1. Nén Phong Cách Sách Thành 11 Nguyên Mẫu",
        "• Thay vì trung bình feature 2D (dễ nhòe khi bố cục các trang khác nhau)\n"
        "• Tóm tắt mỗi lớp thành vector 16D đặc trưng cho phong cách riêng của sách\n"
        "• Mask an toàn các lớp vắng mặt (empty-book safe, ~11 KB/book)",
        "2. Late Zero-Gated Prototype Cross-Attention",
        "• Chèn ngay trước bbox_head tại tầng cuối Decoder (overhead gần 0)\n"
        "• Vượt toàn bộ Single-Page DINO (M15–M20) về mAP thuần mạng (85.19%)",
        right_style="loss",
    )


def draw_method28_arch():
    return _draw_bookctx_template(
        "Method 28 — BookFeat-DINO (LOO Visual Memmap Residual-Concat + Context Dropout)",
        "Cấu trúc thực tế: methods/method28/models/book_feat_dino.py  |  #1 AP_small Thuần Mạng: 68.27% (+3.11)",
        "LOO Visual Memmap", "P4 [256, 40, 40]\nP5 [256, 20, 20]\n(float16 memmap)",
        "ResidualConcatFusion", "Context Dropout 0.1\nConcat 512→256\nZero-Init Conv1×1",
        "4-Scale Neck Fusion\n6L Enc + 6L Dec\n900 Queries (Thô)",
        "mAP 85.13% (+1.78)\nAP95 45.70% (+12.07)\nAP_small 68.27% ★",
        "1. Hợp Nhất Đặc Trưng Thị Giác LOO Từ Memmap",
        "• Đọc trực tiếp đặc trưng visual P4/P5 toàn sách (Method 10 cache, 0 ms tính lại)\n"
        "• Residual-Concat 512→256 với Conv 1×1 cuối khởi tạo bằng 0 (step-0 = 0.0)",
        "2. Context Dropout (p = 0.10) & Tín Hiệu Vật Thể Nhỏ",
        "• Rơi ngẫu nhiên toàn bộ nhánh book_feat lúc train chống phụ thuộc quá mức\n"
        "• Đạt AP_small thuần mạng cao nhất toàn bảng 26 mô hình: 68.27% (+3.11 pp)",
        right_style="loss",
    )


def draw_method29_arch():
    return _draw_bookctx_template(
        "Method 29 — AnchorQuery-DINO (Few-Shot LOO Book Anchor-Page Query Injection)",
        "Cấu trúc thực tế: methods/method29/models/anchor_query_dino.py  |  mAP 85.28%, AP95 45.86%, Missed 0.84%",
        "3–5 Trang Neo LOO", "Top K≤48 Anchor\nBoxes [K,4] + 16D\nƯu tiên lớp template",
        "BookAnchorModule", "Pre-Dec Tail Blend\ng = tanh(box_gate)\n+ Late Cross-Attn",
        "Pre-Decoder + Dec[-1]\nBảo toàn nhóm CDN\n900 Queries (Thô)",
        "mAP 85.28% (+1.93)\nAP95 45.86% (+12.23)\nMissed 0.84% (-0.07)",
        "1. Tiêm Query Từ 3–5 Trang Neo (Pre-Decoder)",
        "• Pha mềm đuôi 48 query yếu nhất về tọa độ anchor lặp của sách: g = tanh(gate)\n"
        "• Bảo toàn nguyên vẹn nhóm Denoising (CDN) đứng đầu khi huấn luyện",
        "2. Late Anchor Cross-Attention (Tầng Cuối Decoder)",
        "• Toàn bộ 900 query tầng cuối chú ý tới tập anchor 16D của sách\n"
        "• Giảm tỷ lệ bỏ sót (Missed 0.84%) và đẩy mAP thuần mạng lên 85.28%",
        right_style="loss",
    )


def draw_method30_arch():
    return _draw_bookctx_template(
        "Method 30 — BookTypo-DINO (12-ch Book-Normalized Typography & Page-Parity + Cell-Snap)",
        "Cấu trúc thực tế: methods/method30/models/book_typo_dino.py  |  #1 TOÀN BẢNG 26 MÔ HÌNH: mAP 91.45%, AP95 84.31%, AP_small 79.72%",
        "Book Typo + Parity", "12-ch [12, 128, 128]\nh/book_med, P90,\nlề & page_no % 2",
        "BookTypoSidecarCNN", "Stem 12→64→128→256\n4 Level Convs\n+ book_typo_gates = 0",
        "4-Scale Neck Fusion\n6L Enc + 6L Dec\n+ Cell-Snap PDF",
        "mAP 91.45% (+8.10) ★\nAP95 84.31% (+50.68) ★\nAP_small 79.72% ★",
        "1. Chuẩn Hóa Typography Toàn Sách (0% Nhãn Trước)",
        "• Chỉ dùng tọa độ pdf_cells không nhãn + page_no (tuyệt đối Zero-Leakage)\n"
        "• Chữ được chuẩn hóa theo median & P90 cả cuốn sách + độ gần header/footer/lề + chẵn/lẻ",
        "2. Kỷ Lục Mới Toàn Đồ Án Khi Kết Hợp Cell-Snap",
        "• Vượt cả Method 17 & Method 22 (91.41% → 91.45% mAP, AP95 84.31%)\n"
        "• Đặc biệt AP_small bứt phá lên 79.72% (+2.24 pp vs M17) và giảm Merge còn 3.84%",
        right_style="post",
    )


def draw_method31_arch():
    return _draw_bookctx_template(
        "Method 31 — BookConsist-DINO (D-FINE + Neighbor Window t±1,2 + Consistency Loss)",
        "Cấu trúc thực tế: methods/method31/models/book_consist_dino.py  |  Flagship Thuần Mạng: mAP 85.43%, AP95 46.00%, Macro F1 88.24%",
        "Neighbor Window t±1,2", "Tokens [K, 18] (parity)\n+ Prior Map [11,80,80]\n(LOO láng giềng)",
        "NeighborAttn + D-FINE", "Neighbor Cross-Attn\n+ FDR 17-bin 4 cạnh\n+ GO-LSD + ConsistLoss",
        "DFINE-DINO (4-Scale)\nDec[-1] Neighbor Attn\n0 ms Loss Overhead",
        "mAP 85.43% (+2.08)\nAP95 46.00% (+12.37)\nStrict F1 89.80%",
        "1. Chú Ý Cửa Sổ Láng Giềng t±1, t±2 Có Cờ Chẵn/Lẻ",
        "• Nắm bắt cấu trúc chương cục bộ và đối xứng trang chẵn/lẻ (same_parity)\n"
        "• Không làm nhòe giữa các chương khác nhau như trung bình toàn sách",
        "2. Cross-Page Consistency Loss + D-FINE (0 ms Overhead)",
        "• Ràng buộc BCE mềm cho 5 lớp template khi prior láng giềng ≥ 0.70 (0 ms inference)\n"
        "• Kết hợp D-FINE FDR cho mAP 85.43% (#2 thuần mạng) & Cls-Acc 96.62%",
        right_style="loss",
    )


DRAWERS = {
    "method15": draw_method15_arch,
    "method16": draw_method16_arch,
    "method17": draw_method17_arch,
    "method18": draw_method18_arch,
    "method19": draw_method19_arch,
    "method20": draw_method20_arch,
    "method21": draw_method21_arch,
    "method22": draw_method22_arch,
    "method23": draw_method23_arch,
    "method24": draw_method24_arch,
    "method25": draw_method25_arch,
    "method26": draw_method26_arch,
    "method27": draw_method27_arch,
    "method28": draw_method28_arch,
    "method29": draw_method29_arch,
    "method30": draw_method30_arch,
    "method31": draw_method31_arch,
}


def draw_architecture(method: str):
    if method not in DRAWERS:
        raise ValueError(f"Unsupported method for architecture diagram: {method}")
    return DRAWERS[method]()
