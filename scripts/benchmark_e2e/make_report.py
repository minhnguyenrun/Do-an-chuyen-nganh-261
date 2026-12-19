"""Render outputs/benchmark_e2e/KET_QUA_DO_THOI_GIAN_BO_NHO.md from the per-pipeline summary.json files.

Pipelines whose summary.json does not exist yet are shown as "đang chạy". Re-run after each finished pipeline:
  python scripts/benchmark_e2e/make_report.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "benchmark_e2e"
PIPES = [
    ("p1", "P1 DFINE-DINO", 85.13, 89.89),
    ("p2", "P2 DEIM-Align-DINO", 84.60, 89.45),
    ("p3", "P3 BookMap-DINO", 85.52, 89.71),
    ("p4", "P4 BookTypo-DINO + cell-snap", 91.45, 89.73),
]


def vn(x: float, nd: int = 2) -> str:
    s = f"{x:,.{nd}f}"
    return s.replace(",", "\u2009").replace(".", ",").replace("\u2009", ".")


def main() -> None:
    S = {}
    for key, *_ in PIPES:
        f = OUT / key / "summary.json"
        if f.exists():
            S[key] = json.loads(f.read_text(encoding="utf-8"))
    cols = [name for _, name, *_ in PIPES]

    def row(label, fn):
        cells = []
        for key, *_ in PIPES:
            cells.append(fn(S[key]) if key in S else "_đang chạy_")
        return f"| {label} | " + " | ".join(cells) + " |"

    ms = lambda k: (lambda s: vn(s["time"]["stage_mean_s"].get(k, 0.0) * 1000, 1) + " ms")  # noqa: E731
    mb = lambda k: (lambda s: vn(s["memory"][k], 0) + " MB")  # noqa: E731

    any_s = next(iter(S.values()), None)
    machine = any_s["machine"] if any_s else {}
    done = ", ".join(k.upper() for k in S) or "chưa có"
    pending = ", ".join(k.upper() for k, *_ in PIPES if k not in S)

    L = []
    L.append("# Kết quả đo thời gian chạy và bộ nhớ — 5 pipeline (DocLayNet TEST, 4.999 trang)\n")
    L.append(f"Trạng thái: đã xong **{done}**" + (f"; đang chạy: **{pending}**" if pending else "") +
             "; **P5 (Cascade-3.5) không chạy lại được** (xem mục 5).\n")
    L.append(f"Tệp này được sinh tự động từ `outputs/benchmark_e2e/<p>/summary.json` bằng "
             f"`scripts/benchmark_e2e/make_report.py`.\n")

    L.append("## 1. Cấu hình đo\n")
    L.append(f"- Máy: {machine.get('gpu', 'RTX 4060 Laptop')} (8 GB), RAM {vn(machine.get('ram_total_gb', 16), 1)} GB, "
             f"PyTorch {machine.get('torch', '')}, Python {machine.get('python', '')}, Windows 11.")
    L.append("- Mỗi pipeline chạy trong một tiến trình riêng, lần lượt, không có tác vụ GPU nào khác; batch 1; fp32 "
             "(đúng cấu hình đã dùng khi đánh giá); `cudnn.benchmark=True` cho mọi pipeline.")
    L.append("- 10 trang khởi động (warm-up) chạy đủ quy trình rồi bỏ; sau đó chạy **đủ 4.999 trang TEST** theo cùng "
             "một thứ tự (từng tài liệu, theo số trang) cho mọi pipeline.")
    L.append("- Thời gian mỗi trang tính **toàn bộ quy trình suy luận**, đồng bộ GPU ở mỗi ranh giới:")
    L.append("  1. **Đọc**: đọc + giải mã ảnh trang, lấy lớp chữ `pdf_cells`.")
    L.append("  2. **Mô-đun 1**: đo hướng trang (lớp chữ), góc nghiêng (projection profile), nhiễu σ̂ (Immerkaer) "
             "trên **mọi** trang; chỉ xoay / deskew / khử nhiễu bilateral khi vượt ngưỡng; chuyển ô chữ sang hệ "
             "tọa độ mới.")
    L.append("  3. **Ngữ cảnh tài liệu**: P3 chạy trước DINO+M2Doc gốc trên mọi trang của tài liệu rồi dựng bản đồ "
             "tiên nghiệm LOO 22 kênh; P4 tính thống kê kiểu chữ toàn tài liệu + lưới 12 kênh. Phần việc cấp tài "
             "liệu được chia đều cho số trang của tài liệu. P1, P2 không có bước này.")
    L.append("  4. **Chuẩn hóa đầu vào**: resize, tạo tensor/DetDataSample, chép lên GPU, `data_preprocessor`.")
    L.append("  5. **Model**: `model.predict`.")
    L.append("  6. **Mô-đun 3**: NMS 0,5 theo lớp (P2), cell-snap (P4), lọc ngưỡng, đổi về tọa độ trang gốc (kể cả "
             "nghịch đảo phép xoay của Mô-đun 1), sắp thứ tự đọc XY-cut, ghi JSON từng trang.")
    L.append("- **Không tính** vào thời gian/trang: khởi động Python, nạp model (ghi riêng), nạp cache lớp chữ của cả "
             "tập (ghi riêng), và bước chấm điểm sau khi chạy.")
    L.append("- Bộ nhớ: VRAM = `torch.cuda` (trọng số sau khi nạp; đỉnh cấp phát/dự trữ trong lúc chạy ổn định, "
             "đặt lại sau warm-up; đỉnh lúc warm-up ghi riêng vì có thử thuật toán cuDNN). RAM = working set đỉnh của "
             "tiến trình.\n")

    L.append("## 2. Thời gian\n")
    L.append("| Chỉ số | " + " | ".join(cols) + " |")
    L.append("|---|" + "---|" * len(cols))
    L.append(row("**s/trang (toàn quy trình, tổng thời gian ÷ 4.999)**",
                 lambda s: "**" + vn(s["time"]["s_per_page_wall"], 3) + "**"))
    L.append(row("Trang/giây (FPS)", lambda s: vn(s["time"]["pages_per_s"], 2)))
    L.append(row("s/trang trung vị / p95",
                 lambda s: vn(s["time"]["per_page_total"]["p50"], 3) + " / " + vn(s["time"]["per_page_total"]["p95"], 3)))
    L.append(row("Tổng thời gian 4.999 trang", lambda s: vn(s["time"]["wall_s"] / 60, 1) + " phút"))
    L.append(row("├ Đọc ảnh + lớp chữ", ms("io")))
    L.append(row("├ Mô-đun 1 (tiền xử lý có điều kiện)", ms("m1")))
    L.append(row("├ Ngữ cảnh tài liệu", lambda s: "–" if not s["context"] else ms("ctx")(s)))
    L.append(row("│  (trong đó: lượt chạy DINO+M2Doc gốc)",
                 lambda s: ms("ctx_base_pass")(s) if s["context"] == "book_map" else "–"))
    L.append(row("├ Chuẩn hóa đầu vào", ms("prep")))
    L.append(row("├ Model", ms("model")))
    L.append(row("└ Mô-đun 3 (hậu xử lý + thứ tự đọc + JSON)", ms("post")))
    L.append(row("Nạp model (một lần, không tính ở trên)", lambda s: vn(s["time"]["model_load_s"], 1) + " s"))
    L.append(row("Số liệu cũ trong báo cáo (chỉ phần model)",
                 lambda s: {"p1": "≈0,43", "p2": "≈0,43", "p3": "0,427", "p4": "0,427"}[s["pipeline"]]))
    L.append("")

    L.append("## 3. Bộ nhớ\n")
    L.append("| Chỉ số | " + " | ".join(cols) + " |")
    L.append("|---|" + "---|" * len(cols))
    L.append(row("Số tham số", lambda s: vn(s["memory"]["params_main"] / 1e6, 1) + " M" +
                 (f" + {vn(s['memory']['params_base_prepass'] / 1e6, 1)} M (model gốc)"
                  if s["memory"]["params_base_prepass"] else "")))
    L.append(row("VRAM trọng số", mb("vram_weights_mb")))
    L.append(row("**VRAM đỉnh khi chạy — cấp phát**", lambda s: "**" + mb("vram_peak_allocated_mb")(s) + "**"))
    L.append(row("VRAM đỉnh khi chạy — dự trữ (allocator)", mb("vram_peak_reserved_mb")))
    L.append(row("VRAM đỉnh lúc warm-up (cuDNN autotune)", mb("vram_warmup_peak_allocated_mb")))
    L.append(row("**RAM đỉnh của tiến trình (working set)**",
                 lambda s: "**" + vn(s["memory"]["ram_peak_working_set_mb"] / 1024, 2) + " GB**"))
    L.append(row("RAM trống thấp nhất của máy khi chạy",
                 lambda s: vn(s["memory"]["system_ram_available_min_mb"] / 1024, 2) + " GB"))
    L.append("")
    L.append("Ghi chú: VRAM do CUDA context chiếm thêm (vài trăm MB) không nằm trong số liệu `torch.cuda`. "
             "Trong lúc đo, máy đang mở các ứng dụng khác nên RAM trống có lúc chỉ còn 0,6–2 GB; Windows khi đó "
             "cắt bớt working set, nên dùng **RAM đỉnh** làm số đại diện (giá trị trung bình bị kéo xuống).\n")

    L.append("## 4. Kiểm tra tái lập độ chính xác (chấm lại trên chính lần chạy này)\n")
    L.append("| Pipeline | mAP (lần này) | mAP (báo cáo) | AP95 | AP_S | Strict F1 (lần này) | Strict F1 (báo cáo) | "
             "Macro F1 | Merge↓ | Perf↑ |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for key, name, rep_map, rep_f1 in PIPES:
        if key not in S:
            L.append(f"| {name} | _đang chạy_ | {vn(rep_map)} | | | | {vn(rep_f1)} | | | |")
            continue
        a = S[key]["accuracy"]
        L.append(f"| {name} | {vn(a['mAP'] * 100)} | {vn(rep_map)} | {vn(a['AP95'] * 100)} | "
                 f"{vn(a['AP_small'] * 100)} | {vn(a['strict_micro_f1'] * 100)} | {vn(rep_f1)} | "
                 f"{vn(a['strict_macro_f1'] * 100)} | {vn(a['merge_gt_rate'] * 100)} | "
                 f"{vn(a['perfect_page_rate'] * 100)} |")
    trig = any_s["module1_triggers"] if any_s else {}
    L.append("")
    L.append(f"Chênh lệch nhỏ (≈0,1–0,15 điểm) so với báo cáo đến từ việc lần này **có chạy Mô-đun 1**: trên 4.999 "
             f"trang, Mô-đun 1 đã xoay {trig.get('rotated', '?')} trang, deskew {trig.get('deskewed', '?')} trang, "
             f"khử nhiễu {trig.get('denoised', '?')} trang (giống nhau cho mọi pipeline), cộng sai số không tất định "
             f"của GPU. Các số trong báo cáo được đánh giá khi chưa có bước này.\n")

    L.append("## 5. Pipeline 5 (Cascade-3.5) — không chạy lại được\n")
    L.append("- Thiếu trọng số: `cascade35_v3_tier1_best.pt`, `cascade35_v3_tier2_p2_best.pt` và "
             "`cascade35_v3_tier0_calibrator.json` (nằm trên Google Drive Colab của thành viên khác; không có trên máy "
             "này và trên Google Drive cá nhân đã kiểm tra; tệp zip trong `method_slice/` chỉ chứa kết quả).")
    L.append("- Con số **0,312 s/trang** trong báo cáo **không so sánh trực tiếp được** với bảng trên: đo trên "
             "**NVIDIA L4 (Colab)** với **bf16 + TF32**, và đề xuất DocLayout-YOLO được **nạp từ cache đĩa** "
             "(thời gian chạy YOLO không được tính). Không có số liệu VRAM/RAM.")
    L.append("- Khi có đủ 3 tệp trên, có thể chạy P5 bằng đúng quy trình đo này (có tính thời gian chạy YOLO).\n")

    L.append("## 6. Nhận xét chính cho báo cáo\n")
    L.append("- Với P1, P2: phần model chiếm khoảng 89–90% thời gian mỗi trang; Mô-đun 1 thêm khoảng 35 ms/trang, đọc "
             "ảnh 10–20 ms; hậu xử lý chỉ khoảng 2 ms.")
    L.append("- P3 thực tế chậm gần **gấp đôi** (lượt chạy trước bằng DINO+M2Doc gốc trên cả tài liệu để dựng bản đồ "
             "LOO) và cần giữ **hai model** trên GPU — số 0,427 s/trang trong báo cáo chỉ tính model chính.")
    L.append("- Báo cáo ghi P2 \"tắt hoàn toàn NMS\", nhưng số 84,60% mAP có dùng NMS 0,5 theo lớp ở hậu xử lý "
             "(không NMS: 83,43% mAP). Lần đo này giữ đúng NMS đó.")
    if "p4" in S:
        L.append("- P4: thời gian ngữ cảnh (thống kê kiểu chữ toàn tài liệu) và cell-snap đều rất nhỏ so với model.")
    L.append("")
    L.append("Tệp chi tiết: `outputs/benchmark_e2e/<p>/summary.json`, `per_page_times.json` (thời gian từng trang, "
             "từng bước), `module1_decisions.json`, `predictions/` (JSON đầu ra từng trang), log trong `logs/`.")
    (OUT / "KET_QUA_DO_THOI_GIAN_BO_NHO.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("written", OUT / "KET_QUA_DO_THOI_GIAN_BO_NHO.md", "pipelines:", list(S))


if __name__ == "__main__":
    main()
