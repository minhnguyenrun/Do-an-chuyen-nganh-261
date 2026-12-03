# RT-DETR Fine-Tuning (Pure DocLayNet 11-Class Baseline)

Pipeline fine-tuning thuần **RT-DETRv2** trên bộ dữ liệu **DocLayNet (11 classes)** để làm mốc đối chiếu (baseline) cho các phương pháp khác trong đồ án sử dụng RT-DETR làm backbone/baseline (như `method8`, `method10`, `method11`, `method13`).

## Mục tiêu

- Fine-tune thuần trên DocLayNet 11 nhãn:
  `Caption`, `Footnote`, `Formula`, `List-item`, `Page-footer`, `Page-header`, `Picture`, `Section-header`, `Table`, `Text`, `Title`.
- Hỗ trợ chọn model gốc (`BASE_MODEL`):
  - `docling-project/docling-layout-heron` (mặc định — khớp `method8`, `method10`, `method11`)
  - `docling-project/docling-layout-heron-101` (khớp `method13`)
- Thiết kế để chạy trên **Google Colab GPU kernel** thông qua **VS Code** (`Google.colab` extension).

## Cấu trúc thư mục

```
methods/rtdetr_finetuning/
├── README.md
├── requirements.txt
└── notebooks/
    └── rtdetr_finetuning_colab.ipynb   # Notebook chạy trực tiếp trên Colab kernel từ VS Code
```

## Cách chạy nhanh (VS Code + Colab Kernel)

1. Cài 2 extension trong VS Code: **Jupyter** (`ms-toolsai.jupyter`) và **Google Colab** (`Google.colab`).
2. Mở file `methods/rtdetr_finetuning/notebooks/rtdetr_finetuning_colab.ipynb`.
3. Góc phải trên cùng của notebook: bấm **Select Kernel** → **Colab** → **New Colab Server** → đăng nhập Google qua trình duyệt (OAuth) → chọn runtime **GPU** (T4 / L4 / A100).
4. Chỉnh cell cấu hình (`BASE_MODEL`, `DATA_SOURCE`, `EPOCHS`, `BATCH_SIZE`, `FREEZE_BACKBONE`, ...) rồi chạy tuần tự các cell.
5. Checkpoint tốt nhất (`best_rtdetr_finetuning.pt`), lịch sử train (`history.json`), và kết quả đánh giá (`eval_results.json`) sẽ được lưu tự động vào Google Drive (`/content/drive/MyDrive/DO_AN_261/rtdetr_finetuning/`) để không bị mất khi Colab ngắt kết nối.
