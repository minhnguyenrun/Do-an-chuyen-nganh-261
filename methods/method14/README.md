# Method 14 — RT-DETRv2 Full-Backbone Fine-Tuning + Triple-Point Book-Context Fusion (Colab)

Pipeline **Method 14** mở rộng trực tiếp từ **Method 13 (Stage 02)** và tham khảo thiết lập Google Colab của `methods/rtdetr_finetuning`, bổ sung khả năng **fine-tuning toàn bộ Backbone (`FREEZE_BACKBONE = False`)** bằng **3-tier Differential Learning Rates**.

## Điểm nổi bật
- **Chạy trực tiếp trên Google Colab (Web hoặc VS Code Colab Kernel):** Notebook tự chứa 100% code mô hình, không phụ thuộc đường dẫn local Windows.
- **Tái sử dụng bộ dữ liệu DocLayNet trên Colab:** Dùng trực tiếp `docling-project/DocLayNet-v1.2` qua HuggingFace `datasets` cache sẵn trên Colab (giống `rtdetr_finetuning_colab.ipynb`), trích xuất `pdf_cells` làm `8-ch OCR Grid` ngay trên luồng đọc Arrow không tốn thêm hàng GB ổ đĩa.
- **Fine-tuning cả Backbone (`FREEZE_BACKBONE = False`):**
  - `Backbone (ResNet-50 / ResNet-101)`: `LR = 5e-6` (`0.1x` chống quên đặc trưng thị giác)
  - `Transformer (Encoder + Decoder)`: `LR = 5e-5`
  - `Triple-Point Fusion (Early Sidecar + Late Cross-Attention + Anchor-Guided Query Injector)`: `LR = 1.5e-4`
- **Tự động nhận diện GPU Colab:** Tự chọn `BATCH_SIZE`, `GRAD_ACCUM_STEPS` và `bfloat16`/`float16` phù hợp cho `A100` / `L4` / `T4`.
- **Tự động lưu & Resume trên Google Drive:** `/content/drive/MyDrive/DO_AN_261/method14/`.

## Notebook
- `notebooks/method14_stage02_full_backbone_colab.ipynb`
