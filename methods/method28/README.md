# Method 28 — BookFeat-DINO (LOO Frozen-Backbone Residual-Concat Book-Context Fusion)

## 1. Ý tưởng cốt lõi (Kế thừa trực tiếp Method 10 & Method 11 lên nền `DINO+M2Doc`)
- Tái sử dụng cache memmap LOO feature map đa tỷ lệ toàn sách (`C:/doclaynet_cache/method10/full_book_ctx_{split}.npy`, ~0 MB RAM) từ Method 10/11.
- Ghép `[page_feat (256), book_ctx (256)] → 512` qua khối **Zero-Init Residual-Concat (`Conv1×1 → GN → SiLU → Conv3×3 → GN → SiLU → Conv1×1(0)`)** ngay trước DINO Encoder trên cả 4 tầng Neck `P3–P6`, kèm **Context Dropout (0.1)** khi huấn luyện để chống học vẹt theo cuốn sách.
- **Lỗi mục tiêu**: Mang khả năng học bối cảnh cột/lề toàn sách và giảm `Merge` sâu của Method 10/11 lên nền `DINO+M2Doc`.

## 2. Cách triển khai & Huấn luyện
```bash
python methods/dino_common/full_train.py --method method28 --train-subset 1400
python methods/method28/run_inference.py --split test
python scripts/evaluate_predictions.py --method method28 --split test --loose --plot
```
