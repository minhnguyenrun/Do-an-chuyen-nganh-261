# Method 27 — BookProto-DINO (Cross-Page 11-Class Style Prototype Cross-Attention)

## 1. Ý tưởng cốt lõi (Book-Context siêu nhẹ ~11 KB/sách — Zero-Leakage LOO)
Lấy cảm hứng từ **Comp-HRDoc / DocHieNet (2024–2025)** và **Prototype Memory Banks**:
- Thay vì cộng trung bình feature map 2D dễ bị nhòe khi các trang có bố cục khác nhau, trích xuất **11 vector nguyên mẫu phong cách (11-Class Book Style Prototypes)** `[11, 16]` từ các trang khác cùng cuốn sách (Leave-One-Out): tần suất xuất hiện, độ tin cậy, phân bố vị trí `(cx, cy ± std)`, kích thước `(w, h ± std)`, tỷ lệ vùng đầu/cuối trang và tỷ lệ cùng tính chẵn/lẻ.
- Kết hợp với 11 class prototype embeddings học được thành `[B, 11, 256]`, rồi chèn **Zero-Gated Prototype Cross-Attention** (`BookPrototypeCrossAttention`) ngay sau tầng Decoder cuối của DINO.
- **Lỗi mục tiêu**: Giảm nhầm nhãn cặp lớp phụ thuộc phong cách nội sách (`Text ↔ List-item`, `Caption ↔ Text`, `Section-header ↔ Page-header`).

## 2. Cách triển khai & Huấn luyện
```bash
python methods/dino_common/full_train.py --method method27 --train-subset 1400
python methods/method27/run_inference.py --split test
python scripts/evaluate_predictions.py --method method27 --split test --loose --plot
```
