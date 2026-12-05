# Method 29 — AnchorQuery-DINO (Few-Shot Book Anchor-Page Query Injection & Cross-Attention)

## Ý tưởng cốt lõi
Lấy cảm hứng từ **Few-Shot Template Prompting / Visual In-Context Learning**:
- Với mỗi tài liệu (book), chọn 3–5 trang neo (anchor pages) phân bố đều trong tài liệu (**Leave-One-Out**, tuyệt đối loại trừ trang hiện tại) và trích xuất tối đa `K=48` box neo (`[K, 4]`) + vector mô tả 16D (`[cx, cy, w, h, score, one_hot_11]`), ưu tiên các lớp template lặp lại (`Page-header`, `Page-footer`, `Footnote`, `Title`, `Section-header`, `Caption`).
- Gắn 2 cơ chế **Zero-Init** lên `DINO+M2Doc`:
  1. **Zero-Gated Anchor Query Injection (`pre_decoder`)**: pha trộn mềm các đuôi query có confidence thấp nhất về tọa độ anchor box của book (`box_g = tanh(book_anchor_box_gate)`) và cộng biểu diễn anchor 256D (`book_anchor_query_gate`).
  2. **Zero-Gated Late Anchor Cross-Attention (`forward_decoder`)**: toàn bộ decoder query ở tầng cuối cross-attend tới tập anchor của book (`hidden[-1] += book_anchor_attn_gate * norm(attn)`).
- Đảm bảo **step-0 = 100% pretrained DINO+M2Doc**, gradient khác 0 ngay từ step 1.

## Chạy huấn luyện & đánh giá
```powershell
python methods/dino_common/full_train.py --method method29
```
