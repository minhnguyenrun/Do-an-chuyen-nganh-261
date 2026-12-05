# Method 31 — BookConsist-DINO (Neighbor-Page Window Attention + Cross-Page Consistency + D-FINE)

## Ý tưởng cốt lõi
Method tổng hợp **flagship Book-Context** trên nền `DINO+M2Doc`:
1. **D-FINE Sub-Pixel Localization** (Method 20, FDR + GO-LSD 4-scale): tinh chỉnh biên chính xác mức sub-pixel cho các khối mảnh (`Page-header`, `Page-footer`, `Footnote`, `Caption`), **0 ms overhead** khi inference.
2. **Zero-Gated Neighbor-Page Window Cross-Attention**: mỗi decoder query ở tầng cuối cross-attend tới tập token láng giềng `t±1, t±2` trong cùng cuốn sách (`[K, 18]` gồm tọa độ, confidence, độ lệch trang tương đối, cờ chẵn/lẻ `same_parity`, one-hot 11 lớp).
3. **Cross-Page Consistency Loss (`loss_book_consist`)**: lấy mẫu bản đồ prior láng giềng có trọng số chẵn/lẻ tại tâm box dự đoán và ràng buộc nhẹ tính nhất quán nhãn cho các lớp template lặp lại (`Page-header`, `Page-footer`, `Footnote`, `Title`, `Section-header`) khi prior láng giềng ≥ 0.70. **0 ms overhead** khi inference.
- Đảm bảo **Zero-Leakage LOO** và **Step-0 Zero-Init Neutral**.

## Chạy huấn luyện & đánh giá
```powershell
python methods/dino_common/full_train.py --method method31
```
