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

## Trọng số đã huấn luyện

- **Google Drive:** _(chưa có link — upload thư mục `outputs/weights_upload_m26_31/` lên Drive rồi điền vào đây)_ — file `method29_anchorquery_dino_best.pth` (~905 MB), đặt vào `methods/method29/weights/best.pth`.
- **Kết quả DocLayNet TEST (4,999 trang):** mAP 85.28 (+1.93 so với DINO+M2Doc 83.35), AP95 45.86, Strict F1 89.71, Merge 3.86%, Missed 0.84% (thấp nhất nhóm M26–31).
- Suy luận thô, không hậu xử lý; cần `base_preds_test.pt` + `test_book_meta.json` (thư mục `book_context_cache/` trên Drive) để chọn 5 trang neo và lấy box neo của mỗi sách.
- Huấn luyện: 700 trang train, checkpoint `ep1_q1` (350 trang) chọn trên 300 trang valid.
- Cách huấn luyện, SHA256, dữ liệu ngữ cảnh sách và bảng so sánh: xem [methods/dino_common/README.md](../dino_common/README.md#trọng-số-đã-huấn-luyện--kết-quả-doclaynet-test-method-2631) và [results_m26_31.md](../dino_common/results_m26_31.md).

```bash
python methods/dino_common/full_train.py --method method29 --eval-only --resume --train-subset 700   # chấm lại test
```

