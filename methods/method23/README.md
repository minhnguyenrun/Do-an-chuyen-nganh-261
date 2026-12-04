# Method 23 — DEIM-DFINE-DocLayout (Pure-Vision Real-Time Detector, Không Cần mBERT)

## 1. Ý tưởng cốt lõi (Thuần thị giác 100% — Real-Time 50–120 FPS, chạy tốt trên ảnh scan)
Xây dựng nhánh phát hiện bố cục **thuần thị giác thế hệ mới** dựa trên **D-FINE** (*ICLR 2025*), **DEIM** (*CVPR 2025*), **RT-DocLayout** (*ECCV 2026*) và hướng kiến trúc **IBM Docling 2025**:
1. **Không phụ thuộc `mBERT` hay `pdf_cells`**: Hoạt động trực tiếp trên ảnh RGB (`640×640`), phù hợp cho cả PDF lẫn **ảnh scan / ảnh chụp điện thoại**.
2. **D-FINE Backbone + FDR/GO-LSD (`ustc-community/dfine-large-coco`)**: Tối ưu hồi quy biên theo phân phối xác suất với tốc độ thực thi **nhanh gấp 20–40 lần** `DINO+M2Doc`.
3. **DEIM Matchability-Aware Loss (`MAL`) + `ReadingOrderAuxHead`**: Bổ sung hàm mất mát MAL và đầu phụ học thứ tự đọc nội trang (0 ms overhead khi suy luận).

## 2. Cách triển khai & Huấn luyện

### Huấn luyện (Local RTX 4060 hoặc Colab)
```bash
python methods/method23/train.py --pretrained ustc-community/dfine-large-coco --epochs 12 --batch-size 4 --grad-accum 4
```

### Suy luận & Đánh giá chuẩn đồ án
```bash
python methods/method23/run_inference.py --split test
python scripts/evaluate_predictions.py --method method23 --split test --loose --plot
```
