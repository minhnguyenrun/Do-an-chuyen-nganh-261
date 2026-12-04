# Method 24 — CellGraph-DINO (Hybrid Top-Down DINO + Bottom-Up Learnable Cell-Graph GAT)

## 1. Ý tưởng cốt lõi (Nâng cấp `cell-snap` từ rule-based thành học được bằng Graph Attention)
Lấy cảm hứng từ **VGT** (*ICCV 2023*), **DLAFormer** (*ICDAR 2024*) và **DocGCN**:
- Thay bước hậu xử lý cố định `cell-snap` của Method 17 (chỉ kéo biên, không sửa được lỗi gộp/nhầm lớp) bằng mạng **Edge-Conditioned Graph Attention Network (`CellGraphRefiner`, ~0.6M tham số)** thuần PyTorch:
  - **Nút (Node)**: từng `pdf_cell` mang 24 đặc trưng (4 tọa độ + 8 typography + 12 tín hiệu Top-Down từ DINO).
  - **Cạnh (Edge)**: đồ thị không gian k-NN ($k=8$) mang 8 đặc trưng hình học cặp (độ lệch ngang/dọc, `IoA` cùng cột, khoảng cách dòng, cùng box DINO hay không).
  - **2 đầu dự đoán**: (1) Nhãn nút tinh chỉnh (11 lớp + background), (2) Xác suất liên kết cùng khối `p_ij` → tự học khi nào nên **tách khối bị gộp** (`Section-header + Text`, `Text`) và tự động tạo ra khung bao khít tuyệt đối ở mức ô chữ.
- Huấn luyện cực nhanh (<15 phút trên RTX 4060 8 GB) trên đầu ra sẵn có của `DINO+M2Doc` / `Method 18`.

## 2. Cách triển khai & Huấn luyện

### Huấn luyện mô-đun GAT Refiner
```bash
python methods/method24/train.py --epochs 10 --max-train 2000 --lr 1e-3
```

### Suy luận & Đánh giá chuẩn đồ án
```bash
python methods/method24/run_inference.py --split test --base-method dino_m2doc
python scripts/evaluate_predictions.py --method method24 --split test --loose --plot
```
