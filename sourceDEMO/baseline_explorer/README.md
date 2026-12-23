# Giải thích kiến trúc trên CPU

Giao diện gồm lý do chọn phương pháp, baseline 10 bước, SOEP, SAHI + FI, lịch sử Optuna và số liệu thực nghiệm. Các trang tensor/dự đoán đọc từ checkpoint thật; slider minh họa chỉ tái tính các tensor đã ghi nhận, không tự huấn luyện hoặc tạo mAP mới.

Chạy `start.bat`, hoặc từ root repo:

```powershell
.\.venv\Scripts\python.exe sourceDEMO/baseline_explorer/launch.py
```

Mở http://127.0.0.1:7862. Launcher có thể dùng môi trường local_demo/.venv cũ trên máy hiện tại. Cần khôi phục gói A+B trong README gốc: checkpoint/ảnh mẫu ở sourceDEMO/huggingface_demo/inputs và hai study tại outputs.

- Baseline: ảnh → backbone → phép chiếu → AIFI → CCFF → query → decoder → dự đoán.
- SOEP: đọc P2/P3, HF, gate H/W và gamma từ checkpoint A1; giữ cấu trúc encoder/decoder.
- SAHI: xem vùng cắt, quy tọa độ và gộp NMS; bật/tắt FI để quan sát các nguồn dự đoán đã chạy.
- Optuna: xem lịch sử đã lưu trên 100 ảnh validation, shortlist và lựa chọn trên toàn validation; không chạy optimizer khi thuyết trình.
- Kết quả: phân biệt chỉ số test-dev và benchmark T4 với thời gian xử lý CPU của UI.

Không nhãn thì chỉ xem dự đoán; đối chiếu một ảnh không thay thế mAP toàn tập. Các phép thay alpha/gamma/gate trong UI không tương đương ablation được train lại.

Định nghĩa SOEP được đối chiếu AST với notebook/a1-soep-10classe.ipynb. Bộ test nằm trong tests; run_all.py dùng DV_LOCAL_PYTHON/DV_BROWSER_PYTHON để chọn Python, các test trình duyệt cần Playwright và server đang chạy.
