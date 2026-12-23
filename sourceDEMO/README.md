# Mã ứng dụng

| Thư mục | Chức năng |
|---|---|
| `local_demo/` | Phát hiện ảnh/video trên CPU, cổng 7861 |
| `baseline_explorer/` | Giải thích baseline, SOEP, SAHI và Optuna, cổng 7862 |
| `huggingface_demo/` | Bản Gradio/ZeroGPU triển khai lên Space |
| `tools/` | Kiểm tra repo/tài nguyên và đóng gói bản triển khai |

Tải các gói cần thiết theo [hướng dẫn tài nguyên](../outputs/README.md#tải-tài-nguyên) trước khi chạy. Gói dataset đã có [link tải và hướng dẫn giải nén](../dataset/README.md); checkpoint và các gói ứng dụng được tải riêng. Launcher ưu tiên `.venv/` ở root; máy hiện tại vẫn có thể dùng `local_demo/.venv/` cũ để giữ nguyên môi trường đã cài. Thư mục môi trường cũ không đưa vào Git.

Kiểm tra frontend cơ bản không cần server: `node sourceDEMO/local_demo/tests/metrics.test.cjs` và `node sourceDEMO/local_demo/tests/ui_state.test.cjs`. Kiểm thử DOM tích hợp cần cài jsdom tại sourceDEMO/local_demo, server và tài nguyên demo. Các kiểm thử trình duyệt của explorer cần Python có Playwright.

## Cài đặt và chạy CPU local

Python 3.12. Tạo môi trường mới nếu chưa có:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Trên máy hiện tại có thể tiếp tục dùng `local_demo/.venv/Scripts/python.exe` cũ; không cần cài lại. Hai launcher start.bat tự tìm môi trường root hoặc môi trường cũ.

Explorer CPU với ảnh mẫu cần **A + B**:

```powershell
python sourceDEMO/tools/check_external_assets.py --profile explorer --hash
.\.venv\Scripts\python.exe sourceDEMO/baseline_explorer/launch.py
```

Địa chỉ **http://127.0.0.1:7862**. Local demo ảnh/video cần **A + B + C + D + E**:

```powershell
python sourceDEMO/tools/check_external_assets.py --profile local --hash
.\.venv\Scripts\python.exe sourceDEMO/local_demo/server.py
```

Địa chỉ **http://127.0.0.1:7861**. Với máy đã có dữ liệu/môi trường, nhấp start.bat trong thư mục ứng dụng tương ứng.

## Nghiên cứu và triển khai

Train cần GPU và dataset, nên chạy trên Kaggle theo cấu hình từng notebook. Chỉnh đường dẫn input/output theo môi trường. Nhãn YOLO chuẩn hóa gồm class 0–9 và bốn giá trị tâm/kích thước; không đưa CSV VisDrone gốc vào bộ đọc YOLO. Giữ các tập train/validation/test-dev 6.471/548/1.610 ảnh.

`configs/visdrone.yaml` là mẫu dùng đường dẫn tương đối theo root repo. Chạy `python sourceDEMO/tools/prepare_dataset_config.py` để tạo `configs/visdrone.local.yaml` có đường dẫn tuyệt đối cho Ultralytics trên máy hiện tại. File local này không push và không ghi đè cấu hình Kaggle trong notebook.

Để triển khai Space, upload **nội dung sourceDEMO/huggingface_demo/** vào root Space, khôi phục gói A vào inputs và dùng requirements/YAML riêng của Space. Không upload cả repo nghiên cứu. Các công cụ sync/package trong sourceDEMO/tools không tự push hoặc deploy; sync có thể ghi đè UI/inputs khi chủ động chạy.

## Kiểm tra

```powershell
python sourceDEMO/tools/check_repository.py
python sourceDEMO/tools/check_external_assets.py --profile all --hash
```

Các lệnh trên chạy từ thư mục gốc repo.
