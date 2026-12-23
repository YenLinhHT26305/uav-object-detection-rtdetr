---
title: DroneVision — UAV Object Detection
emoji: 🚁
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.9.0
python_version: "3.12.12"
app_file: app.py
short_description: Baseline, SAHI + FI và SOEP trên ảnh UAV
---

# DroneVision — Gradio/ZeroGPU

Bốn phương pháp: baseline, baseline + SAHI + FI, SOEP A1 và SOEP A1 + SAHI + FI. Hai checkpoint VisDrone 10 lớp được kiểm tra hash. SOEP A1 không SPDConv, NWD hoặc Mosaic.

Ứng dụng có ảnh/video, mức phóng trực tiếp, nhãn YOLO tùy chọn, thống kê và xuất kết quả. Các chỉ số một ảnh được tách khỏi kết quả toàn tập; nhãn tự động Roboflow được ghi rõ nguồn. Video dùng BoT-SORT không ReID, số ID là ước lượng.

## Triển khai

Upload nội dung thư mục này vào root Space Gradio/ZeroGPU và khôi phục gói inputs từ Google Drive. Giữ app.py, inference.py, các module phụ đang dùng, ui/, inputs/, requirements.txt, packages.txt và metadata YAML phía trên. Không upload dataset train, virtualenv, outputs nghiên cứu hoặc REPORT.

Space đích: https://huggingface.co/spaces/LinhHuynh263/dronevision-demo

app.py import spaces trước PyTorch/model, nạp model trên CUDA và chỉ forward trong hàm được cấp GPU. Các tác vụ được xếp hàng, concurrency 1. Các file tạm đi vào thư mục công việc theo cấu hình runtime, không lưu vào repo.

SAHI + FI dùng tile 512, baseline overlap 15%, SOEP overlap 20%, NMS IoU 0,4. Gói inputs A chứa toàn bộ tài nguyên ứng dụng. Công cụ `package_huggingface_release.py` trong repo nghiên cứu đóng gói mã và inputs hiện tại, không cần demo local hoặc thư mục kết quả nghiên cứu bên ngoài. Không cần mang thư mục tools lên Space.

Kiểm thử ZeroGPU/hàng đợi phải thực hiện trên môi trường phù hợp sau build. Các smoke test trong tests dùng server/Space đang hoạt động và mẫu thử đã chuẩn bị, không tự chạy từ một bản clone thiếu inputs.
