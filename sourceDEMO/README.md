# Ứng dụng Hugging Face

Mã demo phát hành trong repo là bản **Gradio/ZeroGPU** tại [`huggingface_demo/`](huggingface_demo/README.md).

## Triển khai

1. Tải [gói A — inputs](https://drive.google.com/file/d/1alV-P4EIfeII9Yn2PBA1ADmxzo-DNh7L/view?usp=sharing).
2. Giải nén vào `sourceDEMO/huggingface_demo/`. ZIP có sẵn `inputs/`, không tạo thêm `inputs/inputs/`.
3. Đưa nội dung `huggingface_demo/` vào root Space Gradio/ZeroGPU, gồm mã Python, `ui/`, `inputs/`, `README.md`, `requirements.txt` và `packages.txt`.
4. Theo dõi build rồi kiểm tra ảnh/video trên Space. Xem [hướng dẫn ứng dụng](huggingface_demo/README.md).

Ứng dụng dùng hai checkpoint để chạy bốn phương pháp. Gói A chứa đầy đủ cấu hình, ảnh mẫu, nhãn và số liệu giao diện cần đọc. Không cần dataset đầy đủ hoặc các thư mục train/Optuna trong `outputs/` để chạy Space.

## Kiểm tra

Chạy từ root repo bằng Python 3.12, không cần nạp mô hình:

```powershell
python sourceDEMO/tools/check_repository.py
python sourceDEMO/tools/check_external_assets.py --hash
```

Đóng gói bản triển khai khi đã khôi phục inputs:

```powershell
python sourceDEMO/tools/package_huggingface_release.py
```

Gói phát hành được tạo trong `outputs/deploy/`, kèm manifest. Công cụ không tự push hay deploy. Không đưa thư mục `tools/` lên Space.

## Nghiên cứu

[Notebook](../notebook/README.md) và [dataset](../dataset/README.md) phục vụ EDA, huấn luyện và đánh giá lại. [Kết quả tổng hợp](../outputs/experiment_summary.json) được giữ trong Git; tài nguyên ứng dụng và dữ liệu được tải riêng theo [hướng dẫn](../outputs/README.md).

Bản demo local, Explorer và công cụ đồng bộ cũ đã được đưa ra ngoài phần mã phát hành. Các kiểm thử trong `huggingface_demo/tests/` cần Space/server phù hợp và mẫu thử đã chuẩn bị; kiểm thử ZeroGPU thực hiện sau build trên Space.
