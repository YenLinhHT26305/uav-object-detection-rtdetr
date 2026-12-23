# Tài nguyên và kết quả thực nghiệm

[← Giới thiệu dự án](../README.md) · [Kết quả tổng hợp](experiment_summary.json)

## Tài nguyên tải riêng

| Gói | Dùng cho | Tải về |
|---|---|---|
| **A — inputs** | Chạy ứng dụng Hugging Face: hai checkpoint, cấu hình SAHI, metadata, ảnh mẫu, nhãn và số liệu giao diện | [dronevision_inputs.zip](https://drive.google.com/file/d/1alV-P4EIfeII9Yn2PBA1ADmxzo-DNh7L/view?usp=sharing) |
| **D — dataset** | EDA, huấn luyện và đánh giá lại trên VisDrone2019-DET | [visdrone.zip](https://drive.google.com/file/d/1YludPrqTIoAGo3NEG6kI5FI1_F6VmtWy/view?usp=sharing) |

**Để chạy Space chỉ cần gói A.** Gói A đã chứa checkpoint baseline và SOEP; SAHI + FI dùng lại hai checkpoint đó, không cần bốn trọng số khác nhau. Không cần tải kết quả train, study Optuna đầy đủ hoặc dataset cho ứng dụng.

### Giải nén inputs

ZIP chứa sẵn `inputs/`. Giải nén vào `sourceDEMO/huggingface_demo/`, tránh lồng thành `inputs/inputs/`. Khi triển khai, đặt `inputs/` cùng cấp `app.py` ở root Space.

- 54 file; dung lượng **128.386.824 byte** (122,44 MiB).
- SHA-256: `0f5f4f074ff9d4e2c480f7bf2f899f97c5f2aa3cd293cc8ffa827865e783f667`.
- [Hướng dẫn triển khai và kiểm tra inputs](../sourceDEMO/README.md).

### Giải nén dataset

ZIP chứa sẵn `visdrone/`. Giải nén vào `dataset/` để có `dataset/visdrone/`. Gói gồm train, validation và test-dev, không có test-challenge. Xem [cấu trúc và mã kiểm tra ZIP](../dataset/README.md).

## Kết quả trong repo

`experiment_summary.json` chứa độ chính xác tổng thể, kết quả theo lớp, độ trễ/FPS và đường dẫn nguồn của bốn phương pháp. Hai ảnh trong `readme/` minh họa giao diện và kiến trúc trên trang chính.

Các artifacts nghiên cứu đầy đủ như log train, ablation, trial Optuna, prediction toàn tập và notebook có output không nằm trong Git. Chúng phục vụ phân tích hoặc tái lập số liệu, không phải điều kiện để chạy ứng dụng. Các đường dẫn nguồn trong JSON là dấu vết của thí nghiệm, không phải các file cần khôi phục cho Space.
