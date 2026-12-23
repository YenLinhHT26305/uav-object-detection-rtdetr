# Dữ liệu VisDrone

Dataset không được đưa vào Git. Tải gói D tại [Google Drive — visdrone.zip](https://drive.google.com/file/d/1YludPrqTIoAGo3NEG6kI5FI1_F6VmtWy/view?usp=sharing).

ZIP đã chứa thư mục `visdrone/`. Giải nén vào `dataset/` của repo để có `dataset/visdrone/`, tránh tạo thêm một tầng `visdrone/`. Cấu trúc sau giải nén gồm:

- `VisDrone2019-DET-train/{images,labels}/`
- `VisDrone2019-DET-val/{images,labels}/`
- `VisDrone2019-DET-test-dev/{images,labels}/`

Gói gồm 6.471 ảnh train, 548 ảnh validation và 1.610 ảnh test-dev, kèm nhãn YOLO; không bao gồm test-challenge. Nhãn gồm class 0–9, tâm và kích thước hộp chuẩn hóa. `configs/visdrone.yaml` mô tả dữ liệu khi chạy từ thư mục gốc repo.

Thông tin kiểm tra tệp tải về:

- Tên: `visdrone.zip`.
- Dung lượng: 1.945.238.148 byte (khoảng 1,81 GiB).
- MD5: `c79c389f4ae2ebb8212216d5fc6d1b29`.

Trên PowerShell, kiểm tra bằng `Get-FileHash -Algorithm MD5 .\visdrone.zip`.
