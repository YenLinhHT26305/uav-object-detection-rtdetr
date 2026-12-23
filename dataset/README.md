# Dữ liệu VisDrone

Dataset không được đưa vào Git. Điền link gói D hoặc nguồn tải trong README gốc.

Giải nén ảnh và nhãn YOLO vào `dataset/visdrone/`, gồm:

- `VisDrone2019-DET-train/{images,labels}/`
- `VisDrone2019-DET-val/{images,labels}/`
- `VisDrone2019-DET-test-dev/{images,labels}/`

Nhãn gồm class 0–9, tâm và kích thước hộp chuẩn hóa. `configs/visdrone.yaml` mô tả dữ liệu khi chạy từ thư mục gốc repo. Chỉ chia sẻ dataset/ảnh khi có quyền phù hợp; có thể dùng link nguồn thay cho bản sao trên Drive.
