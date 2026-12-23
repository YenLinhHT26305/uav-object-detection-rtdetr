# DroneVision — Phát hiện đối tượng trong ảnh UAV

Đồ án sử dụng **RT-DETR-L V1** trên **VisDrone2019-DET, 10 lớp**, cải tiến đặc trưng bằng **SOEPFusion**, kết hợp **SAHI + suy luận toàn ảnh (FI)** và chọn tham số bằng **Optuna**.

- [Ứng dụng Hugging Face](https://huggingface.co/spaces/LinhHuynh263/dronevision-demo)
- [Báo cáo Word](<docs/Tiểu luận chuyên ngành.docx>) và [PDF](<docs/Tiểu luận chuyên ngành.pdf>)
- [Notebook nghiên cứu](notebook/README.md)
- [Mã ứng dụng](sourceDEMO/README.md)
- [Kết quả tổng hợp](outputs/experiment_summary.json)

## Cấu trúc

```text
DroneVision/
├── docs/
│   ├── Tiểu luận chuyên ngành.docx
│   └── Tiểu luận chuyên ngành.pdf
├── dataset/                    Dữ liệu tải riêng, không push
├── configs/
│   ├── visdrone.yaml
│   ├── sahi_baseline.json
│   └── sahi_soep.json
├── notebook/
│   ├── eda_data.ipynb
│   └── ...                    Train, ablation và SAHI/Optuna
├── outputs/                    Artifacts tải riêng và bản tổng hợp nhẹ
├── sourceDEMO/
│   ├── local_demo/
│   ├── baseline_explorer/
│   ├── huggingface_demo/
│   └── tools/
├── requirements.txt
└── README.md
```

`REPORT/` không push. Docs chỉ chứa hai file báo cáo final. Các bản nháp, kịch bản, HTML ôn tập và công cụ xuất hình riêng không nằm trong phần xuất bản chính. Dữ liệu, model, môi trường, cache, video và output đầy đủ được Git bỏ qua.

## Phương pháp

So sánh bốn cách: baseline toàn ảnh, baseline + SAHI + FI, SOEP toàn ảnh và SOEP + SAHI + FI. SOEP thay phép chiếu P3 ở Layer 19, nhận thêm P2, dùng HF/CoordAtt và cộng dư qua gamma học được. A1 hiện tại tắt SPDConv, NWD, Mosaic và MixUp; vẫn giữ ba đầu ra encoder và decoder của baseline.

SAHI chốt riêng theo checkpoint: tile 512, overlap baseline 0,15 / SOEP 0,20, NMS theo lớp IoU 0,40, có FI. Chọn tham số trên validation, chốt trước test-dev. Độ chính xác test-dev và benchmark có điều kiện phần cứng riêng, không đồng nhất với thời gian chờ CPU/ZeroGPU.

## Tải tài nguyên riêng — chỗ điền link Google Drive

Gói D đã có link tải dataset. Các ô `CHUA_DIEN_LINK_...` còn lại dành cho những gói chưa bổ sung. Clone repo chưa đủ chạy suy luận. Gói H là tùy chọn; có thể ghi rõ không phát hành.

| Gói | Nội dung | Vị trí giải nén trong repo | Link Drive |
|---|---|---|---|
| A | Hai checkpoint, metadata/config, ảnh mẫu, nhãn và prediction của ứng dụng; không cần inputs/human cũ | `sourceDEMO/huggingface_demo/inputs/` | **CHUA_DIEN_LINK_A_INPUTS** |
| B | Hai study SAHI + FI đầy đủ: selected config, trials, validation, predictions, metrics, per_class, benchmark | Hai thư mục study bên dưới trong outputs | **CHUA_DIEN_LINK_B_SAHI_RESULTS** |
| C | Kết quả train/ablation và trọng số gốc | `outputs/rt_detr_l/`, `rt_detr_soep/`, `ablation_1_classes/`, `ablation_10_classes/` | **CHUA_DIEN_LINK_C_TRAIN_ABLATION** |
| D | VisDrone2019-DET: ảnh và nhãn YOLO của train, validation, test-dev | Giải nén ZIP vào `dataset/` để có `dataset/visdrone/` | [Tải visdrone.zip trên Google Drive](https://drive.google.com/file/d/1YludPrqTIoAGo3NEG6kI5FI1_F6VmtWy/view?usp=sharing) |
| E | 10 ảnh Roboflow, nhãn tự động và metadata cho bản local | `outputs/roboflow_independent_10/` | **CHUA_DIEN_LINK_E_ROBOFLOW** |
| F | Hình báo cáo, video, kịch bản, tài liệu bảo vệ đã chọn; không cần gửi lại báo cáo final có trong docs | Thư mục đọc riêng, ví dụ REPORT | **CHUA_DIEN_LINK_F_SUPPORT_MATERIALS** |
| G | Notebook có output và notebook hỗ trợ xuất hình nếu cần | Thư mục riêng để đọc, không ghi đè notebook Git | **CHUA_DIEN_LINK_G_EXECUTED_NOTEBOOKS** |
| H | EDA, gridsearch và artifacts còn lại | Giữ cấu trúc outputs | **CHUA_DIEN_LINK_H_OTHER_OUTPUTS** |

Gói D đã chứa thư mục `visdrone/` bên trong ZIP, vì vậy giải nén vào `dataset/`, tránh lồng thành `dataset/visdrone/visdrone/`. Xem [hướng dẫn dataset và mã kiểm tra tệp](dataset/README.md). Gói này không bao gồm test-challenge.

Hai study của gói B:

```text
outputs/rt_detr_sahi_optuna/results/baseline_sahi_full_optuna/full/
outputs/rtdetr_soep_sahi_optuna/results/soep_a1_sahi_full_optuna/full/
```

Local demo còn đọc checkpoint gốc trong gói C:

```text
outputs/rt_detr_l/results/runs/rtdetr-l-baseline-no-mosaic/weights/best.pt
outputs/rt_detr_soep/results/runs/rtdetr-l-proposed-A1-SOEP-noSPD-noNWD-noMosaic/weights/best.pt
```

Giữ đúng cấu trúc giải nén và checkpoint khớp hash trong selected_sahi.json. Không thay bằng study tile-only, checkpoint human 1 lớp hoặc biến thể ablation. Không nén token, virtualenv, cache hoặc .git vào gói chia sẻ.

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

## Kiểm tra trước khi push

```powershell
python sourceDEMO/tools/check_repository.py
python sourceDEMO/tools/check_external_assets.py --profile all --hash
git status --short
```

Điền link Drive, kiểm tra quyền chia sẻ và xem danh sách staged trước khi commit. Các bộ kiểm thử cơ bản được hướng dẫn trong sourceDEMO/README.md. Chưa tự gán LICENSE cho mã tác giả; thư viện bên thứ ba và dữ liệu có điều kiện sử dụng riêng.
