# DroneVision — Phát hiện đối tượng trong ảnh UAV

Nghiên cứu cải thiện khả năng phát hiện vật thể nhỏ trên **VisDrone2019-DET** bằng **RT-DETR-L V1 + SOEPFusion**, kết hợp **SAHI**, suy luận toàn ảnh (**FI**) và lựa chọn tham số bằng **Optuna**. Dự án gồm notebook thực nghiệm, ứng dụng ảnh/video và giao diện tương tác giải thích kiến trúc.

**[Mở demo trên Hugging Face](https://huggingface.co/spaces/LinhHuynh263/dronevision-demo)** · [Báo cáo PDF](<docs/Tiểu luận chuyên ngành.pdf>) · [Báo cáo Word](<docs/Tiểu luận chuyên ngành.docx>) · [Notebook](notebook/README.md)

![Giao diện DroneVision: ảnh UAV đầu vào và kết quả phát hiện đối tượng](outputs/readme/demo.jpg)

*Giao diện xử lý ảnh: chọn phương pháp, điều chỉnh ngưỡng tin cậy, xem ảnh gốc/kết quả và xuất dự đoán.*

## Bài toán và hướng tiếp cận

Ảnh UAV chứa nhiều vật thể nhỏ, nằm sát nhau hoặc bị che khuất; số lượng mẫu giữa các lớp cũng không đồng đều. Đầu vào là ảnh UAV, đầu ra gồm **hộp giới hạn, nhãn lớp và điểm tin cậy** cho 10 lớp người và phương tiện.

- **Baseline:** RT-DETR-L V1 với backbone HGNetv2-L, AIFI, CCFF và Transformer Decoder.
- **SOEPFusion:** thay phép chiếu P3 tại **Layer 19** trong encoder, bổ sung đặc trưng P2 qua nhánh HF, Coordinate Attention và phép cộng dư có hệ số gamma học được. Giữ ba mức đầu ra encoder và decoder của baseline.
- **SAHI + FI:** chạy mô hình trên các vùng cắt chồng lấn và toàn ảnh, quy dự đoán về ảnh gốc rồi gộp bằng NMS theo lớp.
- **Optuna:** chọn tham số SAHI trên validation với checkpoint cố định; chốt cấu hình trước khi đánh giá cuối.

```mermaid
flowchart LR
    A[Ảnh và nhãn train] --> B[Huấn luyện RT-DETR-L + SOEP]
    B --> C[Checkpoint chọn trên validation]
    C --> D[SAHI + FI]
    O[Optuna đề xuất tham số] --> D
    D --> E[NMS và mAP validation]
    E --> O
    E --> F[Chốt cấu hình]
    F --> G[Đánh giá cuối]
    G --> H[Độ chính xác và độ trễ]
```

<details>
<summary><strong>Xem kiến trúc RT-DETR-L kết hợp SOEPFusion</strong></summary>

![Kiến trúc RT-DETR-L tích hợp SOEPFusion tại Layer 19 và chi tiết nhánh P2/P3](outputs/readme/architecture.png)

Sơ đồ trích từ báo cáo; **SOEP A1** là cấu hình RT-DETR-L kết hợp SOEP được sử dụng cho các đánh giá tiếp theo.

</details>

## Kết quả thực nghiệm

Độ chính xác được đánh giá trên **1.610 ảnh test-dev**. Độ trễ/FPS được đo riêng trên **200 ảnh validation**, GPU **Tesla T4**, **FP32**, batch 1, đầu vào mạng 640 × 640, warmup 50 ảnh.

| Phương pháp | Precision (%) | Recall (%) | mAP50 (%) | mAP50–95 (%) | Độ trễ (ms/ảnh) | FPS |
|---|---:|---:|---:|---:|---:|---:|
| RT-DETR-L baseline | 52.54 | 37.88 | 35.81 | 20.96 | 69.00 | 14.49 |
| Baseline + SAHI + FI | 49.63 | 46.19 | 41.64 | 24.23 | 998.87 | 1.00 |
| RT-DETR-L + SOEP | 52.96 | 38.59 | 36.23 | 21.13 | 69.81 | 14.32 |
| SOEP + SAHI + FI | 50.43 | 46.32 | 41.99 | 24.28 | 1093.38 | 0.91 |

SOEP toàn ảnh tăng **0,17 điểm phần trăm mAP50–95** so với baseline, với độ trễ tăng khoảng **0,81 ms/ảnh**. Hai cấu hình SAHI + FI tăng Recall và mAP nhưng giảm Precision, đồng thời tăng đáng kể độ trễ. SOEP + SAHI + FI đạt mAP50–95 cao nhất trong bốn cấu hình, tuy nhiên chỉ hơn baseline + SAHI + FI khoảng **0,05 điểm phần trăm** và chạy chậm hơn.

Tham số SAHI được chọn riêng cho mỗi checkpoint: tile **512**, overlap baseline **0,15** / SOEP **0,20**, NMS IoU **0,40**, có FI. Vì vậy phép đối chiếu hai cấu hình SAHI phản ánh cả mô hình và tham số suy luận. Thời gian benchmark trên T4 không phải thời gian chờ CPU local hoặc hàng đợi ZeroGPU.

[Xem số liệu theo lớp và nguồn kết quả](outputs/experiment_summary.json) · [Xem notebook ablation và lựa chọn tham số](notebook/README.md)

## Trải nghiệm ứng dụng

| Thành phần | Chức năng |
|---|---|
| [Demo Hugging Face Spaces](https://huggingface.co/spaces/LinhHuynh263/dronevision-demo) | Phát hiện ảnh/video, chọn phương pháp, đối chiếu nhãn và tải kết quả |
| [Demo local](sourceDEMO/local_demo/README.md) | Chạy ảnh/video trên máy cá nhân, cổng 7861 |
| [Explorer kiến trúc](sourceDEMO/baseline_explorer/README.md) | Minh họa tương tác baseline, SOEP, SAHI và Optuna, chạy CPU tại cổng 7862 |

## Dữ liệu và tài nguyên

Giữ nguyên phân chia **VisDrone2019-DET**: **6.471 train / 548 validation / 1.610 test-dev**, với 10 lớp. Train dùng cập nhật trọng số; validation chọn checkpoint và tham số; test-dev dùng đánh giá độ chính xác cuối.

**[Tải dataset](https://drive.google.com/file/d/1YludPrqTIoAGo3NEG6kI5FI1_F6VmtWy/view?usp=sharing)** · **[Tải inputs và checkpoint ứng dụng](https://drive.google.com/file/d/1alV-P4EIfeII9Yn2PBA1ADmxzo-DNh7L/view?usp=sharing)** · [Hướng dẫn tài nguyên](outputs/README.md)

Dataset và trọng số được tải riêng. Repo chứa mã nguồn, cấu hình, notebook không nhúng output, kết quả tổng hợp và báo cáo final. Gói inputs đã gồm hai checkpoint ứng dụng; các gói kết quả nghiên cứu bổ sung chưa có đầy đủ link tải, xem trạng thái trong trang tài nguyên.

## Chạy trên máy cá nhân

Python **3.12**; có thể dùng CPU cho demo. Sau khi tải đúng các gói cần thiết theo [hướng dẫn tài nguyên](outputs/README.md):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe sourceDEMO/local_demo/server.py
```

Mở **http://127.0.0.1:7861**. [Hướng dẫn đầy đủ: kiểm tra tài nguyên, Explorer và triển khai Space](sourceDEMO/README.md).

## Cấu trúc repository

```text
DroneVision/
├── docs/            Báo cáo final Word và PDF
├── dataset/         Hướng dẫn tải và chuẩn bị dữ liệu
├── configs/         Cấu hình VisDrone và SAHI đã chọn
├── notebook/        EDA, train, ablation và SAHI/Optuna
├── outputs/         Kết quả tổng hợp, hình README và tài nguyên tải riêng
├── sourceDEMO/      Local demo, Explorer, bản Hugging Face và công cụ
├── requirements.txt
└── README.md
```

Notebook khảo sát trước đây nằm trong `notebook/legacy/`. Xem [kiểm tra repo và ứng dụng](sourceDEMO/README.md#kiểm-tra) khi chuẩn bị thay đổi. Thư viện bên thứ ba và dataset tuân theo điều kiện sử dụng của nguồn tương ứng.
