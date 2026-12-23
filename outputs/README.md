# Tài nguyên và kết quả thực nghiệm

[← Giới thiệu dự án](../README.md) · [Kết quả tổng hợp](experiment_summary.json)

## Tải tài nguyên

Gói A (inputs ứng dụng) và D (dataset) đã có link tải. Các ô `CHUA_DIEN_LINK_...` còn lại dành cho những gói chưa bổ sung. Clone repo chưa đủ chạy suy luận. Gói H là tùy chọn; có thể ghi rõ không phát hành.

| Gói | Nội dung | Vị trí giải nén trong repo | Link Drive |
|---|---|---|---|
| A | Hai checkpoint baseline/SOEP, metadata/config, ảnh mẫu, nhãn và prediction của ứng dụng | Giải nén vào `sourceDEMO/huggingface_demo/` để có `inputs/` | [Tải dronevision_inputs.zip](https://drive.google.com/file/d/1alV-P4EIfeII9Yn2PBA1ADmxzo-DNh7L/view?usp=sharing) |
| B | Hai study SAHI + FI đầy đủ: selected config, trials, validation, predictions, metrics, per_class, benchmark | Hai thư mục study bên dưới trong outputs | **CHUA_DIEN_LINK_B_SAHI_RESULTS** |
| C | Kết quả train/ablation và trọng số gốc | `outputs/rt_detr_l/`, `rt_detr_soep/`, `ablation_1_classes/`, `ablation_10_classes/` | **CHUA_DIEN_LINK_C_TRAIN_ABLATION** |
| D | VisDrone2019-DET: ảnh và nhãn YOLO của train, validation, test-dev | Giải nén ZIP vào `dataset/` để có `dataset/visdrone/` | [Tải visdrone.zip trên Google Drive](https://drive.google.com/file/d/1YludPrqTIoAGo3NEG6kI5FI1_F6VmtWy/view?usp=sharing) |
| E | 10 ảnh Roboflow, nhãn tự động và metadata cho bản local | `outputs/roboflow_independent_10/` | **CHUA_DIEN_LINK_E_ROBOFLOW** |
| F | Hình báo cáo, video, kịch bản, tài liệu bảo vệ đã chọn; không cần gửi lại báo cáo final có trong docs | Thư mục đọc riêng, ví dụ REPORT | **CHUA_DIEN_LINK_F_SUPPORT_MATERIALS** |
| G | Notebook có output và notebook hỗ trợ xuất hình nếu cần | Thư mục riêng để đọc, không ghi đè notebook Git | **CHUA_DIEN_LINK_G_EXECUTED_NOTEBOOKS** |
| H | EDA, gridsearch và artifacts còn lại | Giữ cấu trúc outputs | **CHUA_DIEN_LINK_H_OTHER_OUTPUTS** |

Gói A đã chứa thư mục `inputs/`: giải nén vào `sourceDEMO/huggingface_demo/`, tránh lồng thành `inputs/inputs/`. Khi triển khai Space, đặt `inputs/` cùng cấp `app.py`. ZIP có 54 file, dung lượng 128.386.824 byte (122,44 MiB), SHA-256 `0f5f4f074ff9d4e2c480f7bf2f899f97c5f2aa3cd293cc8ffa827865e783f667`. Demo local và Explorer còn cần các gói bổ sung theo [hướng dẫn chạy](../sourceDEMO/README.md).

Gói D đã chứa thư mục `visdrone/` bên trong ZIP, vì vậy giải nén vào `dataset/`, tránh lồng thành `dataset/visdrone/visdrone/`. Xem [hướng dẫn dataset và mã kiểm tra tệp](../dataset/README.md). Gói này không bao gồm test-challenge.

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


Các đường dẫn giải nén ở trên tính từ thư mục gốc repo. Chỉ `experiment_summary.json`, tài liệu này và hai ảnh minh họa README được đưa vào Git; các artifacts đầy đủ được tải riêng.
