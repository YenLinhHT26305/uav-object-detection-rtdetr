# Notebook chính

Tải ảnh và nhãn từ [gói dataset trên Google Drive](https://drive.google.com/file/d/1YludPrqTIoAGo3NEG6kI5FI1_F6VmtWy/view?usp=sharing). Xem [cấu trúc giải nén](../dataset/README.md) khi chạy local; các notebook Kaggle cần thêm dataset vào phiên chạy và chỉnh đường dẫn tương ứng.

| File | Nội dung |
|---|---|
| `eda_data.ipynb` | Khảo sát ảnh/nhãn, lớp, kích thước và mật độ |
| `rt_detr_l_baseline.ipynb` | Train và đánh giá RT-DETR-L V1 baseline |
| `a1-soep-10classe.ipynb` | Train và đánh giá RT-DETR-L kết hợp SOEP |
| `ablation-10.ipynb` | Thí nghiệm các thành phần SOEP và biến thể |
| `rt_detr_l_baseline_sahi_optuna.ipynb` | Chọn SAHI + FI cho checkpoint baseline |
| `rt_detr_l_soep_a1_sahi_optuna.ipynb` | Chọn SAHI + FI cho checkpoint SOEP |

Luồng: EDA → baseline/SOEP → ablation → Optuna và đánh giá cuối. Chỉnh đường dẫn Kaggle/local trong cấu hình theo môi trường chạy. Notebook Git không chứa output nhúng, giữ nguyên logic và tham số sau khi làm gọn chú thích.

Các notebook xuất hình riêng là công cụ hỗ trợ local trong `.local/notebook_tools/`; bản có output nằm trong `.local/notebooks_with_outputs/`. Có thể chia sẻ chúng bằng gói G trên Drive nếu cần, không đưa vào phần notebook chính.

## Thí nghiệm trước đây

`legacy/` giữ ba notebook đã có trên GitHub: `Ablation_1class.ipynb`, `Ablation_10class.ipynb` và `Gridsearch_NWD_Mosaic.ipynb`. Đây là các thí nghiệm khảo sát, không thay thế cấu hình SOEP cuối trong các notebook chính. Cấu hình dữ liệu Kaggle đi kèm được giữ tại `../configs/visdrone_kaggle.yaml`.
