# DroneVision - Object Detection Model Comparison on Drone Images

## 1. Tổng quan

Bài toán **Object Detection trên hình ảnh drone** sử dụng dataset [VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset).

So sánh **4 mô hình**:
| Model | Type | Description |
|-------|------|-------------|
| YOLOv8m | CNN | Baseline YOLO detector |
| YOLOv11m | CNN | Latest YOLO architecture |
| RT-DETR-l | Transformer | RT-DETR Large baseline |
| RT-DETR+ | Transformer | Improved RT-DETR |

---

## 2. Cấu trúc thư mục

```
DroneVision/
├── dataset/
│   ├── VisDrone2019-DET-train/
│   │   ├── images/              # 6,471 ảnh
│   │   └── annotations/         # 6,471 file label (.txt)
│   ├── VisDrone2019-DET-val/
│   │   ├── images/              # 548 ảnh
│   │   └── annotations/
│   └── VisDrone2019-DET-test-dev/
│       ├── images/              # 1,610 ảnh
│       └── annotations/
├── configs/
│   └── visdrone.yaml            # Dataset config cho Ultralytics
├── src/
│   ├── __init__.py
│   ├── config.py                 # Cấu hình project
│   ├── inference.py              # Inference engine
│   ├── visualize.py              # Visualization utilities
│   ├── dataset_utils.py          # Đọc VisDrone annotations
│   └── metrics.py                # mAP, FPS metrics
├── scripts/
│   ├── run_demo.py               # Demo 1 ảnh, 4 models
│   ├── run_inference_all.py      # Inference toàn bộ val set
│   ├── compare_models.py         # So sánh metrics
│   ├── evaluate_test_dev.py      # Đánh giá trên test-dev set
│   └── fine_tune.py              # Fine-tune models trên VisDrone
├── outputs/
│   ├── images/                   # Kết quả visualize
│   ├── reports/                  # Bảng so sánh
│   ├── predictions/              # Saved predictions (.npz)
│   └── finetuned/                # Fine-tuned model weights
├── eda_data.ipynb
├── requirements.txt
└── README.md
```

---

## 3. Installation

```bash
# Tạo virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac

# Cài dependencies
pip install -r requirements.txt
```

---

## 4. Sử dụng

### 4.1 Demo nhanh (1 ảnh, 4 models)

```bash
python scripts/run_demo.py
```

Options:
```bash
python scripts/run_demo.py --image 0000001_03999_d_0000007.jpg  # Chỉ定 ảnh
python scripts/run_demo.py --conf 0.3                            # Confidence threshold
python scripts/run_demo.py --device cuda:0                       # GPU
python scripts/run_demo.py --models YOLOv8m YOLOv11m             # Chọn models
```

Kết quả: `outputs/images/demo/`
- `{model_name}_{image}.jpg` - Kết quả từng model
- `comparison_{image}.jpg` - Grid so sánh 4 models

### 4.2 Inference toàn bộ validation set

```bash
python scripts/run_inference_all.py
```

Options:
```bash
python scripts/run_inference_all.py --num-images 100             # Limit ảnh
python scripts/run_inference_all.py --conf 0.3 --device cuda:0   # Config khác
```

Kết quả: `outputs/predictions/{model_name}/`

### 4.3 So sánh metrics

```bash
# Nếu đã có predictions saved
python scripts/compare_models.py

# Hoặc chạy inference + benchmark cùng lúc
python scripts/compare_models.py --benchmark --num-images 50

# Chỉ so sánh 2 models
python scripts/compare_models.py --models YOLOv8m YOLOv11m
```

Kết quả: `outputs/reports/comparison_report.csv` và `.md`

### 4.4 Đánh giá trên test-dev set

```bash
# Đánh giá tất cả models trên test-dev
python scripts/evaluate_test_dev.py

# Đánh giá với benchmark speed
python scripts/evaluate_test_dev.py --benchmark --num-images 50

# Lưu predictions để dùng lại
python scripts/evaluate_test_dev.py --save-predictions

# Chỉ đánh giá 2 models
python scripts/evaluate_test_dev.py --models YOLOv8m YOLOv11m
```

Kết quả: `outputs/reports/test_dev_report.csv`, `.md`, và `.json`

### 4.5 Fine-tune models trên VisDrone

```bash
# Fine-tune YOLOv8m
python scripts/fine_tune.py --model YOLOv8m

# Fine-tune RT-DETR+ với custom settings
python scripts/fine_tune.py --model RT-DETR+ --epochs 100 --batch 8 --device cuda:0

# Fine-tune với image size lớn hơn
python scripts/fine_tune.py --model YOLOv11m --imgsz 1280 --epochs 50

# Resume training từ checkpoint
python scripts/fine_tune.py --model YOLOv8m --resume
```

Kết quả: `outputs/finetuned/{model_name}/weights/best.pt`

---

## 5. Định dạng annotation VisDrone

```
x, y, w, h, score, class, truncation, occlusion
```

| Field | Ý nghĩa |
|-------|---------|
| `x, y` | Tọa độ pixel góc trên bên trái |
| `w, h` | Chiều rộng và chiều cao (pixel) |
| `score` | `0` = ignored, `1` = object hợp lệ |
| `class` | ID lớp (0-11) |

### Các lớp đối tượng

| ID | Tên lớp | Train Count |
|----|---------|-------------|
| 0 | ignored_regions | - |
| 1 | pedestrian | 79,337 |
| 2 | people | 27,059 |
| 3 | bicycle | 10,480 |
| 4 | car | 144,867 |
| 5 | van | 24,956 |
| 6 | truck | 12,875 |
| 7 | tricycle | 4,812 |
| 8 | awning-tricycle | 3,246 |
| 9 | bus | 5,926 |
| 10 | motor | 29,647 |
| 11 | others | 0 |

---

## 6. EDA (Exploratory Data Analysis)

Xem file `eda_data.ipynb` để phân tích chi tiết:
- Phân bố lớp (class imbalance)
- Kích thước bounding box
- Phân bố vị trí center
- Thống kê kích thước ảnh

---

## 7. Thư viện sử dụng

- `ultralytics` - YOLO & RT-DETR inference
- `opencv-python` - Xử lý ảnh
- `matplotlib`, `seaborn` - Trực quan hóa
- `pandas`, `numpy` - Xử lý dữ liệu
- `tqdm` - Hiển thị tiến trình

---

## 8. Kết quả EDA (Tóm tắt)

1. **Class imbalance nghiêm trọng**: car ~42%, awning-tricycle ~1%
2. **Object nhỏ**: Đặc trưng drone ở độ cao lớn
3. **Dataset**: ~8,600 ảnh với ~450,000 annotations
4. **Kích thước ảnh phổ biến**: 1360x765 hoặc 1920x1080 (16:9)
